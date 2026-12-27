#include <iostream>
#include "partition_operator.h"
#ifdef AERO_HAS_PETROVGALERKIN
#include "../petrovgalerkin/execution.h"
#endif
#include "steady_control.h"
#include "step_reconstruction.h"
#include "../io/history/sampling.h"
#include "wall_history.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../io/report.h"
#include "../io/steady_report.h"
#endif
#include "../residual/boundary_flux_failure.h"
#include "../bc/profile.h"
#include "../bc/sem/execution.h"
#include "../io/settings.h"
#include "partition_kernels.h"
#include "../turbulence/evolution.h"
#ifdef AERO_HAS_ROTATION
#include "../rotation/flux.h"
#include "../rotation/torque.h"
#endif
#include "../parallel/parallel_for.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../implicit/block_layout.h"
#include "../implicit/spatial_jacobian.h"
#include "../parallel/device_check.h"
#include "../parallel/device_work.h"
#include "../multigrid/coarse_step.h"
#include "../io/fields.h"
#include "../viscosity/jacobian.h"
#endif
#include "../residual/step_execution.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace aero {
// На одном ранге число отказов уже известно. В MPI все участники выполняют
// одну редукцию, после которой локальный список перемещается в исключение.
void RejectedGasState::check(const Processes& world, std::vector<MeshIndex>& failed) {
    const auto total = world.size == 1 ? failed.size() : world.sum(failed.size());
    if (total) throw RejectedGasState{std::move(failed), total};
}

using Id = MeshIndex;
using residual_detail::Surface;

// Связывает геометрию подобласти, граничные условия и MPI-обмены.
PartitionOperator::PartitionOperator(const MeshPartition& part, CvView cv, const PeriodicPartition* periodic,
                                     const BoundaryPatches& patches, ResidualOptions options,
                                     const ResidualFrame& frame, const Processes& world,
                                     StencilRequests* requests, bool cuda, bool cell_height_cfl)
    : nodes_(world.size, cv.dimension + 2), edges_(world.size, cv.dimension + 3), width_(cv.dimension + 2),
      volumes_(periodic ? periodic->volumes.data() : cv.volumes),
      heights_(cell_height_cfl ? (periodic ? periodic->min_heights.data() : cv.min_heights) : nullptr),
      ids_(periodic ? periodic->ids : part.nodes),
      owners_(periodic ? periodic->owners : part.node_owners), world_(world) {
    const auto mesh = part.mesh.view();
    for (Id node = 0; node < ids_.size(); ++node) {
        const int owner = owners_[node];
        if (owner == world.rank) {
            owned.push_back(node);
        } else {
            nodes_.imports[owner].push_back(node);
        }
    }
    // На коротких пакетах второй запуск дороже обмена. Общий размер
    // сетки задаёт одинаковое расписание на всех рангах без редукции.
    // На CPU дополнительный обход индексов и запуск потоков ещё заметны
    // при 18 тыс. узлов. На GPU расчёт уже перекрывает обмен на такой сетке.
    const Id min_nodes_per_batch=cuda?2048:32768;
    split_faces_=world.size>1 && part.global_counts[0]/world.size>=min_nodes_per_batch;
    add_edge_surfaces(mesh, cv, periodic, frame, requests);
    const auto edge_count = surfaces_.size();
    add_boundary_surfaces(cv, periodic, part.physical_patches, patches, frame, options.gamma, requests);

    // Ядра ожидают сначала все рёбра в порядке сетки, затем части физических границ.
    residual_detail::build_incidence(ids_.size(), edge_count, surfaces_, offsets_, incidence_);
    grid_ = {
        mesh.dimension,    ids_.size(),    edge_count, surfaces_.size(), surfaces_.data(), offsets_.data(),
        incidence_.data(), patches.view(boundary_profiles_), {},         options, {}, false};
    if (!cuda) {
        flux_.resize(surfaces_.size());
        normals_.resize(edge_count);
        parallel_for(edge_count, [&](Id i) {
            if (euler_unit_direction(mesh.dimension, surfaces_[i].area, normals_[i].axis) != EulerStatus::Success)
                throw std::domain_error("Invalid edge normal");
        });
        grid_.packed.normals = normals_.data();
    }
    residual_detail::validate_linear_walls(grid_);
    prepare_nodal_gas();
}

// Добавляет рёбра с собственным узлом и запоминает, кому нужно передать поток.
void PartitionOperator::add_edge_surfaces(MeshView mesh, CvView cv, const PeriodicPartition* periodic,
                                          const ResidualFrame& frame, StencilRequests* requests) {
    const Id count = periodic ? periodic->edges.size() : mesh.edge_count;
    const bool local = world_.size == 1;
    if (local) {
        // На одном процессе номер ребра уже является номером поверхности.
        // Оставляем место и для границы, чтобы её добавление не копировало весь массив рёбер.
        const Id boundary = periodic ? periodic->boundary.size() : cv.boundary_count;
        surfaces_.reserve(count + boundary);
        compute_.reserve(count + boundary);
        surfaces_.resize(count);
        compute_.resize(count);
        if (requests) requests->edges.resize(count);
    }
    // Подготавливает геометрию и адреса одного ребра пространственного оператора.
    const auto prepare_edge = [&](Id edge) {
        const Id begin = periodic ? periodic->edges[edge].begin : mesh.edge_begin[edge];
        const Id end = periodic ? periodic->edges[edge].end : mesh.edge_end[edge];
        const int sender = owners_[begin];
        const int receiver = owners_[end];
        if (sender != world_.rank && receiver != world_.rank) {
            return;
        }

        const Id index = local ? edge : surfaces_.size();
        Surface surface{};
        surface.begin = begin;
        surface.end = end;
        surface.use_nodal_traces = true;
        const auto& area = periodic ? periodic->edges[edge].area : cv.edge_areas[edge];
        residual_detail::project_surface(surface, area, mesh.dimension, frame);
        if (local) surfaces_[index] = surface;
        else surfaces_.push_back(surface);

        // Поток вычисляется ровно один раз на владельце начала ребра.
        if (sender != world_.rank) {
            edges_.imports[sender].push_back(index);
            return;
        }
        if (local) compute_[index] = index;
        else if (!split_faces_ || receiver!=sender) compute_.push_back(index);
        if (requests) {
            const auto original =
                periodic ? periodic->edges[edge].original : std::make_pair(ids_[begin], ids_[end]);
            const StencilEdge request{index, begin, end, original};
            if (local) requests->edges[index] = request;
            else requests->edges.push_back(request);
        }
        if (receiver != sender) {
            edges_.exports[receiver].push_back(index);
        }
    };
    // На целой сетке каждый поток пишет в свою готовую позицию. При обмене
    // через MPI компактные списки соседей заполняются в прежнем порядке.
    if (local) parallel_for(count, prepare_edge);
    else {
        for (Id edge = 0; edge < count; ++edge) prepare_edge(edge);
        if (!split_faces_) return;
        // В начало списка исполнителя попадают только нужные соседям
        // площадки. Все остальные можно считать во время обмена, в том числе
        // на ранге без экспорта. Номера граней и порядок сумм не меняются.
        export_end_=compute_.size();
        for (Id i=0;i<surfaces_.size();++i) {
            const auto& f=surfaces_[i];
            if (owners_[f.begin]==world_.rank && owners_[f.end]==world_.rank)
                compute_.push_back(i);
        }
        // При одностороннем обмене получатель может заранее декодировать
        // газ и обработать столько же своих граней, пока сосед готовит экспорт.
        Id incoming=0;
        for (const auto& rows:edges_.imports) incoming+=rows.size();
        export_end_=std::min<Id>(compute_.size(),std::max(export_end_,incoming));
    }
}

// Добавляет физические границы, за которые отвечает эта подобласть.
void PartitionOperator::add_boundary_surfaces(CvView cv, const PeriodicPartition* periodic,
                                              Id physical_patches, const BoundaryPatches& patches,
                                              const ResidualFrame& frame, double gamma, StencilRequests* requests) {
    const Id count = periodic ? periodic->boundary.size() : cv.boundary_count;
    for (Id index = 0; index < count; ++index) {
        const auto& piece = periodic ? periodic->boundary[index] : cv.boundary[index];
        if (piece.patch >= physical_patches || owners_[piece.node] != world_.rank) {
            continue;
        }
        if (requests && residual_detail::needs_nodal_traces(patches.by_patch[piece.patch].type())) {
            requests->inlet_nodes.insert(ids_[piece.node]);
        }
        Surface surface{};
        append_boundary_profile(boundary_profiles_,patches,piece,cv.dimension,frame.axis,gamma,inlets_);
        surface.begin = piece.node;
        surface.patch = piece.patch;
        residual_detail::project_surface(surface, piece.area, cv.dimension, frame);
        compute_.push_back(surfaces_.size());
        surfaces_.push_back(surface);
    }
}

// Число узлов состояния с учётом удалённых узлов шаблонов реконструкции.
Id PartitionOperator::state_nodes() const {
    return ids_.size() + stencil_.extra_nodes.size() + stencil_.images.size();
}

// Возвращает объём работы и обменов процесса для отчёта о разбиении.
PartitionWork PartitionOperator::work(Id leaves) const {
    return {leaves, owned.size(), state_nodes() - owned.size(), computed_edges(), nodes_.bytes(), edges_.bytes()};
}

// Выделяет узловой кэш газовых параметров для расчёта потоков.
void PartitionOperator::prepare_nodal_gas() {
    if (grid_.options.background.active()) return;
    grid_.packed.state_nodes = state_nodes();
    if (!flux_.empty()) {
        nodal_gas_.resize(state_nodes());
        grid_.packed.gas = nodal_gas_.data();
    }
}

// Строит шаблоны и добавляет в обмен удалённые узлы, нужные для реконструкции.
Id PartitionOperator::prepare_stencil(const MeshPartition& part, const PeriodicPartition* seam,
                                      const std::vector<PeriodicPair>& pairs, PartitionInput* input,
                                      const StencilRequests& requests, const ReconstructionOptions& options) {
    stencil_ = prepare_partition_stencil(part, seam, pairs, input, requests, grid_.edges, options, world_);
    world_.local([&] {
        parallel_for(requests.edges.size(), [&](Id i) {
            const auto& edge = requests.edges[i];
            surfaces_[edge.surface].use_nodal_traces = stencil_.nodal_traces[edge.surface] != 0;
        });
        for (Id j = 0; j < stencil_.extra_nodes.size(); ++j) {
            nodes_.imports[stencil_.extra_nodes[j].second].push_back(ids_.size() + j);
        }
        grid_.stencil = stencil_.view(state_nodes());
        prepare_nodal_gas();
    });
    return world_.sum(stencil_.incomplete);
}

// Подготавливает геометрию и рабочие массивы вязкого оператора.
void PartitionOperator::prepare_viscosity(const MeshPartition& part, const PeriodicPartition* seam,
        const ResidualFrame& frame, const RunSettings& run) {
    const auto& settings=run.viscosity;
    if (settings.law == "off") return;
    compact_jacobian_ = run.implicit_settings.compact_jacobian;
    // Периодический сосед может находиться вне конвективного шаблона. Включаем его
    // в уже существующий обмен полями, один раз для всех элементов этого процесса.
    std::map<Id,Id> slots;
    // На целой сетке глобальный номер обычно совпадает с локальным.
    // Проверяем это один раз, до обхода всех вершин вязких элементов.
    bool direct = world_.size == 1 && !seam && stencil_.extra_nodes.empty();
    for (Id i = 0; direct && i < ids_.size(); ++i) direct = ids_[i] == i;
    world_.local([&] {
        aes_.reset(new viscosity::Aes);
        if (run.use_cuda) aes_->prepare_device_geometry();
        cfl_gas_only_ = run.cfl_gas_only;
        aes_->configure_les(run.turbulence,settings.prandtl,run.use_cuda,
                            world_.size==1 && !run.uses_implicit_time());
        if (!direct) for (Id i = 0; i < ids_.size(); ++i) slots.emplace(ids_[i],i);
        for (Id k = 0; k < stencil_.extra_nodes.size(); ++k)
            slots.emplace(stencil_.extra_nodes[k].first,ids_.size()+k);
    });
    // Находит локальный адрес узла или элемента по исходному идентификатору.
    const auto locate = [&](Id global, int owner) {
        if (direct) return global;
        const auto inserted = slots.emplace(global,state_nodes());
        const Id local = inserted.first->second;
        if (inserted.second) {
            if (owner == world_.rank) throw MeshError("AES: missing owned node");
            stencil_.extra_nodes.emplace_back(global,owner);
            nodes_.imports[owner].push_back(local);
        }
        return local;
    };
    aes_->configure_node_scale(part,seam,frame,world_,{grid_.surfaces,grid_.incidence,grid_.offsets},
                               grid_.edges,grid_.nodes,volumes_,run.turbulence_zone,surfaces_.data());
    aes_->prepare(part,seam,frame,world_,settings,grid_.options.gamma,run.mach,grid_.nodes,locate);
    world_.local([&] {
        if (grid_.faces>grid_.edges)
            aes_->mark_walls(surfaces_.data()+grid_.edges,grid_.faces-grid_.edges,grid_.patches);
        grid_.options.motion.thermal=aes_->thermal_data();
#ifdef AERO_HAS_ROTATION
        if (motion_ && motion_->moving() && aes_->has_walls()) {
            if (motion_->velocity.empty()) motion_->prepare_velocity(part,frame);
            grid_.options.motion.velocity=motion_->velocity.data();
        }
#endif
        if (!run.use_cuda) {
            aes_->allocate_host(state_nodes(),run.uses_implicit_time());
            grid_.options.diffusion = aes_->view().rows;
            grid_.options.wall = aes_->wall.data();
        }
#ifdef AERO_HAS_PETROVGALERKIN
        // Прогонка PG всегда выполняется на хосте. Даже при расчёте на
        // карте ей нужна маска AES, чтобы исключить поправку импульса
        // стенки до вычисления старших мод и до пробы полной невязки.
        // Активная геометрия карты получает свою копию в partition_gpu.cpp.
        else if (run.pg_v_cycle) grid_.options.wall = aes_->wall.data();
#endif
        prepare_nodal_gas();
        if (!stencil_.row_owner.empty()) grid_.stencil = stencil_.view(state_nodes());
    });
}
// Привязывает строку полного или выборочного поля к общей маске и кинематике.
void PartitionOperator::apply_wall_row(Id node,double* u) const {
    aes_->initialize_wall(node,u,grid_.options);
}
// Применяет условие прилипания на собственных узлах полного поля.
void PartitionOperator::apply_wall(std::vector<double>& field) const {
    for (Id node : owned) apply_wall_row(node,field.data()+node*width_);
}

// Готовит данные ограничения шагов по опорам реконструкции.
void PartitionOperator::prepare_stencil_rates(bool cuda) {
    if (stencil_rates_) {
        auto& patch = *stencil_rates_;
        // Обмен шаблонов переносит double. Проверка нужна только для вывода
        // номера сработавшего узла: его метка должна представляться точно.
        if (probe_owner_ >= 0 && owned.size() > (MeshIndex(1) << 53)/static_cast<unsigned>(world_.size))
            throw std::overflow_error("Too many rows for stencil probe labels");
        if (!cuda) {
            patch.host_nodes.resize(patch.stride*state_nodes());
            patch.host_edges.resize(patch.stride*grid_.edges);
            patch.nodes = patch.host_nodes.data();
            patch.edges = patch.host_edges.data();
        }
        if (world_.size > 1) {
            patch.node_exchange.reset(new PartitionTransfers(nodes_, patch.stride));
            patch.edge_exchange.reset(new PartitionTransfers(edges_, patch.stride));
            patch.node_exchange->allocate(cuda);
            patch.edge_exchange->allocate(cuda);
        }
    }
}

// Согласует с соседями порядок узлов и рёбер и выделяет буферы для повторных обменов.
void PartitionOperator::connect(bool cuda, bool implicit_time) {
    // Ключ базовой сетки — номер узла в meshdec. Согласование запросов
    // общее с составной сеткой, где к номеру добавляется номер блока.
    nodes_.resolve<Id>(world_,[&](Id i) {
        return i<ids_.size()?ids_[i]:stencil_.extra_nodes[i-ids_.size()].first;
    },[&](Id global) {
        const auto it=std::lower_bound(ids_.begin(),ids_.end(),global);
        if (it==ids_.end() || *it!=global) throw MeshError("Missing requested state");
        const auto local=static_cast<Id>(it-ids_.begin());
        if (owners_[local]!=world_.rank) throw MeshError("Invalid state owner");
        return local;
    });
    Processes::Messages edge_keys;
    world_.local([&] {
        edge_keys.resize(world_.size);
        for (int p = 0; p < world_.size; ++p) {
            for (Id f : edges_.exports[p]) {
                mdec::append_word(edge_keys[p], ids_[surfaces_[f].begin]);
                mdec::append_word(edge_keys[p], ids_[surfaces_[f].end]);
            }
        }
    });
    const auto keys = world_.exchange(edge_keys);
    // Один раз сверяем порядок по глобальным номерам. На шагах MPI уже передаёт только числа.
    world_.local([&] {
        for (int p = 0; p < world_.size; ++p) {
            if (keys[p].size() % 16 || keys[p].size() / 16 != edges_.imports[p].size()) {
                throw MeshError("Interface edge count mismatch");
            }
            std::size_t k = 0;
            for (Id f : edges_.imports[p]) {
                if (mdec::read_word(keys[p], k) != ids_[surfaces_[f].begin] ||
                    mdec::read_word(keys[p], k + 8) != ids_[surfaces_[f].end]) {
                    throw MeshError("Interface edge order mismatch");
                }
                k += 16;
            }
        }
        nodes_.allocate(cuda);
        edges_.allocate(cuda);
        if (need_pressure_rate_ && world_.size > 1) {
            pressure_exchange_.reset(new PartitionTransfers(nodes_, 1));
            pressure_exchange_->allocate(false); // Поля для файлов собираются в памяти CPU.
        }
        if(sa_active() || (aes_ && aes_->view().computes_les())) {
            turbulence_exchange_.reset(new PartitionTransfers(nodes_,1));
            turbulence_exchange_->allocate(cuda);
        }
        if (sa_high_order_) {
            sa_edge_exchange_.reset(new PartitionTransfers(edges_,1));
            sa_edge_exchange_->allocate(cuda);
        }
        if (implicit_time) {
            derivative_exchange_.reset(new PartitionTransfers(edges_, 2 * width_ * width_));
            derivative_exchange_->allocate(cuda);
            if (!cuda) linear_input_.resize(state_nodes() * width_);
        }
    });
}

#ifdef AERO_WITH_KOKKOS_GPU
// Размещает данные сетки и индексы обмена в общей области памяти GPU.
void PartitionOperator::layout_gpu(bool compact_buffer) {
    gpu_->set_viscosity(aes_.get());
    gpu_->layout(grid_, compute_, owned, volumes_, state_nodes(), compact_buffer, world_.size == 1, inlets_);
#ifdef AERO_HAS_ROTATION
    if (motion_) {
        gpu_->set_spin(motion_->spin);
        motion_->device_flux=gpu_->layout_node_scalars(motion_->flux.size(),motion_->flux.data());
        if (!motion_->moments.empty()) {
            static_assert(sizeof(Coordinate)==3*sizeof(double),"unexpected coordinate layout");
            motion_->device_moments=reinterpret_cast<const Coordinate*>(
                gpu_->layout_node_scalars(3*motion_->moments.size(),motion_->moments.front().begin()));
            if (motion_->device_moments) std::vector<Coordinate>().swap(motion_->moments);
        }
        if (!motion_->arms.empty()) {
            static_assert(sizeof(rotation::StressMoment)==9*sizeof(double),"unexpected moment layout");
            const auto* ptr=gpu_->layout_node_scalars(9*motion_->arms.size(),motion_->arms.front().arm[0].values);
            if (ptr) {
                motion_->shear.moments=reinterpret_cast<const rotation::StressMoment*>(ptr);
                std::vector<rotation::StressMoment>().swap(motion_->arms);
            }
        }
        if (!motion_->velocity.empty())
            motion_->device_velocity=gpu_->layout_node_scalars(motion_->velocity.size(),motion_->velocity.data());
        const bool keep=grid_.options.motion.velocity!=nullptr; // Поля на CPU инициализируются после размещения GPU.
        if (keep) gpu_->set_wall_velocity(motion_->device_velocity);
        // Пробная раскладка возвращает nullptr. После окончательной синхронной
        // загрузки статические коэффициенты блока нужны только на устройстве.
        if (motion_->device_flux) std::vector<double>().swap(motion_->flux);
        if (!keep && motion_->device_velocity) std::vector<double>().swap(motion_->velocity);
    }
#endif
    // Один и тот же проход считает байты при пробе и размещает массивы при окончательной загрузке.
    if (sponge_) gpu_->layout_sponge(*sponge_,width_);
    if (heights_) device_heights_ = gpu_->layout_node_scalars(grid_.nodes, heights_);
    if (need_pressure_rate_) device_pressure_rate_ = gpu_->layout_node_scalars(owned.size());
    if (steady_steps_) {
        steady_steps_->values = gpu_->layout_node_scalars(grid_.nodes);
        if (rate_control_ && step_mode_ == LocalStepMode::Auto) rate_history_ = gpu_->layout_node_scalars(LocalRateLimit::Width*owned.size());
    }
    if (neighbour_limit_) {
        neighbour_limit_->scratch = gpu_->layout_node_scalars(grid_.nodes);
        if (neighbour_limit_->halo) gpu_->layout_transfers(*neighbour_limit_->halo);
    }
    if (track_time_) device_moments_ = gpu_->layout_moments(grid_.nodes);
    if (stencil_rates_) {
        auto& patch = *stencil_rates_;
        patch.nodes = gpu_->layout_node_scalars(patch.stride*state_nodes());
        patch.edges = gpu_->layout_node_scalars(patch.stride*grid_.edges);
        if (patch.node_exchange) gpu_->layout_transfers(*patch.node_exchange);
        if (patch.edge_exchange) gpu_->layout_transfers(*patch.edge_exchange);
    }
    if (!symmetry_.empty()) device_symmetry_=gpu_->layout_sector(symmetry_);
    if (sector_) {
        sector_->device_rows=gpu_->layout_sector(sector_->rows);
        sector_->device_images=gpu_->layout_sector(stencil_.images);
        if (world_.size>1 || sector_->transport) sector_->device_sums=gpu_->layout_node_scalars(sector_->sums.size());
        gpu_->layout_transfers(sector_->exchange);
    }
    gpu_->layout_transfers(nodes_);
    gpu_->layout_transfers(edges_);
    if(turbulence_exchange_) gpu_->layout_transfers(*turbulence_exchange_);
    if (sa_high_order_) sa_correction_ = gpu_->layout_node_scalars(grid_.edges);
    if (sa_edge_exchange_) gpu_->layout_transfers(*sa_edge_exchange_);
    if (derivative_exchange_) {
        gpu_->layout_transfers(*derivative_exchange_);
        gpu_->layout_linear_input(state_nodes() * width_);
    }
}

// Для компактного неявного расчёта на одной карте все эти поля вычисляются
// заново после каждой поправки. Предиктор и сборка якобиана их не занимают:
// вектора начинают запись только при входе в сам BiCGSTAB.
static implicit::KrylovScratch krylov_workspace(const residual_detail::Geometry& g,
        bool contiguous, EulerFluxResult* flux=nullptr, viscosity::Gas* gas=nullptr, viscosity::Row* rows=nullptr) {
    implicit::KrylovScratch result;
    const auto unknowns=g.nodes*g.components();
    if (contiguous) {
        // Режим доступен для одного процесса: все локальные узлы являются собственными.
        result.borrow(flux,FluxWorkspace(g.faces,g.nodes,g.nodes).bytes,unknowns);
        return result;
    }
    result.borrow(flux,g.faces*sizeof(EulerFluxResult),unknowns);
    result.borrow(rows,g.nodes*sizeof(viscosity::Row),unknowns);
    result.borrow(gas,g.nodes*sizeof(viscosity::Gas),unknowns);
    return result;
}

// Верхняя граница дополнительной памяти BDF1. У кратных рёбер CSR может объединить
// несколько вхождений в один блок. В строках owned для scalar учитываем и SA.
static MeshIndex estimated_matrix_bytes(const residual_detail::Geometry& g, const std::vector<MeshIndex>& owned,
                                        const implicit::NewtonSettings& settings,bool scalar) {
    const MeshIndex width = g.components(), block = width * width * sizeof(double);
    MeshIndex columns = owned.size(); // Одна диагональ на узел, один внедиагональный блок на соседа.
    for (auto node : owned)
        for (auto k = g.offsets[node]; k < g.offsets[node + 1]; ++k)
            if (g.incidence[k].face() < g.edges) columns = partition_bytes(columns, 1, 1);
    const MeshIndex neighbours = columns - owned.size();
    const MeshIndex neighbour_block = width * width * sizeof(implicit::LinearCoefficient);
    MeshIndex bytes = partition_bytes(0, columns, sizeof(MeshIndex));
    if (scalar) bytes=partition_bytes(bytes,settings.csgs ? neighbours : columns,sizeof(implicit::LinearCoefficient));
    bytes = partition_bytes(bytes, owned.size(), block);
    bytes = partition_bytes(bytes, neighbours, neighbour_block);
    if (implicit::mixed_linear || settings.csgs)
        bytes = partition_bytes(bytes, columns, sizeof(MeshIndex)); // Адреса в раздельной или переставленной матрице.
    bytes = partition_bytes(bytes, owned.size() + 1, sizeof(MeshIndex));       // Смещения строк.
    bytes = partition_bytes(bytes, g.offsets[g.nodes], sizeof(MeshIndex));    // Вхождение грани в строку.
    return bytes;
}

// Оценивает объём памяти неявных матриц, векторов и вязких рабочих данных.
// При scalar учитываем коэффициенты SA. В режиме modal свои поля Ньютона
// и рабочие векторы SA входят в отдельную оценку PG.
static MeshIndex implicit_storage_bytes(const residual_detail::Geometry& g, const std::vector<MeshIndex>& owned,
                                        const implicit::NewtonSettings& settings, MeshIndex gradient_bytes,
                                        const implicit::GpuMatrixPlan* plan, unsigned shared_vectors,
                                        bool shared_start, bool modal,bool scalar) {
    const MeshIndex width=g.components(), block=width*width*sizeof(double);
    // Для компактного якобиана уже известны все столбцы и выравнивание цветных проходов.
    MeshIndex bytes=plan ? implicit::gpu_matrix_bytes(*plan,scalar) : estimated_matrix_bytes(g,owned,settings,scalar);
    // Производные по концам ребра занимают два блока, граничная площадка — один.
    // До них в той же рабочей области собираются вязкие градиенты.
    const auto face_bytes = partition_bytes(partition_bytes(0, g.faces, block), g.edges, block);
    bytes = partition_bytes(bytes, 1, plan ? gradient_bytes : std::max(face_bytes, gradient_bytes));
    // В компактной раскладке решатель раскладывает исходный диагональный блок
    // в регистрах потока. Постоянная копия LU нужна только обычной раскладке.
    if (!shared_vectors) bytes = partition_bytes(bytes, owned.size(), block + width * sizeof(unsigned char));
    // История BDF2 и промежуточное поле CSGS выделяются по запросу.
    const auto capacity = std::max<MeshIndex>(1,owned.size()*width);
    if (g.options.background.active() || settings.jacobian_update_every>1) bytes = partition_bytes(bytes, owned.size(), width*sizeof(double));
    if (settings.second_order && !modal) bytes=partition_bytes(bytes,capacity,sizeof(double));
    if (settings.csgs && !plan) {
        bytes=partition_bytes(bytes,capacity,sizeof(double));
        bytes=partition_bytes(bytes,owned.size(),2*sizeof(MeshIndex)); // Порядок и обратный порядок.
        bytes=partition_bytes(bytes,g.nodes,sizeof(MeshIndex));       // Полный узел -> собственная строка.
    }
    if (owned.empty()) return partition_bytes(bytes, 2, sizeof(double)); // Рабочие адреса двух пустых буферов.
    // У PG остаётся BdfLinearSystem для средних, но поля BdfStep, в том числе
    // история BDF2, заменены собственным рабочим пространством всех мод.
    const unsigned fields=modal?0u:implicit::NewtonFieldCount-unsigned(shared_start);
    return partition_bytes(bytes, owned.size(), (fields + implicit::KrylovFieldCount-shared_vectors) *
                                                width * sizeof(double));
}

// Считает объём отложенных массивов неявного шага. Размер градиентов нужен и при повторной раскладке.
MeshIndex PartitionOperator::implicit_gpu_bytes(const implicit::NewtonSettings* settings, MeshIndex& gradient_bytes,
                                                 bool modal,bool scalar) const {
    MeshIndex extra = 0;
    gradient_bytes = 0;
    if (settings && aes_) {
        const auto v = aes_->view();
        // На смешанной сетке часть пар добавляет новые столбцы; считаем верхнюю границу до резервирования карты.
        if (!settings->compact_jacobian)
            extra = partition_bytes(extra,v.neighbour_count,
                sizeof(Id)*(1u+unsigned(implicit::mixed_linear || settings->csgs))
                +(width_*width_+unsigned(scalar))*sizeof(implicit::LinearCoefficient));
        extra = partition_bytes(extra,state_nodes()+1,sizeof(Id));
        extra = partition_bytes(extra,v.vertex_count,sizeof(viscosity::ColumnElement));
        gradient_bytes = partition_bytes(0,v.vertex_count,sizeof(viscosity::Gradient));
        if (settings->csgs) extra = partition_bytes(extra,state_nodes()-grid_.nodes,sizeof(Id));
    }
    if (settings) extra = partition_bytes(extra, 1, implicit_storage_bytes(grid_, owned, *settings, gradient_bytes,
                                                                         nullptr,0,shared_step_start_,modal,scalar));
    return extra;
}

// Оценивает память грубого уровня с учётом рабочего пространства выбранной раскладки.
MeshIndex PartitionOperator::coarse_gpu_bytes(const implicit::NewtonSettings* settings) const {
    MeshIndex coarse_bytes=0;
    if (coarse_graph_) {
        implicit::KrylovScratch scratch;
        if (world_.size==1 && aes_ && aes_->uses_device_cell_gradients() && settings && settings->compact_jacobian)
            scratch=krylov_workspace(grid_,aes_->uses_implicit_coordinates());
        coarse_bytes=multigrid::CoarseStep::storage_bytes(*coarse_graph_,owned.size(),width_,scratch,true);
    }
    return coarse_bytes;
}

// Оценивает объём по той же раскладке и резервирует память карты.
void PartitionOperator::reserve_gpu(bool compact_buffer, GpuMemoryFit& fit, const implicit::NewtonSettings* settings) {
    shared_csgs_ = settings && settings->csgs;
    shared_step_start_=settings && !settings->second_order && world_.size==1 && grid_.options.retry_nonphysical;
    MeshIndex gradient_bytes = 0;
    const bool modal=fit.pg.modal!=0;
    const bool scalar=settings && sa_active();
    MeshIndex scalar_vectors=0;
    if (scalar && !modal) {
        const auto fields=turbulence::scalar_work_fields(width_,settings->jacobian_update_every>1);
        scalar_vectors=partition_bytes(0,std::max<MeshIndex>(1,owned.size()),fields*sizeof(double));
        if (world_.size>1) scalar_vectors=partition_bytes(scalar_vectors,state_nodes(),sizeof(double));
    }
    MeshIndex extra = implicit_gpu_bytes(settings, gradient_bytes,modal,scalar);
    if (settings && settings->steady_multigrid)
        coarse_graph_=std::make_shared<multigrid::Aggregates>(grid_,owned.size(),world_.size==1 ? nullptr : owned.data());
    // Пробует разместить рабочие данные в доступной памяти GPU.
    bool compact_gas_cache=false;
    // Каждая попытка считает запас от одного исходного бюджета, в том числе
    // после выбора компактной геометрии или изменения рабочих буферов СЛАУ.
    const MeshIndex initial_budget = fit.budget;
    const auto try_layout = [&] {
        gpu_.reset(new PartitionGpu);
        gpu_->cache_compact_gas(compact_gas_cache);
        layout_gpu(compact_buffer);
        const MeshIndex coarse_bytes = coarse_gpu_bytes(settings);
        const MeshIndex implicit_bytes=partition_bytes(extra,1,scalar_vectors);
        if (fit.free_bytes) {
            // Матрицу PG размещаем сразу после раскладки. Интерполяция и
            // рабочие поля появятся позднее при первом неявном шаге.
            const auto deferred = partition_bytes(partition_bytes(implicit_bytes,1,coarse_bytes),1,fit.pg.total()-fit.pg.sparse);
            fit.budget = std::min(initial_budget, GpuMemoryFit::layout_budget(fit.free_bytes, deferred));
        }
        fit.failed = !gpu_->reserve(fit, implicit_bytes,coarse_bytes);
    };
    // Сохраняем кэш газа и нормалей, пока он помещается вместе с рабочими полями.
    // Для остальных сеток уже выбрана короткая запись по размерности элемента.
    const auto fit_common = [&] {
        try_layout();
        if (fit.failed && grid_.packed.state_nodes) {
            grid_.packed = {};
            try_layout();
        }
    };
    // Обе компактные раскладки собирают блоки в готовом графе матрицы.
    // Выбираем их по объёму фактических таблиц после осмотра связности сетки.
    const auto try_compact_geometry = [&] {
        if (world_.size==1 && settings && settings->compact_jacobian) {
            // Однопроцессная сборка берёт адреса блоков из готового графа CSR и
            // вычисляет производную в строке. Для обработки по группам буфер
            // градиентов уже входит в память AES, второй раз его не учитываем.
            if (!matrix_plan_) {
                implicit::Partition topology;
                topology.compact_jacobian=true;
                topology.shared_csgs=shared_csgs_;
                topology.host_aes=aes_->view();
                topology.host_aes.node_count=state_nodes();
                matrix_plan_=implicit::gpu_matrix_plan(grid_,owned.size(),topology);
            }
            extra=implicit_storage_bytes(grid_,owned,*settings,aes_->has_gradient_tiles() ? 0 : gradient_bytes,
                                         matrix_plan_.get(),krylov_workspace(grid_,aes_->uses_implicit_coordinates()).count,
                                         shared_step_start_,modal,scalar);
        }
        try_layout();
    };
    if (aes_ && aes_->use_affine_geometry()) {
        // На гексаэдрах сразу считаем память аффинных блоков и плиток.
        // Если нормали не помещаются, оставляем узловой газ отдельно.
        try_compact_geometry();
        if (fit.failed) grid_.packed = {};
        // Узловой газ обслуживает все грани и материал явной стадии. Сначала
        // пробуем сохранить его без массива нормалей, затем сверяем размер
        // той же аффинной геометрии с минимальным набором рабочих массивов.
        compact_gas_cache=fit.failed && !settings && world_.size==1 && aes_->view().c_des>0.;
        // Узловой газ использует каждое ребро. Сначала пробуем сохранить его,
        // освобождая необязательные таблицы осреднения материальных коэффициентов.
        const auto fit_material = [&] {
            try_compact_geometry();
            if (fit.failed && !settings && aes_->try_material_cells()) try_compact_geometry();
            if (fit.failed && !settings && aes_->try_direct_material()) {
                try_compact_geometry();
                if (fit.failed) aes_->restore_packed_material();
            }
        };
        if (fit.failed) fit_material();
        if (fit.failed && compact_gas_cache) {
            compact_gas_cache=false;
            fit_material();
        }
        std::cout << "GPU rank " << world_.rank << ": compact AES geometry, affine hexahedra" << std::endl;
    } else {
        fit_common();
    }
    const bool coordinate_jacobian = world_.size==1 && settings && settings->compact_jacobian;
    if (fit.failed && (!settings || coordinate_jacobian) && aes_ && aes_->use_coordinate_geometry(settings != nullptr)) {
        try_compact_geometry();
        std::cout << "GPU rank " << world_.rank << ": AES using resident vertex coordinates" << std::endl;
        if (!settings && !fit.failed && aes_->cache_affine_tiles(fit.budget-fit.required)) {
            // Сначала освобождаем пробный буфер, затем проверяем реальное выделение
            // всей раскладки. При нехватке свободной памяти возвращаемся к координатам.
            try_compact_geometry();
            if (fit.failed) {
                aes_->cache_affine_tiles(0);
                try_compact_geometry();
            }
        }
    }
    if (aes_ && !fit.failed) aes_->finish_device_geometry();
}

// Загружает текущее и начальное поля в размеченную память GPU.
void PartitionOperator::upload_state(const std::vector<double>& state, const std::vector<double>& initial) {
    gpu_->upload_state(state, initial);
}
#endif

// Сохраняет поле перед попыткой шага или восстанавливает его после отказа.
void PartitionOperator::copy_backup(std::vector<double>& state, std::vector<double>& backup, bool restore) {
    if (restore) gas_current_ = false;
    if(sa_active()) {
        if(restore) sa_dt_=0.;
        sa_apply(sa_step(),restore?turbulence::Operation::RestoreBackup:turbulence::Operation::SaveBackup);
    }
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) { gpu_->copy_backup(state.size(), restore); return; }
#endif
    if (restore) state = backup;
    else backup = state;
}

#ifdef AERO_WITH_KOKKOS_GPU
// Диапазоны и интегралы собираются в правой части уже принятого шага.
// На CPU переносим только частичные суммы в штатный буфер отчёта.
FlowSummary PartitionOperator::steady_report(std::uint64_t number, Report& report, std::vector<double>& host) const {
    const auto& g=gpu_->active_grid();
    const MeshIndex strips=SteadyReport::partial_size(owned.size()*width_)/SteadyReport::Columns;
    double* work=bdf_->report_workspace();
    const auto* start=bdf_->start_field();
    const SteadyReport gather{grid_.nodes,strips,grid_.dim,grid_.options.gamma,start,g.state,g.volumes,work};
    device_work::check(device_work::aero_device_steady_report(gather));
    gpu::checked(gpu::copy(host.data(),work,strips*SteadyReport::Columns*sizeof(double),gpu::Copy::ToHost));
    FlowSummary total;
    for (MeshIndex j=0; j<strips; ++j) {
        const double scale=host[18*strips+j], squares=host[19*strips+j], volume=host[20*strips+j];
        bool finite=std::isfinite(scale) && std::isfinite(squares) && std::isfinite(volume);
        for (unsigned k=0; k<=width_; ++k) {
            auto& f=total.field[k];
            f.low=std::min(f.low,host[k*strips+j]);
            f.high=std::max(f.high,host[(6+k)*strips+j]);
            const double integral=host[(12+k)*strips+j];
            finite=finite && std::isfinite(integral);
            f.integral+=integral;
        }
        if (!finite) {
            host.resize(owned.size()*width_);
            gpu::checked(gpu::copy(host.data(),start,host.size()*sizeof(double),gpu::Copy::ToHost));
            report.capture(number,host);
            gpu_->download_owned(host);
            return report.measure(number,host);
        }
        total.add_squares(scale,squares);
        total.volume+=volume;
    }
    return total;
}
#endif

// Собирает номера узлов с недопустимым газодинамическим состоянием.
bool PartitionOperator::failed_nodes(const std::vector<double>& state, std::vector<Id>& failed, bool implicit) {
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        gpu_->failed_nodes(failed, implicit);
        const auto& g = gpu_->active_grid();
        return implicit && failed.empty() && partition_detail::validation_cache(g.geometry, !g.owned, g.owned_count);
    }
#endif
    auto* cache = implicit ? partition_detail::validation_cache(grid_, world_.size == 1, owned.size()) : nullptr;
    partition_detail::failed_gas_nodes(grid_,state.data(),owned,failed,cache);
    return failed.empty() && cache;
}

// Пересобираем матрицу только при ручном изменении потока. Для BDF2 переносим предыдущий слой.
void PartitionOperator::set_flux_weights(double upwind, double hybrid) {
    if (grid_.options.upw_coeff == upwind && grid_.options.mp6_hybrid == hybrid) return;
    grid_.options.upw_coeff = upwind;
    grid_.options.mp6_hybrid = hybrid;
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) gpu_->set_flux_options(grid_.options);
#endif
    if (bdf_) {
        implicit::BdfHistory history;
        // После пересборки исчезает сохранённое начало прошлого шага и его невязка.
        previous_cfl_ = 0.;
        reset_rate_history();
        bdf_->export_history(history);
        bdf_.reset();
        if (history.dt > 0.) implicit_step().import_history(history);
    }
}

// При смене CFL печатаем переход и применённый коэффициент MP, если схема его использует.
void PartitionOperator::set_courant(double previous_cfl, double cfl, bool implicit_time) {
    auto& mp = grid_.stencil.mp5;
    mp.alpha = step_alpha(previous_cfl,cfl,implicit_time,!world_.rank,mp.enabled || mp.weno);
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) gpu_->set_alpha(mp.alpha);
#endif
}

// Для low и on достаточно отказа одного конца ребра, чтобы брать оба следа из узлов.
// Сами метки остаются узловыми, поэтому на остальные рёбра соседа отказ не распространяется.
void PartitionOperator::set_low_order(std::vector<double>& marks) {
    // Тот же обмен, что у состояния. Отметка хранится в первом компоненте строки.
#ifdef AERO_WITH_KOKKOS_GPU
    // Последняя распаковка состояния может ещё читать закреплённый буфер MPI.
    // Дожидаемся её до повторного использования этого буфера на CPU для меток.
    if (gpu_) world_.local([&] { gpu_->synchronize(); });
#endif
    halo_host(marks);
    // Обмен нужен и процессам без собственных рёбер. При глобальном первом
    // порядке шаблона нет, а все рёбра уже используют узловые значения.
    if (stencil_.nodal_traces.empty()) return;
    const Id* edges = world_.size == 1 ? nullptr : compute_.data();
    // Владелец потока заполняет общую для CPU и GPU таблицу. Значение 1
    // пропускает реконструкцию целиком, в том числе для переноса SA.
    parallel_for(computed_edges(), [&](Id k) {
        const Id e = edges ? edges[k] : k;
        auto& face = surfaces_[e];
        // При сбросе low берём постоянные ограничения из исходного шаблона.
        // Текущий флаг площадки может содержать метку предыдущего отказа.
        mark_step_face(face,stencil_.nodal_traces[e],marks.data(),width_);
    });
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) gpu_->update_surfaces(surfaces_);
#endif
}

// Собирает значения только собственных узлов в компактный буфер.
void PartitionOperator::copy_owned(const std::vector<double>& state, std::vector<double>& compact) const {
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        gpu_->download_owned(compact);
        return;
    }
#endif
    parallel_for(owned.size(), [&](std::size_t k) {
        std::copy_n(state.data() + width_ * owned[k], width_, compact.data() + width_ * k);
    });
}

// Обновляет копию текущих полей на CPU для записи результатов.
#ifdef AERO_WITH_KOKKOS_GPU
void PartitionOperator::prepare_surface_readback(std::vector<Id> slots) {
    gpu_->prepare_surface_readback(std::move(slots));
}
#endif
// Предел limit ограничивает копирование префиксом датчиков при редком выводе срезов.
void PartitionOperator::download(std::vector<double>& state, bool surface_only, std::size_t limit) const {
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        if (surface_only) gpu_->download_surface(state,limit);
        else gpu_->download(state);
    }
#else
    (void)state;
    (void)surface_only;
    (void)limit;
#endif
}

// Обменивает значения узлов после стадии на активном вычислительном устройстве.
void PartitionOperator::halo(std::vector<double>& u, double* seconds) {
    double* field = u.data();
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) field = gpu_->active_grid().state;
#endif
    nodes_.transfer(world_, {width_, field, nullptr}, device(), seconds);
    if(sa_active()) sa_exchange();
}

// Накопление выполняется там же, где хранится принятое состояние. На GPU
// за один шаг читаем только узел и его историю, без копирования поля на CPU.
void PartitionOperator::sample_accepted(const std::vector<double>& state, double dt) {
    if (!track_time_) return;
    diagnostic::Sample sample{grid_.dim, grid_.options.gamma, dt, grid_.options.background,
                              moments_.data(), state.data()};
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        sample.values = device_moments_;
        sample.state = gpu_->active_grid().state;
        if (const auto error = device_work::aero_device_sample(sample, grid_.nodes)) throw FieldError(error);
        return;
    }
#endif
    parallel_for(grid_.nodes, [&](MeshIndex i) { sample(i); });
}

// Копирует накопленные моменты поля для вывода или восстановления.
void PartitionOperator::copy_samples(std::vector<diagnostic::Moments>& target) const {
    if (!track_time_) { target.clear(); return; }
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        target.resize(grid_.nodes);
        if (!target.empty() && gpu::copy(target.data(),device_moments_,target.size()*sizeof(target[0]),
                                         gpu::Copy::ToHost)!=gpu::Status::Success)
            throw FieldError("Cannot download time averages");
        return;
    }
#endif
    target = moments_;
}

// Инициализирует накопление статистики с учётом восстановленных моментов.
void PartitionOperator::start_samples(const std::vector<double>& state, std::vector<diagnostic::Moments>& saved, bool restored) {
    if (!track_time_) { saved.clear(); return; }
    if (!restored) {
        // На GPU историю уже хранит массив устройства. Память CPU нужна только при записи снимка.
#ifdef AERO_WITH_KOKKOS_GPU
        if (!gpu_)
#endif
            moments_.resize(grid_.nodes);
        sample_accepted(state,0.);
        return;
    }
    // При смене числа процессов в файле есть все собственные строки. Заполняем
    // соседние узлы тем же обменом, что используется для начального поля газа.
    if (world_.size>1) {
        std::vector<double> pack(state.size());
        for (unsigned first=0; first<diagnostic::Moments::words; first+=width_) {
            const unsigned count=std::min<unsigned>(width_,diagnostic::Moments::words-first);
            for (auto i:owned) for (unsigned k=0;k<count;++k) pack[i*width_+k]=saved[i].get(first+k);
            halo_host(pack);
            for (Id i=0;i<grid_.nodes;++i) for (unsigned k=0;k<count;++k) saved[i].set(first+k,pack[i*width_+k]);
        }
    }
    saved.resize(grid_.nodes);
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        if (!saved.empty() && gpu::copy(device_moments_,saved.data(),saved.size()*sizeof(saved[0]),
                                        gpu::Copy::ToDevice)!=gpu::Status::Success)
            throw FieldError("Cannot restore time averages on GPU");
        saved.clear();
        return;
    }
#endif
    moments_.swap(saved);
}

// Берёт потоки записываемого слоя и возвращает dp/dt в нумерации полей вывода.
std::vector<double> PartitionOperator::output_pressure_rate(const std::vector<double>& state) {
    std::vector<double> compact, result;
    world_.local([&] {
        compact.resize(owned.size());
#ifdef AERO_WITH_KOKKOS_GPU
        if (gpu_) {
            const auto& g = gpu_->active_grid();
            const partition_detail::PressureRate rate{
                g.geometry, g.flux, g.volumes, g.state, g.owned, device_pressure_rate_};
            device_work::check(device_work::aero_device_pressure_rate(rate, owned.size()));
            // Потоки и вязкие члены остаются на карте. Для вывода нужен лишь один скаляр на узел.
            if (!compact.empty())
                gpu::checked(gpu::copy(compact.data(), device_pressure_rate_, compact.size()*sizeof(double),
                                       gpu::Copy::ToHost), "Cannot download dp_dt: ");
        } else
#endif
        {
            const partition_detail::PressureRate rate{
                grid_, flux_.data(), volumes_, state.data(), owned.data(), compact.data()};
            parallel_for(owned.size(), rate);
        }
        if (pressure_exchange_) result.resize(state_nodes());
        for (Id row = 0; row < compact.size(); ++row) {
            if (!std::isfinite(compact[row]))
                throw std::domain_error("Nonfinite dp_dt at global node " + std::to_string(ids_[owned[row]]));
            if (pressure_exchange_) result[owned[row]] = compact[row];
        }
    });
    if (!pressure_exchange_) return compact;
    // Соседу принадлежит полная строка невязки его узла, включая грани за пределами нашей подобласти.
    pressure_exchange_->transfer(world_, {1, result.data(), nullptr});
    return result;
}

namespace {
// Один заказанный столбец градиента. При локальной записи приёмник и есть
// итоговый массив. Для MPI исходные значения лежат в строках общего обмена.
class GradientOutputColumn {
public:
    // Готовит место для одного скаляра в узле. Отсутствующий заказ не выделяет память.
    GradientOutputColumn(std::vector<double>* output, Id nodes, std::vector<double>& exchange,
                         unsigned stride, unsigned offset)
        : output_(output), stride_(stride) {
        if (!output_) return;
        output_->resize(nodes);
        values_ = exchange.empty() ? output_->data() : exchange.data() + offset;
    }

    // Записывает скаляр своего узла в итоговый столбец или в строку обмена.
    void store(Id node, double value) const { values_[node * stride_] = value; }

    // Переносит скаляр из полученной строки MPI в столбец, доступный писателю.
    void unpack(Id node) const {
        if (output_) (*output_)[node] = values_[node * stride_];
    }

private:
    std::vector<double>* output_; // Итоговые значения на CPU или nullptr для отсутствующего столбца.
    unsigned stride_;            // Одна позиция у столбца, ширина записи газового поля у буфера MPI.
    double* values_ = nullptr;   // Адрес первого значения в выбранном хранилище.
};
}

// Снимок уже находится на CPU. На физической границе берём значение самого узла,
// поэтому разность между значениями на граничной площадке и в узле равна нулю.
void PartitionOperator::output_gradients(const std::vector<double>& state, std::vector<double>* rotation,
                                         std::vector<double>* schlieren) {
    const bool exchange = world_.size > 1;
    // На одном ранге узлы сразу адресуют итоговые столбцы. Для MPI ширину
    // строки задаёт уже подготовленный обмен состояния с соседними рангами.
    std::vector<double> buffer(exchange ? state.size() : 0);
    const unsigned stride = exchange ? width_ : 1;
    const GradientOutputColumn curl_column(rotation, grid_.nodes, buffer, stride, 0);
    const GradientOutputColumn density_column(schlieren, grid_.nodes, buffer, stride, 1);
    // Возвращает интегральные составляющие до деления на объём и взятия модуля.
    const auto moments=[&](Id i,diagnostic::Curl& curl,double* gradient) {
        for (auto k=offsets_[i];k<offsets_[i+1];++k) {
            const auto entry=incidence_[k];
            if (entry.face()>=grid_.edges) continue;
            const auto& face=surfaces_[entry.face()];
            const Id j=i==face.begin?face.end:face.begin;
            // Значение в середине ребра отличается от узлового на половину скачка.
            const double factor=entry.outward_flux(.5);
            if (schlieren) {
                // Первая компонента состояния — плотность Euler или пульсация плотности Linear.
                const double density_jump=state[j*width_]-state[i*width_];
                for (unsigned a=0;a<grid_.dim;++a) gradient[a]+=factor*density_jump*face.area[a];
            }
            if (rotation) {
                double jump[3]{};
                history::velocity_jump(state.data()+i*width_,state.data()+j*width_,grid_.dim,
                                       grid_.options.background.active(),jump);
                curl.add(face.area,jump,factor);
            }
        }
    };
    parallel_for(owned.size(),[&](Id row){
        const auto i=owned[row];
        diagnostic::Curl curl{};
        double gradient[3]{};
        moments(i,curl,gradient);
        if (rotation) curl_column.store(i,curl.magnitude(1./volumes_[i]));
        if (schlieren) density_column.store(i,std::sqrt(euler_detail::dot(grid_.dim,gradient,gradient))/volumes_[i]);
    });
    if (sector_) {
        // Сначала суммируем векторы в общих осях. Модули двух половин
        // складывать нельзя. Буфер и порядок обмена совпадают с невязкой.
        auto& s=*sector_;
        const unsigned size=width_+1;
        parallel_for(s.rows.size(),[&](Id k) {
            diagnostic::Curl curl{};
            double grad[3]{};
            moments(s.rows[k].node,curl,grad);
            auto* data=s.sums.data()+k*size;
            std::copy_n(curl.value,3,data);
            std::copy_n(grad,grid_.dim,data+3);
        });
        if (exchange) s.exchange.transfer(world_,{size,s.sums.data(),nullptr});
        parallel_for(s.rows.size(),[&](Id k) {
            const auto& row=s.rows[k];
            const auto* local=s.sums.data()+size*k;
            const auto* mate=s.sums.data()+size*row.mate;
            // В плоской задаче ротор перпендикулярен плоскости.
            const auto norm=[&](unsigned offset,unsigned d) {
                Coordinate total{},other{};
                std::copy_n(local+offset,d,total.begin());
                if (row.step()) {
                    std::copy_n(mate+offset,d,other.begin());
                    auto turn=s.turn;
                    turn.sine*=-row.step();
                    turn.apply(3,other.begin());
                    total=total+other;
                } else total=s.turn.axis*dot3(total,s.turn.axis);
                return coordinate_length(total)/volumes_[row.node];
            };
            if (rotation) curl_column.store(row.node,norm(0,3));
            if (schlieren) density_column.store(row.node,norm(3,grid_.dim));
        });
    }
    if (!exchange) return;
    halo_host(buffer);
    parallel_for(grid_.nodes,[&](Id i) {
        curl_column.unpack(i);
        density_column.unpack(i);
    });
}

// Заполняет узлы соседей в памяти CPU при подготовке и восстановлении расчёта.
void PartitionOperator::halo_host(std::vector<double>& u) {
    nodes_.transfer(world_, {width_, u.data(), nullptr});
}

#ifdef AERO_HAS_PETROVGALERKIN
// На хост нужны только физические границы для касательного продолжения PG.
// Внутренние потоки остаются на устройстве для последующей работы SA.
void PartitionOperator::read_pg_boundary() {
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        const auto n=grid_.faces-grid_.edges;
        if (n) {
            flux_.resize(n);
            pg::read_active(0,flux_.data(),gpu_->active_grid().flux+grid_.edges,n);
        }
    }
#endif
}

// Одна формула для локального вклада и непосредственной сборки в поле PG.
// rhs находится в памяти активного исполнителя.
void PartitionOperator::add_pg_physics(double* rhs,bool first_order,bool combine,bool sipg) {
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        const auto& g=gpu_->active_grid();
        pg::BalanceRow job{g.geometry,g.owned,g.flux,g.volumes,rhs,first_order,combine,sipg};
        device_work::check(device_work::aero_pg_balance(job,owned.size()));
        return;
    }
#endif
    pg::BalanceRow job{grid_,owned.data(),flux_.data(),volumes_,rhs,first_order,combine,sipg};
    parallel_for(owned.size(),job);
}
#endif

// Вычисляет потоки на принадлежащих процессу поверхностях и получает остальные от соседей.
bool PartitionOperator::assemble_fluxes(std::vector<double>& u, const std::vector<double>& initial,
                                        SolverTimings& timing, FluxUse use, bool trial, bool retry_boundary, bool validated_gas) {
    const bool intermediate_explicit=use==FluxUse::Intermediate;
    if (bdf_) bdf_->invalidate_spatial_balance();
    if(sa_active()) sa_exchange();
    if (aes_ && aes_->view().computes_les()) {
        // У пробной поправки Ньютона рабочая вязкость SA фиксирована. Газ нужен
        // сразу, а длина DDES понадобится только при подтверждении этой поправки.
        const bool frozen_ddes=sa_dt_>0. && aes_->view().c_des>0.;
        update_les(u,timing,frozen_ddes ? viscosity::Evaluation::DdesGasOnly : viscosity::Evaluation::LesClosure);
        ddes_filter_pending_ = frozen_ddes;
    }
    bool physical = true;
    std::vector<Id> failed;
    // Вычисляет очередной этап оператора для текущего состояния поля.
    // Индексы помечают, какие значения уже можно отправлять. Порядок
    // поверхностей и суммирования невязок при разбиении не меняется.
    residual_detail::FaceBatch tail{};
    auto* const compute_seconds=timing.counter(SolverTimings::Flux);
    const auto convective=[&](residual_detail::FaceBatch batch) {
#ifdef AERO_HAS_ROTATION
        if (motion_ && motion_->moving()) {
            rotation::Faces movement{motion_->flux.data(),motion_->spin.project(boundary_time_),0,false};
#ifdef AERO_WITH_KOKKOS_GPU
            if (gpu_) {
                movement.speed=motion_->device_flux;
                const auto& grid=gpu_->active_grid();
                // На одной карте промежуточные стадии SSPRK3 могут ждать
                // проверки до конца очереди. Нумерацию задаёт PartitionGpu::update.
                if (grid.stage_offset) movement.failure_offset=grid.stage_offset-grid.geometry.faces;
                device_work::check(device_work::aero_device_rotation_faces(batch,movement,grid.bad));
            } else
#endif
                residual_detail::cpu_face_fluxes(batch,ids_.data(),&movement);
        } else
#endif
        {
#ifdef AERO_WITH_KOKKOS_GPU
            if (gpu_) gpu_->fluxes(batch);
            else
#endif
                residual_detail::cpu_face_fluxes(batch, ids_.data());
        }
    };
    const auto finish_fluxes=[&] {
        // Скорость сетки меняет только конвективный поток. Общая сборка AES
        // обязательна также для ALE, в том числе перед вычислением строк SA.
        if (sector_ && world_.size==1) complete_sector();
        if (aes_) {
            const auto phase = viscosity::Evaluation::Full;
#ifdef AERO_WITH_KOKKOS_GPU
            if (gpu_) gpu_->viscous_fluxes(phase,!intermediate_explicit);
            else
#endif
                aes_->evaluate(u.data(), grid_.packed.gas, gas_current_ && grid_.packed.gas, phase,!intermediate_explicit);
        }
    };
    const auto check_fluxes=[&] {
#ifdef AERO_WITH_KOKKOS_GPU
        if (!gpu_) return;
#ifdef AERO_HAS_ROTATION
        // На одной карте отложенные стадии и height проверяют ошибку
        // вместе со следующей операцией. У двух частей MPI общий флаг.
        if (motion_ && motion_->moving() && (gpu_->active_grid().stage_offset ||
                (use==FluxUse::BeforeCfl && heights_ && world_.size==1))) return;
#endif
        gpu_->check_fluxes();
#endif
    };
    // Для режима с откатом сначала нужна общая проверка всего пакета.
    bool split=split_faces_ && !trial && !retry_boundary;
    bool overlap=split;
    if (aes_) {
        split=false;
        overlap=true;
    }
    const auto compute = [&] {
        WallTimer timer(compute_seconds);
        // Подготавливаем скорость до выбора режима Роу, без ветвления в цикле граней.
        sem::apply(inlets_,boundary_time_,boundary_profiles_.data());
        // Каждый процесс вычисляет назначенные ему поверхности, включая физические площадки своих узлов.
        const Id* faces = world_.size == 1 ? nullptr : compute_.data();
        auto batch =
#ifdef AERO_WITH_KOKKOS_GPU
            gpu_ ? gpu_->face_batch() :
#endif
            residual_detail::FaceBatch{grid_, faces, compute_.size(), u.data(), initial.data(), flux_.data(),
                                       nullptr, nullptr, gas_current_};
        // Флаг относится только к этому вызову после проверки того же пробного поля.
        batch.gas_current = batch.gas_current || validated_gas;
        if (!stencil_.images.empty()) {
            double* state=u.data();
#ifdef AERO_WITH_KOKKOS_GPU
            if (gpu_) state=gpu_->active_grid().state;
#endif
            update_sector_images(state,batch.gas_current?batch.geometry.packed.gas:nullptr,false);
        }
        if (first_order_start) batch.use_first_order();
        if (split && export_end_<batch.count) {
            tail=batch;
            // Первая часть уже декодирует газ для всех узлов.
            if (export_end_) tail.gas_current=true;
            tail.indices+=export_end_;
            tail.count-=export_end_;
            batch.count=export_end_;
        }
        if (!tail.count || batch.count) convective(batch);
        if (world_.size==1) finish_fluxes();
        if (!split) check_fluxes();
    };
    // GPU ставит первую часть перед упаковкой, вторую во время обмена.
    // Проверку флага выполняем после MPI_Waitall, чтобы MPI мог передавать
    // данные, пока устройство обрабатывает локальные площадки.
    if (!split) world_.local([&] {
        try { compute(); }
        catch (const BoundaryFluxFailure& e) {
            if (!trial && !retry_boundary) throw;
            if (!trial) failed.push_back(surfaces_[e.face].begin);
            physical = false;
        }
        catch (const std::domain_error&) {
            if (!trial) throw;
            physical = false;
        }
    });
    // При пробе предиктора достаточно вернуть false. После поправки Ньютона
    // или на стадии SSPRK3 нужен откат всего шага до обмена потоками между рангами.
    if (retry_boundary && !trial) {
        RejectedGasState::check(world_, failed);
    }
    // Обновляет рабочую вязкость SA вместе с пробным газовым состоянием.
    const auto update_sa=[&] {
        if (use!=FluxUse::PgGas && sa_active() && sa_dt_ == 0.)
            evaluate_sa(u,timing,false,false,false,intermediate_explicit);
    };
    if (world_.size == 1) {
        if (physical && sector_) complete_sector_diffusion();
        if (physical) update_sa();
        return physical;
    }
    // До обмена потоками все процессы должны принять одно решение об откате.
    if (trial && world_.sum(physical ? 0 : 1)) return false;
    // На стыке сосед получает тот же интегральный поток. Знак задаст его узловой список при сборке.
    EulerFluxResult* flux = flux_.data();
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) flux = gpu_->active_grid().flux;
#endif
    const auto local_fluxes=[&] {
        WallTimer timer(compute_seconds);
        if (tail.count) convective(tail);
        finish_fluxes();
    };
    auto* const exchange_seconds=timing.counter(SolverTimings::FluxExchange);
    const auto validate=[&] {
        WallTimer timer(compute_seconds);
        check_fluxes();
    };
    PartitionTransfers::ExchangeStage stage(compute,validate);
    if (overlap) edges_.overlap(world_,{width_,nullptr,flux},device(),local_fluxes,exchange_seconds,
                                false,{},split?&stage:nullptr);
    else edges_.transfer(world_,{width_,nullptr,flux},device(),exchange_seconds);
    if (sector_) {
        WallTimer timer(timing.counter(SolverTimings::FluxExchange));
        complete_sector();
        complete_sector_diffusion();
    }
    update_sa();
    return true;
}

// При откате масштабируем фактический минимум, сохраняя отношения соседних шагов.
double PartitionOperator::reduce_auto_attempt(double failed_dt,double factor) {
    sa_rate_dt_=0.;
    retry_dt_=steady_detail::reduced_time(failed_dt,factor);
    return retry_dt_;
}

// После отказа повторяем ту же попытку с половиной фактически использованного шага.
void PartitionOperator::retry_auto_step(double failed_dt) {
    // У BDF газ уже восстановлен из U_n. SA имеет собственную копию начала этого шага.
    if (sa_active()) {
        sa_dt_ = 0.;
        sa_prediction_pending_ = false;
        world_.local([&] { sa_apply(sa_step(),turbulence::Operation::RestoreStart); });
        sa_exchange();
    }
    gas_current_ = false;
    sa_rate_dt_=0.;
    retry_dt_=steady_detail::retry(retries_,failed_dt);
}

// Ищем владельца один раз. Для отчёта читаем только данные выбранного узла.
void PartitionOperator::set_rate_probe(MeshIndex id) {
    for (MeshIndex row=0; row<owned.size(); ++row)
        if (global_node(owned[row]) == id) { probe_row_ = row; break; }
    const bool owner = probe_row_ != ~MeshIndex(0);
    if (world_.sum(owner ? 1 : 0) != 1)
        throw std::invalid_argument("local_time_step_probe_node has no unique owner");
    probe_owner_ = static_cast<int>(world_.sum(owner ? static_cast<unsigned>(world_.rank) : 0));
}

// Считывает диагностику шага и число узлов с растущей невязкой.
void PartitionOperator::read_rate_probe(double accepted_dt, double* values, MeshIndex* growth_nodes) const {
    const bool review = stencil_rates_ && LocalRateLimit::review_due(rate_samples_);
    double marks[2]{};
    world_.local([&] {
        if (probe_row_ == ~MeshIndex(0)) return;
        const auto node = owned[probe_row_];
        // Читает запрошенное значение из текущего представления поля.
        const auto read = [&](const double* p) {
#ifdef AERO_WITH_KOKKOS_GPU
            if (gpu_) {
                double value;
                gpu::checked(gpu::copy(&value,p,sizeof(value),gpu::Copy::ToHost));
                return value;
            }
#endif
            return *p;
        };
        values[0] = read(steady_steps_->values+node)*(accepted_dt/minimum_step_);
        values[1] = read(bdf_->spatial_rates()+probe_row_);
        if (review) {
            // На принятый шаг уже есть общая оценка по всем сторонам шаблона.
            for (unsigned k=0; k<2; ++k) marks[k] = read(stencil_rates_->nodes + stencil_rates_->stride*node+2+k);
        }
        values[3] = rate_control_ && rate_samples_ > 1 ? read(rate_history_ + LocalRateLimit::Width*probe_row_ + LocalRateLimit::CflFraction) : 1.;
        if (sa_active()) values[2] = std::abs(read(sa_step().transport.sa.rate+node));
    });
    if (world_.size > 1) world_.broadcast(values, 4, probe_owner_);
    if (!review) return;
    if (world_.size > 1) world_.broadcast(marks, 2, probe_owner_);
    for (unsigned k=0; k<2; ++k) {
        if (marks[k] == 0.) continue;
        // Глобальный номер сетки может быть произвольным 64-битным целым.
        // Из обмена получаем только строку и владельца; сам номер читает владелец.
        const MeshIndex key = static_cast<MeshIndex>(marks[k])-1;
        const auto ranks = static_cast<unsigned>(world_.size);
        const int owner = static_cast<int>(key%ranks);
        if (owner == world_.rank) growth_nodes[k] = global_node(owned[key/ranks]);
        if (world_.size > 1) world_.broadcast(growth_nodes+k, 1, owner);
    }
}

// Меняет режим локальных шагов и сбрасывает несовместимую историю адаптации.
void PartitionOperator::set_steady_steps(LocalStepMode mode, double max_ratio) {
    // После переключения между глобальным и локальным шагами начинаем историю auto заново.
    steady_steps_->max_ratio = max_ratio;
    if (step_mode_ == mode) return; // Изменение одного потолка сохраняет историю auto и принятую попытку.
#ifdef AERO_WITH_KOKKOS_GPU
    // При старте с глобальным шагом история невязки понадобится только после включения auto.
    if (gpu_ && mode == LocalStepMode::Auto && rate_control_ && !rate_history_)
        rate_history_ = gpu_->allocate_rate_history(LocalRateLimit::Width * owned.size());
#endif
    accepted_field_ = nullptr;
    previous_cfl_ = retry_dt_ = 0.;
    retries_ = 0;
    recovered_step_ = false;
    reset_rate_history();
    rate_limited_ = rate_capped_ = 0;
    step_mode_ = mode;
    steady_steps_->local = mode != LocalStepMode::Off;
}

// Настраивает локальные псевдошаги стационарного расчёта.
void PartitionOperator::prepare_steady_steps(bool gpu, LocalStepMode mode, double max_ratio,
                                            ResidualLimit residual_limit, const AdaptiveStepSettings& adaptive_step) {
    // Адрес описания остаётся постоянным для газа, SA и матрицы на всех шагах.
    steady_steps_.reset(new SteadyNodeSteps);
    adaptive_step_ = adaptive_step;
    // В режиме work достаточно общей пространственной нормы и счётчика СЛАУ.
    // Поля с историей по узлам и межпроцессный обмен шаблонов ему не нужны.
    rate_control_=steady_detail::rate_limit(residual_limit);
    cfl_after_limit_ = residual_limit == ResidualLimit::Cfl;
    if (steady_detail::work_limit(residual_limit))
        step_spread_.reset(new SteadyStepSpread);
    if (residual_limit == ResidualLimit::Stencil) {
        stencil_rates_.reset(new StencilRateStorage);
        stencil_rates_->stride = probe_owner_ >= 0 ? 4 : 2;
    }
    set_steady_steps(mode, max_ratio);
    if (!gpu) {
        host_steps_.resize(grid_.nodes);
        steady_steps_->values = host_steps_.data();
        if (rate_control_) {
            host_rate_history_.resize(LocalRateLimit::Width*owned.size());
            rate_history_ = host_rate_history_.data();
        }
    }
}

// Готовит второй слой шагов и обмен скалярами на рёбрах между процессами.
void PartitionOperator::prepare_neighbour_step_limit(double ratio, bool cuda) {
    if (ratio == 0.) return;
    Processes::Messages needed;
    world_.local([&] {
        neighbour_limit_.reset(new NeighbourStepLimit);
        auto& limit = *neighbour_limit_;
        limit.ratio = ratio;
        if (!cuda) {
            limit.host_scratch.resize(grid_.nodes);
            limit.scratch = limit.host_scratch.data();
        }
        if (world_.size == 1) return;
        limit.halo.reset(new PartitionTransfers(world_.size, 1));
        needed.resize(world_.size);
        for (int p = 0; p < world_.size; ++p) {
            // В обычном обмене газом есть ещё узлы шаблона и вязкости. Для dt
            // берём только удалённые концы настоящих рёбер, смежных с собственным узлом.
            for (Id n : nodes_.imports[p]) {
                const bool adjacent = n < grid_.nodes && offsets_[n] != offsets_[n+1];
                needed[p].push_back(adjacent ? 1 : 0);
                if (adjacent) limit.halo->imports[p].push_back(n);
            }
        }
    });
    if (world_.size == 1) return;
    // Списки nodes_ уже согласованы при connect(). Однократно передаём
    // владельцу маску нужных позиций, сохраняя одинаковый порядок у соседей.
    const auto requested = world_.exchange(needed);
    world_.local([&] {
        auto& halo = *neighbour_limit_->halo;
        for (int p = 0; p < world_.size; ++p) {
            if (requested[p].size() != nodes_.exports[p].size())
                throw MeshError("Invalid neighbouring time-step exchange");
            for (Id i = 0; i < requested[p].size(); ++i)
                if (requested[p][i]) halo.exports[p].push_back(nodes_.exports[p][i]);
        }
        halo.allocate(cuda);
    });
}

// Уменьшает шаги до выполнения ограничения на соседних узлах.
void PartitionOperator::limit_neighbour_steps() {
    auto& limit = *neighbour_limit_;
    steady_detail::neighbours(world_,device()!=nullptr,cfl_grid(),grid_.edges,minimum_step_,maximum_step_,
        steady_steps_->values,limit,[&](double* current) {
            if (sector_) complete_sector({SectorField::Minimum,current,1,false});
            if (limit.halo) limit.halo->transfer(world_,{1,current,nullptr},device());
        });
}

#ifdef AERO_HAS_PETROVGALERKIN
// Данные принадлежат оператору и действуют до следующей сборки потока.
residual_detail::FluxCfl PartitionOperator::pg_cfl_grid() const { return cfl_grid(); }

// Поле шагов уже записано в steady_steps_. При выключенном ограничении обмен не нужен.
void PartitionOperator::limit_pg_steps(double minimum,double maximum) {
    minimum_step_=minimum;
    maximum_step_=maximum;
    if (neighbour_limit_) limit_neighbour_steps();
}
#endif

// Для общего и локального шага используем те же геометрию, газ и вязкие ограничения.
residual_detail::FluxCfl PartitionOperator::cfl_grid() const {
    const double* sa_rate = nullptr;
    if (sa_limits_step()) sa_rate = sa_step().transport.sa.diagonal;
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        const auto& g = gpu_->active_grid();
        residual_detail::FluxCfl values{g.geometry,g.flux,g.volumes,g.owned,g.owned_count,sa_rate,device_heights_,g.state};
#ifdef AERO_HAS_ROTATION
        if (motion_) values.grid_velocity=motion_->device_velocity;
#endif
        return values;
    }
#endif
    residual_detail::FluxCfl values{grid_,flux_.data(),volumes_,world_.size==1 ? nullptr : owned.data(),owned.size(),sa_rate,heights_};
#ifdef AERO_HAS_ROTATION
    if (motion_ && motion_->moving() && heights_) values.grid_velocity=motion_->velocity.data();
#endif
    return values;
}

// Одна выборка собственных граничных площадок для одноблочного и многоблочного операторов.
void history::select_wall(Wall& wall,const std::vector<Surface>& surfaces,MeshIndex edges,
                          const std::vector<MeshIndex>& patches,bool device) {
    for (MeshIndex f=edges;f<surfaces.size();++f)
        if (std::find(patches.begin(),patches.end(),surfaces[f].patch)!=patches.end()) wall.faces.push_back(f);
#ifdef AERO_WITH_KOKKOS_GPU
    if (device) {
        gpu::checked(gpu::current(&wall.storage.device));
        wall.indices=wall.storage.upload(wall.faces);
    }
#else
    (void)device;
#endif
}

// Выбирает метки patches из геометрии оператора и учитывает память индексов на карте.
void PartitionOperator::prepare_force(history::Wall& wall,const std::vector<Id>& patches) const {
#ifdef AERO_WITH_KOKKOS_GPU
    const bool device=bool(gpu_);
#else
    const bool device=false;
#endif
    history::select_wall(wall,surfaces_,grid_.edges,patches,device);
#ifdef AERO_WITH_KOKKOS_GPU
    if (wall.indices) gpu_->record_late_allocation(wall.faces.size()*sizeof(*wall.indices));
#endif
}

// Общая редукция читает только стенки. Пустая часть блока вносит нулевую нагрузку.
history::Load history::integrate_wall(const Wall& wall,Force force,bool device,const double* weights,
                                      double omega,const Coordinate* moments) {
    Load sum{};
    const auto count=wall.faces.size();
    if (!count) return sum;
#ifdef AERO_WITH_KOKKOS_GPU
    if (device) force.faces=wall.indices;
    else
#else
    (void)device;
#endif
    {
        force.faces=wall.faces.data();
        host_parallel::ensure_runtime();
    }
#ifdef AERO_HAS_ROTATION
    if (wall.torque || moments) {
        if (!weights && !moments) throw std::logic_error("torque: missing wall geometry");
        rotation::Torque work{force,weights,omega,moments};
#ifdef AERO_WITH_KOKKOS_GPU
        if (device) device_work::check(device_work::aero_device_history_torque(work,count,&sum));
        else
#endif
            history::integrate(host_parallel::Range(0,count),work,sum);
        return sum;
    }
#else
    (void)weights; (void)omega; (void)moments;
#endif
#ifdef AERO_WITH_KOKKOS_GPU
    if (device) device_work::check(device_work::aero_device_history_force(force,count,&sum.force));
    else
#endif
        history::integrate(host_parallel::Range(0,count),force,sum.force);
    return sum;
}

// Передаёт общей редукции указатели на текущий слой и геометрию выбранного исполнителя.
history::Force PartitionOperator::wall_data(const std::vector<double>& state,double reference) const {
    history::Force force{};
    const EulerFluxResult* flux=flux_.data();
    force.pressure=reference;
    if (aes_) force.law=aes_->view().law;
#ifdef AERO_HAS_ROTATION
    if (motion_) force.shear=motion_->shear;
#endif
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        const auto& g=gpu_->active_grid();
        force.grid=g.geometry;
        force.volumes=g.volumes;
        force.state=g.state;
        flux=g.flux;
    } else
#endif
    {
        force.grid=grid_;
        force.volumes=volumes_;
        force.state=state.data();
    }
    // На каждом ранге после внутренних рёбер идут собственные физические площадки.
    // Массив находится на том же исполнителе, что и принятый слой force.state.
    if (pg_wall_loads_) force.sipg_wall=flux+grid_.edges;
    return force;
}

// Суммирует по wall нагрузки принятого слоя state относительно давления reference.
history::Load PartitionOperator::wall_force(const history::Wall& wall,const std::vector<double>& state,
                                            double reference) const {
    const auto force=wall_data(state,reference);
#ifdef AERO_WITH_KOKKOS_GPU
    const bool device=bool(gpu_);
#else
    const bool device=false;
#endif
#ifdef AERO_HAS_ROTATION
    if (motion_ && (wall.torque || wall.vector_moment))
        return history::integrate_wall(wall,force,device,device?motion_->device_flux:motion_->flux.data(),
            motion_->spin.omega,wall.vector_moment?(device?motion_->device_moments:motion_->moments.data()):nullptr);
#endif
    return history::integrate_wall(wall,force,device);
}

// Используем те же адреса и ограничения, что и при выборе шага, до обновления потоков.
void PartitionOperator::sample_steps(history::Samples& samples, double dt) const {
    const auto count=samples.slots.size();
    if (!count) return;
    const bool local=steady_steps_ && steady_steps_->local;
    history::LocalSample sample{cfl_grid(),local ? steady_steps_->values : nullptr,
                                local ? dt/minimum_step_ : 1.,dt,samples.values.data()};
    sample.gas.count=count;
    sample.gas.owned=samples.slots.data();
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        if (!samples.indices) {
            gpu::checked(gpu::current(&samples.storage.device));
            samples.indices=samples.storage.upload(samples.slots);
            samples.buffer=samples.storage.allocate<history::LocalValue>(count);
            gpu_->record_late_allocation(count*(sizeof(*samples.indices)+sizeof(*samples.buffer)));
        }
        sample.gas.owned=samples.indices;
        sample.result=samples.buffer;
        device_work::check(device_work::aero_device_history_local(sample,count));
        gpu::checked(gpu::copy(samples.values.data(),sample.result,count*sizeof(*sample.result),gpu::Copy::ToHost));
        return;
    }
#endif
    parallel_for(count,sample);
}

// Вычисляет локальные шаги по CFL и возвращает общий минимум.
double PartitionOperator::prepare_local_steps(double cfl) {
    // После отказа значения в узловом массиве остаются прежними. Отношение
    // dt/minimum_step_ в интеграторе уменьшит сразу все строки газа и SA.
    if (retry_dt_ > 0.) {
        current_step_cfl_ = cfl; // После отката газа CFL тоже мог уменьшиться.
        return retry_dt_;
    }
    const bool adapting = step_mode_ == LocalStepMode::Auto && previous_cfl_ > 0.;
    const bool scale_after_limit = step_mode_ == LocalStepMode::Auto && cfl_after_limit_;
    AdaptiveStepChange change{};
    LocalRateLimit feedback{};
    if (adapting && !owned.empty()) {
        change=steady_detail::gas_change(adaptive_step_,grid_.dim,grid_.options.gamma,
            bdf_->start_field(),accepted_field_,accepted_fraction_,cfl,previous_cfl_,scale_after_limit,recovered_step_);
        change.background=grid_.options.background;
        if (sa_limits_step()) {
            const auto sa = sa_step().transport.sa;
            change.old_sa = sa.old;
            change.sa = sa.w;
            change.material = sa.nodal_material;
        }
    }
    if (adapting && rate_samples_ && !owned.empty()) {
        feedback = {rate_history_, bdf_->spatial_rates(), nullptr, gas_rate_max_, sa_rate_max_,
                    minimum_step_*change.fraction, LocalRateLimit::review_due(rate_samples_),
                    stencil_rates_ ? stencil_rates_->nodes : nullptr,
                    stencil_rates_ ? stencil_rates_->stride : 0u};
        if (sa_limits_step()) feedback.sa_rate = sa_step().transport.sa.rate;
    }
    const residual_detail::LocalSteadySteps steps{cfl_grid(),scale_after_limit?1.:cfl,change,
        steady_steps_->values,feedback,rate_samples_==1};
    double ratio=steady_steps_->max_ratio;
    if (auto* spread=step_spread()) applied_ratio_=ratio=spread->limit(ratio);
    const auto range=steady_detail::collect(world_,device()!=nullptr,steps,ratio);
    rate_limited_=range.limited;
    rate_capped_=range.capped;
    minimum_step_=range.minimum;
    maximum_step_=range.maximum;
    if (sector_) complete_sector({SectorField::Minimum,steady_steps_->values,1,false});
    if (neighbour_limit_) limit_neighbour_steps();
    current_step_cfl_ = cfl;
    return steady_detail::proposed_time(minimum_step_,maximum_step_,scale_after_limit,cfl);
}

// Находит допустимый шаг по собственным узлам и берёт минимум по всем процессам.
double PartitionOperator::cfl_step(double cfl) {
    if (steady_steps_ && steady_steps_->local) return prepare_local_steps(cfl);
    // Пустая подобласть не ограничивает шаг. Минимум по процессам выбирает конечное значение.
    double local = std::numeric_limits<double>::infinity();
    world_.local([&] {
#ifdef AERO_WITH_KOKKOS_GPU
        if (gpu_) {
#ifdef AERO_HAS_ROTATION
            // Если расчёт высот обнаружил недопустимый газ, в первую очередь
            // сообщаем об ошибке предшествующего пакета потоков, как и без очереди.
            if (motion_ && motion_->moving() && heights_ && world_.size==1) {
                try {
                    local=residual_detail::gpu_flux_cfl(cfl_grid(),cfl,nullptr,ids_.data());
                } catch (const std::domain_error&) {
                    gpu_->check_fluxes();
                    throw;
                }
                gpu_->check_fluxes();
                return;
            }
#endif
            local = residual_detail::gpu_flux_cfl(cfl_grid(), cfl, nullptr, ids_.data());
            return;
        }
#endif
        local = residual_detail::cpu_flux_cfl(cfl_grid(), cfl, ids_.data());
    });
    const double dt = world_.minimum(local);
    if (!std::isfinite(dt)) {
        throw std::domain_error("No finite global CFL step");
    }
    return dt;
}

// Раскладываем только собственные компоненты x, затем используем обычный обмен узлами.
 // На GPU и рабочее поле, и индексы упаковки остаются в памяти выбранной карты.
const double* PartitionOperator::extend_linear_vector(const double* compact) {
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) return nodes_.extend(world_,gpu_->linear_input(),compact,
                                   gpu_->active_grid().owned,owned.size(),true);
#endif
    return nodes_.extend(world_,linear_input_.data(),compact,owned.data(),owned.size(),false);
}

// Задаёт обмены и редукции распределённой линейной системы.
implicit::Partition PartitionOperator::linear_partition() {
    implicit::Partition part;
    if (sector_) part.sector=[this](double* data,bool scalar,bool compact) {
        complete_sector({scalar?SectorField::Scalar:SectorField::Gas,data,scalar?1u:width_,compact});
    };
    if (world_.size==1) part.trial_flux=flux_.data();
#ifdef AERO_WITH_KOKKOS_GPU
    part.shared_csgs = shared_csgs_;
    part.gpu_matrix_plan = matrix_plan_;
    part.coarse_graph = coarse_graph_;
    if (gpu_ && shared_step_start_) part.step_start=gpu_->step_start_buffer();
    // Пробная steady_residual(false) не сохраняет строки в correction.
    // Поэтому multigrid может удерживать там сглаживатель до конца поиска.
    if (gpu_) part.coarse_product_persistent=true;
    if (gpu_ && world_.size==1) part.trial_flux=gpu_->active_grid().flux;
#endif
    part.steady_steps = steady_steps_.get();
#ifdef AERO_HAS_ROTATION
    if (motion_ && motion_->moving()) {
        part.motion.frame.spin=motion_->spin;
        part.motion.frame.frozen=part.steady_steps!=nullptr;
        part.motion.speed=motion_->device_flux ? motion_->device_flux : motion_->flux.data();
        part.phase_time=&boundary_time_;
    }
#endif
    if (part.steady_steps && sponge_) part.absorption.rows=sponge_->rows();
    if (aes_) {
        part.host_aes = aes_->view();
        part.compact_jacobian = compact_jacobian_;
        part.host_aes.node_count = state_nodes();
        part.active_aes = part.host_aes;
#ifdef AERO_WITH_KOKKOS_GPU
        if (gpu_) {
            part.active_aes = gpu_->viscosity_view();
            if (world_.size==1 && part.compact_jacobian && (part.active_aes.affine || part.active_aes.tetra.cells)) {
                part.krylov_scratch=krylov_workspace(grid_,aes_->uses_implicit_coordinates(),gpu_->active_grid().flux,
                                                     part.active_aes.gas,part.active_aes.rows);
            }
        }
#endif
    }
    if (world_.size == 1) return part;
    part.rows = owned.size();
    part.faces = compute_.size();
    part.host_owned = part.owned = owned.data();
    part.computed = compute_.data();
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        part.owned = gpu_->active_grid().owned;
        part.computed = gpu_->active_grid().computed;
    }
#endif
    part.checked = [this](const std::function<void()>& work) { world_.local(work); };
    part.reduce = [this](double value, bool maximum) { return world_.reduce_double(value, maximum); };
    part.extend_vector = [this](const double* x) { return extend_linear_vector(x); };
    part.share_state = [this](double* u) { nodes_.transfer(world_, {width_, u, nullptr}, device()); };
    part.share_blocks = [this](double* blocks) {
        derivative_exchange_->transfer(world_, {2 * width_ * width_, blocks, nullptr}, device());
    };
    return part;
}

// Геометрия и обмены, которыми будет пользоваться матрица на этом процессе.
implicit::LinearGrid PartitionOperator::linear_grid() {
    int id = -1;
    const auto* active = &grid_;
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        gpu::checked(gpu::current(&id));
        active = &gpu_->active_grid().geometry;
    }
#endif
    return {grid_, *active, id, linear_partition()};
}

// Лениво создаёт неявный интегратор подобласти.
implicit::BdfStep& PartitionOperator::implicit_step() {
    if (!bdf_) {
        const auto grid = linear_grid();
        bdf_.reset(new implicit::BdfStep(grid.host, grid.active, grid.device, grid.partition));
    }
    return *bdf_;
}

// Подключает актуальные CPU- или GPU-поля к неявному интегратору.
PartitionOperator::ImplicitFields PartitionOperator::implicit_fields(
        std::vector<double>& state, const std::vector<double>& initial) {
    if (!bdf_) world_.local([&] { implicit_step(); });
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        const auto& fields = gpu_->active_grid();
        return {fields.state, fields.initial, fields.volumes, fields.flux};
    }
#endif
    return {state.data(), initial.data(), volumes_, flux_.data()};
}

// Межпроцессное ребро вычисляет тот же владелец, который строил обе строки его реконструкции.
void PartitionOperator::collect_stencil_rates(const double* sa_rate, const EulerFluxResult* flux) {
    using residual_detail::StencilRates;
    auto& patch = *stencil_rates_;
    const auto* geometry = &grid_;
    const MeshIndex* computed = world_.size == 1 ? nullptr : compute_.data();
    const MeshIndex* owners = world_.size == 1 ? nullptr : owned.data();
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        const auto& device_grid = gpu_->active_grid();
        geometry = &device_grid.geometry;
        computed = device_grid.computed;
        owners = device_grid.owned;
    }
#endif
    const bool reconstruct_sa = sa_rate && sa_high_order_;
    const LocalRateLimit feedback{rate_history_,bdf_->spatial_rates(),sa_rate,gas_rate_max_,sa_rate_max_,0.,true,nullptr,0};
    StencilRates work{geometry->stencil, geometry->surfaces, geometry->incidence, geometry->offsets,
        owners, computed, grid_.edges, feedback, flux, patch.nodes, patch.edges,
        first_order_start, reconstruct_sa, grid_.options.upw_coeff, grid_.options.mp6_hybrid, StencilRates::NodeGrowth,
        probe_owner_ >= 0 ? static_cast<unsigned>(world_.size) : 0u, static_cast<unsigned>(world_.rank)};
    // Обрабатывает один выбранный диапазон или набор узлов текущей операции.
    const auto visit = [&](StencilRates::Pass pass, MeshIndex count) {
        work.pass = pass;
        world_.local([&] {
#ifdef AERO_WITH_KOKKOS_GPU
            if (gpu_) {
                device_work::check(device_work::aero_device_stencil_rates(work,count));
                return;
            }
#endif
            parallel_for(count,work);
        });
    };
    // Сначала передаём результаты проверки владельцев на удалённые строки реконструкции.
    visit(StencilRates::NodeGrowth, owned.size());
    if (patch.node_exchange) patch.node_exchange->transfer(world_, {patch.stride,patch.nodes,nullptr}, device());
    visit(StencilRates::Edges, computed_edges());
    if (patch.edge_exchange) patch.edge_exchange->transfer(world_, {patch.stride,patch.edges,nullptr}, device());
    // После обмена каждому владельцу доступны все внутренние рёбра его контрольного объёма.
    visit(StencilRates::Volumes, owned.size());
}

// Возвращает максимальную невязку SA либо ноль при выключенной модели.
double PartitionOperator::steady_sa_rate() {
    if (sa_active()) return sa_max(sa_step(),turbulence::Norm::Rate);
    return 0.;
}

// Вычисляет стационарную невязку и обновляет диагностику принятого поля.
double PartitionOperator::steady_residual(std::vector<double>& state, const std::vector<double>& initial, bool accepted,
                                          bool observe) {
    const auto fields = implicit_fields(state, initial);
    const bool sample = accepted && step_mode_ == LocalStepMode::Auto;
    // Диагностике нужны свежие нормы и на переходе порядка, когда историю не пополняем.
    const bool keep_rows = (sample && rate_control_) || ((sample || observe) && probe_row_ != ~MeshIndex(0));
    const bool keep_balance = sample && sa_active() && !aes_->view().c_des;
    const double gas = bdf_->spatial_rate_norm(fields.volumes, fields.flux, keep_rows, keep_balance,fields.state);
    const double sa = steady_sa_rate();
    if (sample && rate_control_) {
        gas_rate_max_ = gas;
        sa_rate_max_ = sa;
        ++rate_samples_;
        // Среднее предыдущих слоёв ещё доступно: текущий слой войдёт в него
        // при выборе следующего шага. Остальные 31 слой обхода шаблона и MPI-обменов не требуют.
        if (stencil_rates_ && LocalRateLimit::review_due(rate_samples_)) {
            const double* sa_rate = nullptr;
            if (sa_limits_step()) sa_rate = sa_step().transport.sa.rate;
            collect_stencil_rates(sa_rate, fields.flux);
        }
    }
    return std::max(gas, sa);
}

// Пробует грубосеточную коррекцию по текущему расписанию.
void PartitionOperator::try_steady_multigrid(std::vector<double>& state,const std::vector<double>& initial,
                                            double dt,const implicit::NewtonSettings& settings,SolverTimings& timing) {
    const auto fields=implicit_fields(state,initial);
    // SA уже завершил шаг. Во время проб меняются только газовые поля и потоки.
    const auto measure=[&] {
        if (!assemble_fluxes(state,initial,timing,FluxUse::Immediate,true)) return HUGE_VAL;
        try {return steady_residual(state,initial,false);}
        catch (const std::domain_error&) {return HUGE_VAL;}
    };
    steady_detail::try_multigrid(world_,coarse_schedule_,*bdf_,fields.state,fields.initial,fields.volumes,
        fields.flux,dt,settings,steady_sa_rate(),measure,[&] {assemble_fluxes(state,initial,timing);});
}

// Выполняет неявный шаг газа с согласованным обновлением турбулентности.
implicit::NewtonResult PartitionOperator::advance_bdf(std::vector<double>& state, const std::vector<double>& initial,
        double dt, const implicit::NewtonSettings& settings, SolverTimings& timing, const std::function<bool()>& validate) {
    const auto fields = implicit_fields(state, initial);
    // При попадании в t_fo или срок вывода сокращаем все узловые шаги в одной пропорции.
    // На протяжении Ньютона, включая пробные поправки и обновления SA, шаги уже зафиксированы.
    const double dt_or_fraction = steady_detail::step_fraction(steady_steps_.get(),dt,minimum_step_);
    // При каждой поправке используем тот же поток и ту же реконструкцию из main.txt.
    // В матрицу поправки входят производные выбранного потока первого порядка.
    const auto refresh = [&] {
        const bool validated_gas = validate && validate();
        assemble_fluxes(state, initial, timing, FluxUse::Immediate, false, bool(validate), validated_gas);
    };
    // Все пробы газового блока используют одну рабочую вязкость. При откате
    // предиктора восстанавливается только газ: поле SA ещё не изменялось.
    const auto trial = [&] {
        const bool validated_gas = validate && validate();
        return assemble_fluxes(state, initial, timing, FluxUse::Immediate, true, false, validated_gas);
    };
    std::function<implicit::TransportResult()> advance_transport;
    if (sa_active()) {
        sa_settings_ = settings;
        begin_sa_linear_step(!validate);
        sa_dt_ = dt_or_fraction;
        sa_bdf2_ = settings.second_order;
        // Допуск от начального физического дефекта фиксируется один раз до
        // газового блока. Последующие согласования используют те же w_n и w_(n-1).
        const auto start = sa_step();
        sa_target_=turbulence::begin_layer(world_,start,settings.newton_relative,device()!=nullptr);
        advance_transport = [&] {
            return turbulence::scaled(evaluate_sa(state,timing,false,true),sa_target_,settings.newton_relative);
        };
    }
    const auto result=bdf_->advance(fields.state, fields.initial, fields.volumes, fields.flux, dt_or_fraction,
                                    settings, refresh, trial, {}, timing.bdf_phases(), !validate,
                                    0., {}, advance_transport);
    if(sa_active()) {
        commit_sa_linear_step(dt);
        if(sa_bdf2_) sa_apply(sa_step(),turbulence::Operation::CommitHistory);
        sa_previous_dt_=sa_bdf2_?dt:0.; sa_dt_=0.;
    }
    if (settings.steady_multigrid) try_steady_multigrid(state,initial,dt_or_fraction,settings,timing);
    if (step_mode_ == LocalStepMode::Auto) {
        accepted_field_ = fields.state;
        previous_cfl_ = current_step_cfl_;
        accepted_fraction_ = dt_or_fraction;
        recovered_step_ = retry_dt_ > 0. || result.linear_iterations >= 100;
        retries_ = 0;
        retry_dt_ = 0.;
    }
    return result;
}

// Обновляет собственные узлы на одной стадии интегратора.
void PartitionOperator::update_owned(explicit_detail::Stage stage, std::vector<double>& start, double dt,
                                     std::vector<double>& state, bool save_original, const std::vector<double>* backup, bool last) {
    // На промежуточных стадиях SSPRK3 и при отдельной релаксации маска пуста.
    const auto absorption=last && sponge_ ? sponge_->stage : sponge::Stage{};
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        gpu_->set_stage_sponge(absorption);
        if (sa_active() && !gpu_->has_stage_material()) {
            auto step=sa_step(); step.stage=stage; step.dt=dt; step.save_stage_start=save_original;
            sa_apply(step,turbulence::Operation::Explicit);
        }
        gpu_->update(stage, dt, save_original, backup != nullptr, last || world_.size>1);
        if (!symmetry_.empty()) apply_symmetry(state,false);
        return;
    }
#endif
    const Id* nodes = world_.size == 1 ? nullptr : owned.data();
    // На всех узлах одно число уравнений. Выбираем перед стадией тот же вариант
    // сборки строки, что и на GPU: длина суммы потоков известна при компиляции.
    const viscosity::Operator* transport = nullptr;
    // На одном процессе обновлены все узлы. Вычисляем вязкость, пока новое состояние
    // ещё в кэше. Для MPI ждём обмена и готовим вязкость сразу для своих и соседних узлов.
    if (!nodes && grid_.packed.gas && aes_) transport = &aes_->view();
    const turbulence::View* sa = nullptr;
    if (sa_active()) sa = &aes_->view().sa;
    partition_detail::Index bad = ~partition_detail::Index(0);
    partition_detail::Grid g{};
#ifdef AERO_HAS_ROTATION
    if (motion_) g.spin=motion_->spin;
#endif
    g.absorption=absorption;
    g.geometry=grid_;
    g.flux=flux_.data();
    g.owned=nodes;
    g.owned_count=owned.size();
    g.volumes=volumes_;
    g.state=state.data();
    g.original=start.data();
    g.bad=&bad;
    host_parallel::ensure_runtime();
    const auto save = partition_detail::stage_save(save_original, g.original, backup ? backup->data() : nullptr);
    partition_detail::advance_rows<false>(host_parallel::Execution(),g,stage,dt,save,transport,sa);
    if (bad!=~partition_detail::Index(0))
        throw std::domain_error("Invalid Euler stage state at global node " + std::to_string(ids_[bad]));
    if (!symmetry_.empty()) apply_symmetry(state,false);
    gas_current_ = world_.size == 1;
}

// Возвращает номер устройства; отрицательное значение соответствует CPU.
PartitionGpu* PartitionOperator::device() const {
#ifdef AERO_WITH_KOKKOS_GPU
    return gpu_.get();
#else
    return nullptr;
#endif
}

}
