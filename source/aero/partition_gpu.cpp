#include "../parallel/backend.h"
#include "../parallel/device_check.h"
#include "partition_gpu.h"
#include "mpi_calibration.h"
#include "partition_transfers.h"
#include "../bc/sem/inlets.h"
#include "../residual/boundary_flux_failure.h"
#include "../reconstruction/device_stencil.h"
#include "../parallel/update_compact.h"
#include "../parallel/device_work.h"
#include "rank_gpu.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <set>

namespace aero {
// Оба прохода раскладки используют один план. При проверке лимита памяти
// storage_ только считает байты и не выделяет массивы на карте.
void PartitionGpu::layout_transfers(PartitionTransfers& plan) {
    plan.layout_gpu(storage_);
}

namespace {
// Преобразует ошибку GPU в исключение с контекстом MPI-подобласти.
void gpu_check(aero::gpu::Status status) {
    gpu::checked(status, "MPI GPU: ");
}
}
// Замеряем рабочее ядро потока на одинаковых гранях с узловыми состояниями на всех GPU.
// Геометрия и данные уже на устройстве, поэтому время обменов в замер не входит.
double PartitionGpu::measure_flux_rate(ResidualOptions options, std::size_t count, MeshIndex budget) {
    PartitionGpu sample;
    FluxProbe probe(options,count);
    auto& batch=probe.batch;
    // Размечает очередной набор массивов в общем буфере GPU.
    const auto layout = [&] {
        batch.geometry.surfaces = sample.storage_.upload(probe.faces);
        batch.state = sample.storage_.upload(probe.state);
        batch.flux = sample.storage_.allocate<EulerFluxResult>(count);
        sample.grid_.bad = sample.storage_.allocate<residual_detail::Index>(1);
    };
    layout();
    GpuMemoryFit fit;
    fit.budget = budget;
    if (!sample.reserve(fit))
        return 0;
    layout();
    check(aero::gpu::fill_async(sample.grid_.bad, 0xff, sizeof(*sample.grid_.bad), nullptr));
    // Запускает измеряемое вычислительное ядро на выбранном GPU.
    const auto launch = [&] { device_work::check(device_work::aero_device_flux_probe(batch,sample.grid_.bad)); };
    const auto rate=probe.speed(launch,[]{gpu_check(aero::gpu::wait(nullptr));});
    sample.check_kernel("calibration");
    return rate;
}
// Раскладка карт общая для солвера и постпроцессора FW-H.
void select_partition_gpu(const Processes& world, const std::vector<int>& devices) {
    select_rank_gpu(world,devices);
}
// Проверяет статус операции GPU и преобразует ошибку в исключение.
void PartitionGpu::check(aero::gpu::Status status) {
    gpu_check(status);
}
// Ожидает завершения операций GPU перед чтением результатов на CPU.
void PartitionGpu::synchronize() {
    check(aero::gpu::wait(nullptr));
}
// Измеряет доступную память GPU и применяет ограничения пользователя.
void query_gpu_memory(GpuMemoryFit& fit, const std::vector<double>& limits, const Processes& world) {
    std::size_t available = 0, total = 0;
    gpu_check(aero::gpu::memory_info(&available, &total));
    fit.free_bytes = available;
    // До построения раздела известен только базовый запас устройства.
    fit.budget = GpuMemoryFit::layout_budget(fit.free_bytes, 0);
    if (!limits.empty()) {
        if (limits.size() != 1 && limits.size() != static_cast<std::size_t>(world.size))
            throw std::invalid_argument("mpi_gpu_memory_mib: expected one value or one limit per MPI rank");
        const long double bytes =
            static_cast<long double>(limits[limits.size() == 1 ? 0 : world.rank]) * 1048576;
        if (bytes < fit.budget)
            fit.budget = static_cast<MeshIndex>(bytes);
    }
}
// Освобождает принадлежащие объекту ресурсы при завершении его времени жизни.
PartitionGpu::Storage::~Storage() {
    if (base)
        aero::gpu::release(base);
}
// Размечает массивы геометрии, полей и рабочих данных в едином буфере GPU.
void PartitionGpu::layout(residual_detail::Geometry g,
                          const std::vector<MeshIndex>& computed, const std::vector<MeshIndex>& owned,
                          const double* volumes, std::size_t state_nodes, bool compact_buffer,
                          bool whole_mesh, sem::Inlets& inlets) {
    const auto cache_start=storage_.used;
    grid_.filtered_gas=nullptr;
    const bool cache_normals=g.packed.state_nodes!=0;
    if (compact_gas_cache_) g.packed.state_nodes=state_nodes;
    g.packed.gas = storage_.allocate<EulerState>(g.packed.state_nodes);
    g.packed.normals = storage_.allocate<residual_detail::FaceNormal>(cache_normals ? g.edges : 0);
    cache_bytes_=storage_.used-cache_start;
    // Граничные условия обращаются к исходному полю лишь на физических площадках.
    // Сохраняем отображение на CPU до замены адреса геометрии адресом устройства.
    const auto boundary_count = g.faces - g.edges;
    if (storage_.base) {
        boundary_nodes_.resize(boundary_count);
        parallel_for(boundary_count, [&](MeshIndex i) { boundary_nodes_[i] = g.surfaces[g.edges+i].begin; });
    }
    g.initial_on_boundary = true;
    // Эти копии определяются геометрией шаблона, а не свободной памятью конкретной карты.
    if (!storage_.base)
        compact_slopes_.inspect_edges(g.stencil,g.surfaces);
    g.surfaces = upload_records<residual_detail::Surface32>(storage_,g.faces,g.surfaces.wide);
    g.incidence = upload_records<residual_detail::OrientedFace32>(storage_,g.offsets[g.nodes],g.incidence.wide);
    g.offsets = upload_indices(storage_,g.nodes+1,g.offsets.wide);
    grid_.volumes = storage_.allocate(g.nodes, volumes);
    g.patches = inlets.upload(storage_, g.patches);
    if (!storage_.base) compact_slopes_.prepare(g.stencil);
    const auto exceptions=compact_slopes_.bind(g.stencil);
    compact_slopes_.use_edge_data(g.stencil,g.surfaces);
    const auto reconstruction_start=storage_.used;
    g.stencil = upload_reconstruction_stencil(storage_,g.stencil,exceptions,
        g.options.variables==ResidualVariables::CharacteristicFlux);
    reconstruction_bytes_=storage_.used-reconstruction_start;
    if (storage_.base) compact_slopes_=CompactSlopes{};
    if (aes_) {
        viscosity::FlowScratch fields{};
        if (aes_->uses_implicit_coordinates()) {
            const FluxWorkspace layout(g.faces,state_nodes,aes_->view().row_count);
            grid_.flux = reinterpret_cast<EulerFluxResult*>(storage_.allocate<unsigned char>(layout.bytes));
            fields = layout.viscosity_fields(grid_.flux);
        }
        viscous_grid_ = aes_->upload(storage_,state_nodes,aes_->uses_implicit_coordinates() ? &fields : nullptr);
        g.options.diffusion = viscous_grid_.rows;
        g.options.wall = storage_.upload(aes_->wall);
        g.options.motion.thermal=storage_.upload(aes_->thermal);
        viscous_grid_.no_slip=g.options.wall;
        viscous_grid_.node_scale.graph={g.surfaces,g.incidence,g.offsets};
        viscous_grid_.node_scale.volume=grid_.volumes;
        // На одном процессе обновляются все узлы. Соседние значения MPI могут
        // измениться при обмене, поэтому там материал готовится после обмена.
        if (whole_mesh && g.packed.state_nodes && g.packed.state_nodes==owned.size())
            grid_.filtered_gas=storage_.allocate(1,&viscous_grid_);
    }
    grid_.geometry = g;
    grid_.computed = whole_mesh ? nullptr : storage_.upload(computed);
    grid_.owned = whole_mesh ? nullptr : storage_.upload(owned);
    grid_.computed_count = computed.size();
    grid_.owned_count = owned.size();
    if (!aes_ || !aes_->uses_implicit_coordinates())
        grid_.flux = storage_.allocate<EulerFluxResult>(g.faces);
    const unsigned width = g.dim + 2;
    if (state_nodes > std::numeric_limits<std::size_t>::max() / width)
        throw std::length_error("GPU state too large");
    grid_.initial = storage_.allocate<double>(boundary_count * width);
    grid_.state = storage_.allocate<double>(state_nodes * width);
    if (g.options.retry_nonphysical) {
        accepted_state_ = storage_.allocate<double>(state_nodes * width);
        grid_.failed_count = storage_.allocate<partition_detail::Index>(1);
        grid_.failed_nodes = storage_.allocate<partition_detail::Index>(owned.size());
    }
    if (compact_buffer)
        // На целой сетке SSPRK и откат сохраняют одно U_n до конца попытки.
        // При MPI компактные собственные строки и полный буфер отката различаются.
        grid_.original = whole_mesh && g.options.retry_nonphysical ? accepted_state_ :
                         storage_.allocate<double>(owned.size() * (g.dim + 2));
    grid_.bad = storage_.allocate<partition_detail::Index>(1);
}
// Пробует зарезервировать рассчитанный объём и передаёт фактическую потребность планировщику.
bool PartitionGpu::reserve(GpuMemoryFit& fit, MeshIndex implicit_bytes, MeshIndex coarse_bytes) {
    fit.array_count = storage_.array_count;
    fit.layout_bytes = storage_.used;
    fit.reconstruction_bytes=reconstruction_bytes_;
    fit.cache_bytes=cache_bytes_;
    fit.implicit_bytes=implicit_bytes;
    fit.coarse_bytes=coarse_bytes;
    fit.required = fit.total_bytes();
    if (fit.required > fit.budget)
        return false;
    void* memory = nullptr;
    const auto status = aero::gpu::allocate(&memory, storage_.used);
    if (status == aero::gpu::Status::OutOfMemory) {

        return false;
    }
    check(status);
    storage_.base = static_cast<unsigned char*>(memory);
    storage_.capacity = storage_.used;
    storage_.used = 0;
    return true;
}
// Переносит на GPU начальные значения для граничных условий.
void PartitionGpu::upload_boundary_initial(const std::vector<double>& initial) {
    if (boundary_nodes_.empty()) return;
    const auto width = grid_.geometry.components();
    std::vector<double> values(boundary_nodes_.size() * width);
    // Соседние площадки одной метки могут иметь разные начальные условия.
    // Копируем все компоненты без усреднения, в том же порядке, что и площадки.
    parallel_for(boundary_nodes_.size(), [&](MeshIndex i) {
        std::copy_n(initial.data() + width*boundary_nodes_[i], width, values.data() + width*i);
    });
    check(gpu::copy(grid_.initial, values.data(), values.size()*sizeof(double), gpu::Copy::ToDevice));
}
// Загружает текущее и начальное поля в размеченную память GPU.
void PartitionGpu::upload_state(const std::vector<double>& state, const std::vector<double>& initial) {
    gas_current_ = false;
    if (storage_.used != storage_.capacity)
        throw std::logic_error("GPU layout changed after reservation");
    if (grid_.geometry.packed.normals)
        residual_detail::gpu_prepare_face_normals(grid_.geometry);
    if (viscous_grid_.affine_cells && viscous_grid_.tetra.cells)
        std::cout << "GPU AES: affine cells " << viscous_grid_.affine_cells
                  << " of " << viscous_grid_.cell_count << std::endl;
    if (viscous_grid_.tetra.cached_cells)
        device_work::check(device_work::aero_device_prepare_tetra_volumes(viscous_grid_));
    if (!state.empty()) {
        check(aero::gpu::copy(grid_.state, state.data(), state.size() * sizeof(double), aero::gpu::Copy::ToDevice));
        upload_boundary_initial(initial);
    }
    // Ядро меняет индекс только при ошибке. На обычной стадии процессору достаточно
    // дождаться ядра и прочитать закреплённое слово, без отдельной передачи PCIe.
    if (!error_index_.host()) {
        const auto status = error_index_.allocate(grid_.failed_count ? 2 : 1);
        if (status != aero::gpu::Status::OutOfMemory)
            check(status);
    }
    if (error_index_.device()) {
        *error_index_.host() = ~partition_detail::Index(0);
        grid_.bad = error_index_.device();
        // Второе слово того же закреплённого буфера хранит число отказов.
        // После обязательного ожидания стадии его уже можно читать на CPU.
        if (grid_.failed_count) grid_.failed_count = error_index_.device() + 1;
    } else {
        check(aero::gpu::fill_async(grid_.bad, 0xff, sizeof(*grid_.bad), nullptr));
    }
}
// Проверяет ошибку ядра и сообщает фазу и отказавший узел.
void PartitionGpu::check_kernel(const char* phase, bool checking_flux) {
    partition_detail::Index bad;
    if (error_index_.device()) {
        synchronize();
        bad = *error_index_.host();
    } else {
        check(aero::gpu::copy(&bad, grid_.bad, sizeof(bad), aero::gpu::Copy::ToHost));
    }
#ifdef AERO_HAS_ROTATION
    // В одной очереди минимальный код соответствует первому отказавшему ядру,
    // а внутри него — наименьшему индексу. Порядок диапазонов повторяет порядок
    // запуска SSPRK3 после проверки первых потоков, до принятия шага.
    if (grid_.stage_offset) {
        grid_.stage_offset=0;
        if (bad!=~partition_detail::Index(0)) {
            bad%=grid_.owned_count+grid_.geometry.faces;
            if (bad>=grid_.owned_count) {
                bad-=grid_.owned_count;
                checking_flux=true;
                phase="flux";
            }
        }
    }
#endif
    if (bad != ~partition_detail::Index(0)) {
        // Пробное поле предиктора может быть отклонено. Следующая проверка
        // должна видеть ошибки нового запуска, поэтому сбрасываем отметку после чтения.
        if (error_index_.device()) *error_index_.host() = ~partition_detail::Index(0);
        else check(aero::gpu::fill_async(grid_.bad, 0xff, sizeof(*grid_.bad), nullptr));
        if (checking_flux && bad >= grid_.geometry.edges && bad < grid_.geometry.faces)
            throw BoundaryFluxFailure(bad);
        throw std::domain_error(std::string("MPI GPU ") + phase + " at local index " + std::to_string(bad));
    }
}
// Обновляет геометрию площадок в памяти GPU.
void PartitionGpu::update_surfaces(const std::vector<residual_detail::Surface>& surfaces) {
    check(update_records(grid_.geometry.surfaces,0,surfaces.size(),surfaces.data()));
}
// Собирает представление данных для обработки площадок на GPU.
residual_detail::FaceBatch PartitionGpu::face_batch() const {
    return {grid_.geometry, grid_.computed, grid_.computed_count, grid_.state,
            grid_.initial, grid_.flux, nullptr, nullptr, gas_current_};
}
// Обновляет параметр ограничителя MP.
void PartitionGpu::set_alpha(double alpha) {
    auto& mp = grid_.geometry.stencil.mp5;
    if ((!mp.enabled && !mp.weno) || mp.alpha == alpha) return;
    mp.alpha = alpha;
}
// Обновляет коэффициенты диссипации и гибридной поправки потоков.
void PartitionGpu::set_flux_options(const ResidualOptions& options) {
    grid_.geometry.options.upw_coeff = options.upw_coeff;
    grid_.geometry.options.mp6_hybrid = options.mp6_hybrid;
}
// Вычисляет потоки площадок с текущими параметрами стадии.
void PartitionGpu::fluxes(const residual_detail::FaceBatch& batch) {
    residual_detail::gpu_face_fluxes(batch, grid_.bad, nullptr);
}
// Вычисляет вязкую часть потоков выбранной стадии и при необходимости собирает ограничение CFL.
void PartitionGpu::viscous_fluxes(viscosity::Evaluation phase,bool collect_cfl) {
    if (phase == viscosity::Evaluation::Full && stage_material_current())
        phase = viscosity::Evaluation::CurrentMaterial;
    auto stage=viscous_grid_;
    stage.collect_cfl=collect_cfl;
    device_work::check(device_work::aero_device_viscosity(stage,grid_.state,grid_.geometry.packed.gas,phase));
}
// Выполняет явную стадию собственных узлов и проверяет допустимость результата.
void PartitionGpu::update(explicit_detail::Stage stage, double dt, bool save_original, bool backup_ready, bool last) {
    if (grid_.failed_count) reset_failed_count();
    const auto save = partition_detail::stage_save(save_original, grid_.original, backup_ready ? accepted_state_ : nullptr);
    partition_detail::update(grid_, stage, dt, save);
    gas_current_ = !grid_.owned;
#ifdef AERO_HAS_ROTATION
    // К моменту чтения итогового статуса стандартная очередь уже выполнила
    // все пять ядер (три обновления и два пакета потоков). На MPI-разделе
    // статус нужен до halo, при стабилизации — до решения об откате.
    if (!last && grid_.spin.omega!=0. && !grid_.owned && !grid_.failed_count) {
        grid_.stage_offset+=grid_.owned_count+grid_.geometry.faces;
        return;
    }
#else
    (void)last;
#endif
    check_kernel("invalid stage state");
}
// Сохраняет поле перед попыткой шага или восстанавливает его после отказа.
void PartitionGpu::copy_backup(std::size_t count, bool restore) {
    // Индексы соседей входят в снимок: после отката можно сразу пересчитать потоки.
    if (count) check(gpu::copy_async(restore ? grid_.state : accepted_state_,
        restore ? accepted_state_ : grid_.state, count*sizeof(double), gpu::Copy::OnDevice, nullptr));
    if (restore) gas_current_ = false;
}
// Обнуляет счётчик отказавших узлов перед проверкой состояния.
void PartitionGpu::reset_failed_count() {
    if (error_index_.device()) error_index_.host()[1] = 0;
    else check(gpu::fill_async(grid_.failed_count, 0, sizeof(*grid_.failed_count), nullptr));
}
// Собирает номера узлов с недопустимым газодинамическим состоянием.
void PartitionGpu::failed_nodes(std::vector<MeshIndex>& failed, bool implicit) {
    if (implicit) {
        reset_failed_count();
        partition_detail::check_newton_nodes(grid_);
        if (error_index_.device()) synchronize();
    }
    partition_detail::Index count;
    if (error_index_.device()) count = error_index_.host()[1];
    else check(gpu::copy(&count, grid_.failed_count, sizeof(count), gpu::Copy::ToHost));
    failed.resize(count);
    if (count) check(gpu::copy(failed.data(), grid_.failed_nodes, count*sizeof(failed[0]), gpu::Copy::ToHost));
}

// Собирает только собственные узлы раздела для отчёта или многостадийного шага.
void PartitionGpu::download_owned(std::vector<double>& compact) const {
    if (compact.empty())
        return;
    // На одной карте собственные узлы уже записаны подряд. Перестановка требуется
    // только при MPI-разбиении, когда внутри поля встречаются копии соседних узлов.
    const double* source = grid_.state;
    if (grid_.owned) {
        partition_detail::transfer({grid_.geometry.components(), grid_.state, nullptr}, grid_.owned,
                               grid_.owned_count, nullptr, grid_.original);
        source = grid_.original;
    }
    check(gpu::copy(compact.data(), source, compact.size()*sizeof(double), gpu::Copy::ToHost));
}
// Копирует текущее поле с GPU в CPU-вектор.
void PartitionGpu::download(std::vector<double>& state) const {
    if (!state.empty())
        check(aero::gpu::copy(state.data(), grid_.state, state.size() * sizeof(double), aero::gpu::Copy::ToHost));
}
// Не пишем в stderr в момент первой выборки датчиков. При перенаправлении потока
// приёмник может задержать следующий шаг. За весь срок жизни раздела нужен один итог.
PartitionGpu::~PartitionGpu() {
    if (late_bytes_ && std::getenv("AERO_GPU_MEMORY_TRACE"))
        std::fprintf(stderr, "GPU partition extra: %zu bytes\n", late_bytes_);
}

// Добавляет историю невязки при включении адаптации через control.txt.
double* PartitionGpu::allocate_rate_history(MeshIndex count) {
    gpu::checked(gpu::current(&late_arrays_.device));
    auto* history = late_arrays_.allocate<double>(count);
    record_late_allocation(count * sizeof(double));
    return history;
}

// Размещает индексы и один буфер, общий для всех расписаний.
void PartitionGpu::prepare_surface_readback(std::vector<MeshIndex> slots) {
    if (slots.empty()) return;
    check(gpu::current(&late_arrays_.device));
    surface_slots_=std::move(slots);
    const size_t count=surface_slots_.size(), width=grid_.geometry.components();
    const size_t record=sizeof(MeshIndex)+width*sizeof(double);
    if (count>std::numeric_limits<size_t>::max()/record) throw std::length_error("Surface gather too large");
    late_arrays_.allocations.push_back(nullptr);
    auto& storage=late_arrays_.allocations.back();
    const auto status=gpu::allocate(&storage,count*record);
    if (status==gpu::Status::OutOfMemory) {
        late_arrays_.allocations.pop_back();
        return; // Рабочее поле решателя уже размещено. Для вывода используем штатную выгрузку.
    }
    check(status);
    record_late_allocation(count*record);
    auto* indices=static_cast<MeshIndex*>(storage);
    check(gpu::copy(indices,surface_slots_.data(),count*sizeof(*indices),gpu::Copy::ToDevice));
    surface_indices_=indices;
    surface_buffer_=reinterpret_cast<double*>(indices+count);
    surface_host_.resize(width*count);
}
// Для шага с одними датчиками достаточно короткого префикса списка.
void PartitionGpu::download_surface(std::vector<double>& state, std::size_t limit) {
    const auto count=std::min(limit,surface_slots_.size());
    if (!count) return;
    if (!surface_indices_) { download(state); return; }
    const unsigned width=grid_.geometry.components();
    partition_detail::transfer({width,grid_.state,nullptr},surface_indices_,count,nullptr,surface_buffer_);
    check(gpu::copy(surface_host_.data(),surface_buffer_,count*width*sizeof(double),gpu::Copy::ToHost));
    for (size_t i=0;i<count;++i)
        std::copy_n(surface_host_.data()+i*width,width,state.data()+surface_slots_[i]*width);
}
}
