#include "step_execution.h"
#include "evolution.h"
#include "scalar_solver.h"
#include <cstdio>
#include <cstdlib>
#include "../aero/partition_operator.h"
#include "../parallel/parallel_for.h"
#include "convection.h"
#include "../timestep/bdf_weights.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../parallel/device_work.h"
#include "../parallel/device_check.h"
#endif

namespace aero {
using turbulence::Norm;
using turbulence::Operation;
// Готовит поле SA, расстояния до стенок, границы и рабочую память.
void PartitionOperator::prepare_sa(const MeshPartition &part, const PeriodicPartition *periodic,
                                   const BoundaryPatches &patches, const std::vector<PeriodicPair> &pairs,
                                   const turbulence::Settings &settings, bool gpu, bool implicit, bool has_stencil) {
    sa_implicit_time_ = implicit;
    sa_high_order_ = settings.high_order && has_stencil;
    aes_->turbulence_field.distance =
        turbulence::wall_distances(part, periodic, patches, pairs, world_, state_nodes());
    world_.local([&] {
        if (sa_high_order_ && !gpu) {
            host_sa_correction_.resize(grid_.edges);
            sa_correction_ = host_sa_correction_.data();
        }
        aes_->prepare_sa_faces(grid_, !gpu);
        aes_->prepare_turbulence(settings, !gpu, implicit, nullptr);
    });
}
// Собирает представление текущей стадии переноса SA.
turbulence::Step PartitionOperator::sa_step() const {
    turbulence::Step s{};
    auto &t = s.transport;
    auto aes = aes_->view();
    t.flux = flux_.data();
    t.gas_faces={grid_.surfaces,grid_.incidence,grid_.offsets};
    if (sector_) {
        t.seam=sector_->rows.data();
        t.seam_count=sector_->rows.size();
        t.copies=sector_->copies;
        t.rotation=sector_->turn;
        t.moments=sector_->sums.data();
    }
    t.convection_correction = first_order_start ? nullptr : sa_correction_;
    t.profiles = grid_.patches.profiles;
    t.volume = volumes_;
    t.owned = world_.size == 1 ? nullptr : owned.data();
    t.count = owned.size();
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        const auto &g = gpu_->active_grid();
        aes = gpu_->viscosity_view();
        t.gas_faces={g.geometry.surfaces,g.geometry.incidence,g.geometry.offsets};
        if (sector_) {
            t.seam=sector_->device_rows;
            t.moments=sector_->device_sums;
        }
        t.flux = g.flux;
        t.profiles = g.geometry.patches.profiles;
        t.volume = g.volumes;
        t.owned = g.owned;
    }
#endif
    turbulence::bind_step(s,aes,sa_implicit_time_,sa_bdf2_,sa_dt_,sa_previous_dt_);
    t.edges=grid_.edges;
    s.local_steps=SteadyNodeSteps::active(steady_steps_.get());
    return s;
}

// Настраивает поля, общие для стационарной, подвижной и составной сетки.
void turbulence::bind_step(Step& s,const viscosity::Operator& aes,bool implicit,bool second,double dt,double previous) {
    auto& t=s.transport;
    t.sa = aes.sa;
    t.node_frequency = aes.explicit_ddes_frequency();
    // На каждой явной стадии, включая повтор после отката, сборка AES
    // предшествует переносу SA и заполняет обе частичные суммы заново.
    t.tiled_diffusion = aes.stages_sa_diffusion();
    t.filter = aes.nodal_filter();
    t.gas_nodes = aes.gas;
    t.cells = aes.cells;
    t.shared_geometry = aes.stencil;
    t.heat_to_diffusion = turbulence::diffusion_scale(aes.law.gamma,aes.law.prandtl);
    t.cell_count = aes.cell_count;
    t.dim = aes.dim;
    const auto weights = BdfWeights::for_step(second, dt, previous);
    s.keep_gas = implicit;
    s.dt = dt;
    s.leading = weights.leading;
    s.history = weights.history;
}

// Выполняет выбранную операцию SA на CPU или GPU.
void turbulence::apply(const Step &s,Operation op,bool gpu) {
    (void)gpu;
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu) {
        device_work::check(device_work::aero_device_sa_step(s, op));
        return;
    }
#endif
    host_parallel::ensure_runtime();
    turbulence::execution::apply_step(host_parallel::Execution(),s,op);
}
// Вычисляет глобальную норму SA с редукцией между процессами.
double turbulence::maximum(const Processes& world,const Step &s,Norm which,bool refresh,bool gpu) {
    (void)gpu;
    double value = 0.;
    world.local([&] {
#ifdef AERO_WITH_KOKKOS_GPU
        if (gpu) {
            device_work::check(device_work::aero_device_sa_norm(s, which, refresh, &value));
            return;
        }
#endif
        host_parallel::ensure_runtime();
        value=turbulence::execution::measure_norm(host_parallel::Execution(),s,which,refresh);
    });
    return world.reduce_double(value, true);
}

// Для всех сеток и исполнителей используется один ограничитель потока SA.
void turbulence::reconstruct(const SaEdgeConvection& edge,MeshIndex count,bool gpu) {
    (void)gpu;
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu) {
        device_work::check(device_work::aero_device_sa_convection(edge,count));
        return;
    }
#endif
    host_parallel::ensure_runtime();
    turbulence::execution::convection(host_parallel::Execution(),edge,count);
}

// Начальная норма вычисляется до первых поправок, как и для газа.
double turbulence::begin_layer(const Processes& world,const Step& s,double relative,bool gpu) {
    const auto initial=maximum(world,s,Norm::SaveStartBdf,false,gpu);
    if (!std::isfinite(initial)) throw std::domain_error("SA: nonfinite initial residual");
    return std::max(relative*initial,32.*std::numeric_limits<double>::epsilon()*s.transport.sa.ambient);
}

// Нормирует результат внутренней итерации для совместной проверки с газом.
implicit::TransportResult turbulence::scaled(implicit::TransportResult result,double target,double relative) {
    if (result.residual!=0.) result.residual=target>0. ? (result.residual/target)*relative : HUGE_VAL;
    return result;
}

// Согласует предиктор, BiCGSTAB, фильтр и число поправок для одного замороженного поля газа.
implicit::TransportResult turbulence::solve(const Processes& world,const Step& s,GasFaces faces,
    const implicit::NewtonSettings& settings,double target,bool steady,bool local,bool history,
    std::shared_ptr<ScalarSolver>& linear,const std::function<void()>& allocate,
    const std::function<double()>& refresh,bool gpu) {
    double norm = maximum(world,s,Norm::Bdf,false,gpu);
    const double initial_norm = norm;
    if (!std::isfinite(norm)) throw std::domain_error("SA: nonfinite transport residual");
    if (norm <= target) return {norm, 0};
    if (!linear) allocate();
    const bool spatial=steady && !s.transport.sa.ddes && settings.simplified_newton();
    linear->prepare_stage(s,faces,settings);
    const double reference=target/settings.newton_relative;
    norm=linear->initial_guess(norm,reference,settings,spatial,local,history,refresh);
    bool filtered=false, shifted=false;
    // Газ фиксирован на весь вызов. В BDF следующая внешняя итерация получит
    // свой лимит поправок SA; в steady этот цикл вызывается один раз за псевдошаг.
    unsigned corrections = 0;
    for (; corrections < settings.sa_max_corrections && norm > target; ++corrections) {
        if (!settings.simplified_newton()) linear->prepare(s,faces,settings,true);
        const auto solved=linear->correct(settings,norm,filtered,shifted);
        if (solved.status!=implicit::LinearStatus::Converged)
            throw implicit::LinearSolveFailure("SA BiCGSTAB failed above linear tolerance");
        shifted=filtered;
        const double before=norm;
        norm=refresh();
        // При профилировании сохраняем полную нелинейную невязку отдельно от линейной.
        if (world.rank == 0 && std::getenv("AERO_PROFILE_BDF"))
            std::printf("SA Newton %u: initial=%.12e before=%.12e after=%.12e target=%.12e BiCGSTAB=%u linear_residual=%.12e\n",
                        corrections+1,initial_norm,before,norm,target,solved.iterations,solved.residual_norm);
        if (!std::isfinite(norm)) throw std::domain_error("SA: nonfinite Newton residual");
        if (settings.damp_correction && CorrectionFilter::slow(norm,before)) filtered=true;
    }
    return {norm,corrections};
}
// Применяет операцию op на выбранном устройстве раздела.
void PartitionOperator::sa_apply(const turbulence::Step& s, Operation op) const {
    turbulence::apply(s,op,device()!=nullptr);
}
// Возвращает общую норму SA, по запросу обновляя невязку.
double PartitionOperator::sa_max(const turbulence::Step& s,Norm which,bool refresh) const {
    return turbulence::maximum(world_,s,which,refresh,device()!=nullptr);
}
// Замыкание пересчитываем из текущего поля на каждой стадии и итерации Ньютона.
void PartitionOperator::update_les(const std::vector<double>& state, SolverTimings& timing,
                                   viscosity::Evaluation phase) {
    auto* seconds=timing.counter(SolverTimings::LesClosure);
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_ && seconds) PartitionGpu::synchronize();
#endif
    WallTimer timer(seconds);
    double* nu=nullptr;
    double* tilt=nullptr;
    world_.local([&] {
#ifdef AERO_WITH_KOKKOS_GPU
        if (gpu_) {
            const auto op=gpu_->viscosity_view();
            device_work::check(device_work::aero_device_viscosity(op,gpu_->active_grid().state,
                gpu_->current_gas(),gpu_->stage_material_current() && phase==viscosity::Evaluation::LesClosure
                                     ? viscosity::Evaluation::FilterOnly : phase));
            nu=op.eddy_nu;
            tilt=op.node_scale.tilt;
            return;
        }
#endif
        aes_->evaluate(state.data(),nullptr,gas_current_ && grid_.packed.gas,phase);
        nu=aes_->view().eddy_nu;
        tilt=aes_->view().node_scale.tilt;
    });
    // Направление и VTM принадлежат узлу. На разделе MPI в среднем по
    // рёбрам должны участвовать значения, рассчитанные владельцами соседей.
    if (world_.size>1 && tilt && phase!=viscosity::Evaluation::DdesGasOnly) {
        turbulence_exchange_->transfer(world_,{1,tilt,nullptr},device());
        world_.local([&]{
            const auto finish=viscosity::Evaluation::FinishNodeFilter;
#ifdef AERO_WITH_KOKKOS_GPU
            if (gpu_) {
                device_work::check(device_work::aero_device_viscosity(gpu_->viscosity_view(),
                    gpu_->active_grid().state,gpu_->current_gas(),finish));
                return;
            }
#endif
            aes_->evaluate(state.data(),nullptr,true,finish);
        });
    }
    if (sector_ && !aes_->view().c_des && nu) complete_sector({SectorField::Scalar,nu,1,false});
    if (world_.size>1 && !aes_->view().c_des) turbulence_exchange_->transfer(world_,{1,nu,nullptr},device());
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_ && seconds) PartitionGpu::synchronize();
#endif
}
// Неявный шаг фиксирует длину DDES внутри Ньютона. Перед первым использованием
// принятого поля пересчитываем фильтр по готовому газу. Меняется источник SA,
// поэтому обновляем rate и diagonal; межузловые потоки и конвекция SA уже готовы.
void PartitionOperator::refresh_accepted_ddes(const std::vector<double>& state, SolverTimings& timing) {
    if (!ddes_filter_pending_) return;
    update_les(state,timing,viscosity::Evaluation::FilterOnly);
    world_.local([&] {
        // На подобласти с постоянной длиной без экранирования фильтр не участвует в источнике.
        if (aes_->view().skip_ddes_filter) return;
        sa_apply(sa_step(),Operation::Residual);
    });
    if (sector_) complete_sector_sa(sa_step(),false);
    ddes_filter_pending_ = false;
}
// Все владельцы, включая ранги без среза, участвуют в проверке обмена.
// Данные занимают тот же буфер, что проекция газа и поправок решателя.
void PartitionOperator::complete_sector_sa(const turbulence::Step& step,bool frozen) {
    auto& t=step.transport;
    if (world_.size>1)
        sector_->exchange.transfer(world_,{SectorNode::moments(t.dim),t.moments,nullptr},device());
    world_.local([&] {sa_apply(step,frozen?Operation::JoinFrozenSector:Operation::JoinSector);});
}
// Обновляет значения рабочей вязкости в halo-узлах.
void PartitionOperator::sa_exchange() {
    if (sector_) complete_sector({SectorField::Scalar,sa_step().transport.sa.w,1,false});
    if (turbulence_exchange_)
        turbulence_exchange_->transfer(world_, {1, sa_step().transport.sa.w, nullptr}, device());
}

// Готовит геометрию и веса конвективных потоков SA.
void PartitionOperator::prepare_sa_convection(const turbulence::Step& step) const {
    if (!sa_high_order_ || first_order_start) return;
    // Список начинается со своих внутренних рёбер. Физические границы в конце
    // списка сохраняют заданный входной профиль и узловое значение на выходе.
    const auto count = computed_edges();
    world_.local([&] {
        if (!stencil_.images.empty()) update_sector_images(step.transport.sa.w,nullptr,true);
        const auto* geometry = &grid_;
        const auto* computed = world_.size == 1 ? nullptr : compute_.data();
#ifdef AERO_WITH_KOKKOS_GPU
        if (gpu_) {
            geometry = &gpu_->active_grid().geometry;
            computed = gpu_->active_grid().computed;
        }
#endif
        const turbulence::SaEdgeConvection edge{geometry->stencil,geometry->surfaces,computed,
            step.transport.flux,step.transport.sa.w,sa_correction_,geometry->options.upw_coeff,geometry->options.mp6_hybrid,nullptr};
        turbulence::reconstruct(edge,count,device()!=nullptr);
    });
    // Все ранги участвуют, в том числе ранг без собственных рёбер.
    if (sa_edge_exchange_) sa_edge_exchange_->transfer(world_,{1,sa_correction_,nullptr},device());
}
// При включённых замерах отделяем ядра SA от асинхронной сборки газового потока.
implicit::TransportResult PartitionOperator::evaluate_sa(const std::vector<double> &state, SolverTimings &timing, bool rates_ready, bool rows_ready,
                                    bool reference_only,bool intermediate_explicit) {
    auto *seconds = timing.counter(SolverTimings::SaTransport);
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_ && seconds)
        PartitionGpu::synchronize();
#endif
    WallTimer timer(seconds);
    const auto result = solve_sa_stage(state,rates_ready,rows_ready,reference_only,intermediate_explicit);
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_ && seconds)
        PartitionGpu::synchronize();
#endif
    return result;
}
// Настройки берутся из общего неявного интегратора ровно один раз на слой.
void PartitionOperator::begin_sa_linear_step(bool history_allowed) {
    sa_history_allowed_=history_allowed && !(steady_steps_ && steady_steps_->local) &&
        !sa_settings_.without_predictor && sa_settings_.prediction_order;
    if (sa_linear_) sa_linear_->begin_step(sa_settings_.jacobian_update_every);
}
// Полином экстраполяции использует только принятые слои.
void PartitionOperator::commit_sa_linear_step(double dt) {
    if (sa_linear_) sa_linear_->commit(dt,sa_history_allowed_);
}
// Решает текущую стадию SA с согласованием потоков и диффузии.
implicit::TransportResult PartitionOperator::solve_sa_stage(const std::vector<double> &state, bool rates_ready, bool rows_ready,
                                         bool reference_only,bool intermediate_explicit) {
    // Для явной стадии достаточно пространственной невязки. В BDF уточняем рабочую
    // вязкость при фиксированном газе до проверки полной невязки нового слоя.
    auto s = sa_step();
    s.transport.collect_cfl=!intermediate_explicit;
    if (!rates_ready) {
        prepare_sa_convection(s);
        world_.local([&] { sa_apply(s, Operation::Residual); });
        if (sector_) complete_sector_sa(s,false);
    }
    if (!sa_dt_) return {0., 0};
    (void)reference_only;
    // Для переноса используется тот же выбор графа, предобусловливателя и линейного допуска.
    auto faces=turbulence::GasFaces{grid_.surfaces,grid_.incidence,grid_.offsets};
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) faces=s.transport.gas_faces;
#endif
    const auto allocate=[&] {
        const auto linear=linear_grid();
        const auto exchange=[this](double* field) {
            turbulence_exchange_->transfer(world_,{1,field,nullptr},device());
        };
        world_.local([&] {
            sa_linear_=std::make_shared<turbulence::ScalarSolver>(*bdf_,linear.partition,linear.device,
                s.transport.count,state_nodes(),width_,sa_settings_.jacobian_update_every>1,exchange);
        });
    };
    bool updated=false;
    const auto refresh=[&] {
        updated=true;
        sa_exchange();
        prepare_sa_convection(s);
        if (!sector_) return sa_max(s,Norm::Bdf,true);
        world_.local([&]{sa_apply(s,Operation::FrozenRows);});
        complete_sector_sa(s,true);
        return sa_max(s,Norm::Bdf);
    };
    const auto result=turbulence::solve(world_,s,faces,sa_settings_,sa_target_,bool(steady_steps_),
        steady_steps_ && steady_steps_->local,sa_history_allowed_,sa_linear_,allocate,refresh,device()!=nullptr);
    if (!updated) return result;
    const bool same_gas=rows_ready || rates_ready;
    const auto phase = same_gas ? viscosity::Evaluation::AfterSaFixedGas : viscosity::Evaluation::AfterSaUpdate;
    world_.local([&] {
#ifdef AERO_WITH_KOKKOS_GPU
        if (gpu_) {
            const auto &g = gpu_->active_grid();
            device_work::check(device_work::aero_device_viscosity(gpu_->viscosity_view(), g.state,
                                                                       g.geometry.packed.gas, phase));
            return;
        }
#endif
        aes_->evaluate(state.data(), grid_.packed.gas, true, phase);
    });
    if (sector_) complete_sector_diffusion();
    return result;
}
// Копирует ровно n компонент скаляра. Расширенный вектор обмена может быть длиннее поля.
void turbulence::transfer(double* host,double* field,size_t n,bool restore,bool device) {
    if (!n || host==field) return;
#ifdef AERO_WITH_KOKKOS_GPU
    if (device) {
        gpu::checked(restore ? gpu::copy(field,host,n*sizeof(double),gpu::Copy::ToDevice)
                             : gpu::copy(host,field,n*sizeof(double),gpu::Copy::ToHost));
        return;
    }
#else
    (void)device;
#endif
    if (restore) std::copy_n(host,n,field);
    else std::copy_n(field,n,host);
}

// Переносит поле SA между расчётом и обычной контрольной точкой газа, включая историю BDF2.
void turbulence::checkpoint(const View& sa,size_t n,std::vector<double>& current,std::vector<double>& previous,
                            bool restore,double dt,bool device) {
    current.resize(n);
    transfer(current.data(),sa.w,n,restore,device);
    previous.resize(dt>0.?n:0);
    if (dt>0.) transfer(previous.data(),sa.previous,n,restore,device);
}

// Формирует пары рабочей и физической кинематической вязкости в локальной нумерации снимка.
// state уже сдвинут к началу блока, first относится только к объединённому полю AES.
std::vector<double> turbulence::output(const viscosity::Operator& aes,const double* state,unsigned dim,
                                      size_t first,size_t n,bool device) {
    std::vector<double> columns(2*n,0.);
    if (!n || (!aes.sa.active && !aes.computes_les())) return columns;
    std::vector<double> values(n);
    transfer(values.data(),(aes.sa.active?aes.sa.w:aes.eddy_nu)+first,n,false,device);
    if (!aes.sa.active) {
        for (size_t i=0;i<n;++i) columns[2*i+1]=values[i];
        return columns;
    }
    parallel_for(n,[&](MeshIndex i) {
        EulerState gas;
        if (euler_state(dim,state+i*(dim+2),aes.law.gamma,&gas)!=EulerStatus::Success)
            throw std::runtime_error("SA: invalid state in field output");
        const double nu=aes.law.dynamic_viscosity(gas.pressure/gas.density)/gas.density;
        columns[2*i]=values[i];
        columns[2*i+1]=values[i]*fv1(values[i]/nu);
    });
    return columns;
}

// Возвращает столбцы турбулентности в порядке локальных узлов принятого слоя.
std::vector<double> PartitionOperator::sa_output(const std::vector<double>& state) {
    return turbulence::output(
#ifdef AERO_WITH_KOKKOS_GPU
        gpu_?gpu_->viscosity_view():
#endif
        aes_->view(),state.data(),grid_.dim,0,state_nodes(),device()!=nullptr);
}

// Передаёт слои в контрольную точку или восстанавливает их вместе с шагом BDF2.
void PartitionOperator::sa_checkpoint(std::vector<double>& current,std::vector<double>& previous,bool restore,
                                      double previous_dt) {
    turbulence::checkpoint(sa_step().transport.sa,state_nodes(),current,previous,restore,previous_dt,device()!=nullptr);
    if (restore) sa_previous_dt_=previous_dt;
}
}
