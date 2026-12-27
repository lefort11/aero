#include "../parallel/backend.h"
#include "solver.h"
#include "stabilized_stepper.h"
#include "exact_error.h"
#include "case_geometry.h"
#ifdef AERO_HAS_PETROVGALERKIN
#include "../petrovgalerkin/driver.h"
#endif
#include "partition_state.h"
#include "mpi_balance.h"
#include "partition_operator.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "partition_gpu.h"
#include "gpu_memory_report.h"
#include "../io/steady_report.h"
#include "../parallel/device_check.h"
#endif
#include "time_loop.h"
#include "partition_output.h"
#include "recovery.h"
#include "mpi_periodic.h"
#include "mpi_stencil.h"
#include "partition_report.h"
#include "startup.h"
#include "../explicit/stage_sequence.h"
#include "../io/report.h"
#include <iomanip>
#include <chrono>
#include <cctype>
#include <iostream>
#include <limits>
#include <locale>
#include <memory>
#include <sstream>

namespace aero {
// Диагностика относится ко всей постановке. На MPI каждое сообщение печатает только ведущий процесс.
void print_input_warnings(const RunSettings& run, const Processes& world, std::ostream& out) {
    if (world.rank) return;
    for (const auto& warning : run.input_warnings) out << "WARNING: " << warning << '\n';
}

// Общие параметры диалога решателя с консолью. Источник полей может быть
// узловым или модальным, смысл норм Ньютона и критерия установления одинаков.
ReportDetails step_report_details(const RunSettings& run, const implicit::NewtonResult& newton,
                                  double steady_residual, double relative_residual) {
    ReportDetails details;
    details.scheme = run.time_scheme;
    for (char& c : details.scheme) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    details.linear = run.background.active();
    if (!details.linear) details.stabilization = run.stabilization.mode;
    if (run.uses_implicit_time()) {
        details.correction_iterations = newton.correction_iterations;
        details.solver_max_iter = run.implicit_settings.linear_max_iterations;
        details.iterations = newton.iterations;
        details.max_iterations = run.implicit_settings.max_iterations;
        details.newton_residual = newton.relative_residual;
        details.newton_tol = run.implicit_settings.newton_relative;
    }
    if (run.steady()) {
        details.steady_criterion = run.steady_absolute ? "absolute" : "relative";
        details.steady_residual = steady_residual;
        details.relative_steady_residual = relative_residual;
        details.steady_tol = run.steady_tol;
    }
    return details;
}

// Собирает локальные измерения и печатает один отчёт за шаг на процессе 0.
void report_step(const Processes& world, const FlowSummary& local, unsigned dimension, std::uint64_t step,
                 double time, double cfl, double dt, const ReportDetails& details) {
    std::string message;
    if (world.size == 1) {
        write_flow_summary(local, step, time, cfl, dt, dimension, std::cout, details);
        return;
    }
    world.local([&] {
        if (!local.volume) {
            return;
        }
        // Представление long double в библиотеке MPI может отличаться от принятого компилятором.
        std::ostringstream s;
        s.imbue(std::locale::classic());
        s << std::setprecision(std::numeric_limits<long double>::max_digits10);
        s << local.volume << ' ' << local.rate_scale << ' ' << local.scaled_squares;
        for (unsigned k = 0; k < dimension + 3; ++k) {
            s << ' ' << local.field[k].low << ' ' << local.field[k].high << ' ' << local.field[k].integral;
        }
        message = s.str();
    });
    const auto incoming = world.gather_text(std::move(message));
    world.local([&] {
        if (world.rank) {
            return;
        }
        FlowSummary total;
        for (const auto& record : incoming) {
            if (record.empty()) {
                continue;
            }
            std::istringstream s(record);
            s.imbue(std::locale::classic());
            FlowSummary part;
            s >> part.volume >> part.rate_scale >> part.scaled_squares;
            for (unsigned k = 0; k < dimension + 3; ++k) {
                s >> part.field[k].low >> part.field[k].high >> part.field[k].integral;
            }
            if (!s) {
                throw std::runtime_error("Invalid MPI report");
            }
            total.merge(part, dimension + 3);
        }
        write_flow_summary(total, step, time, cfl, dt, dimension, std::cout, details);
    });
}

namespace {
using Id = MeshIndex;

// Выполняет шаг на своей подобласти. Буфер начальных значений стадий живёт весь расчёт.
class PartitionStepper : public StabilizedStepper<PartitionOperator> {
public:
    // Оператор и поля принадлежат расчёту и используются всеми стадиями.
    PartitionStepper(PartitionOperator& op, PartitionState& fields, const Processes& world,
                     RunSettings& run)
        : StabilizedStepper(op,world,run), fields_(fields),
          stages_(run.uses_implicit_time() ? explicit_detail::Stages{} :
                  explicit_detail::stages_for(explicit_detail::scheme_from_name(run.time_scheme))) {
    }

    // Общая логика попытки управляет сохранением и возвратом штатных буферов газа и SA.
    bool attempt(const TimeStep& step, SolverTimings& timing) {
        return StabilizedStepper::attempt(step, [&] { advance(step,timing); },
            [&](bool restore) {
                world_.local([&] { op_.copy_backup(fields_.current,backup_,restore); });
            });
    }

    // Определяет необходимость буфера начала шага для SSPRK или отчёта MPI.
    bool needs_compact_buffer() const {
        // SSPRK хранит начало шага; при MPI этот же буфер собирает узлы для отчёта.
        return stages_.count > 1 || (world_.size > 1 && run_.report_every);
    }

    // Для отчёта каждый процесс учитывает только объёмы узлов, которыми владеет.
    void prepare_report(const RunSettings& run, unsigned dimension, const double* volumes) {
        if (!run.report_every || op_.owned.empty()) {
            return;
        }
        // На одном процессе все узлы свои и уже упорядочены. Report сохранит
        // объёмы у себя, поэтому промежуточная копия полного поля не требуется.
        if (world_.size == 1) {
            report_.reset(new Report(run.report_every, run.gamma, dimension, op_.owned.size(), volumes, run.background));
            return;
        }
        std::vector<double> owned_volumes;
        owned_volumes.reserve(op_.owned.size());
        for (Id node : op_.owned) {
            owned_volumes.push_back(volumes[node]);
        }
        report_.reset(new Report(run.report_every, run.gamma, dimension, owned_volumes.size(),
                                     owned_volumes.data(), run.background));
    }

    // В прямой нумерации собственная строка k совпадает со строкой k полного
    // снимка. На разделённой сетке полный снимок включает ещё и соседние узлы.
    bool host_stages_use_backup() const {
        return run_.stabilization.active() && world_.size == 1 && op_.owned.size() == op_.state_nodes();
    }

    // Выделяет компактный буфер отчёта или стадий, которым нужен отдельный U_n.
    void prepare_storage(bool use_cuda, unsigned width) {
        if ((!use_cuda && stages_.count > 1 && !host_stages_use_backup()) || report_) {
            auto values=op_.owned.size()*width;
#ifdef AERO_WITH_KOKKOS_GPU
            if (device_steady_report()) values=SteadyReport::partial_size(values);
#endif
            owned_state_.resize(values);
        }
    }

    // Общий буфер потоков используют CFL, первая стадия интегратора и вывод dp/dt.
    // Проверяем также порядок реконструкции: на границе t_fo он меняется при том же поле.
    // Параметр use определяет, будет ли шаг вычислен сразу по тому же полю.
    void prepare_state_fluxes(bool first_order_start, SolverTimings& timing,
                              PartitionOperator::FluxUse use=PartitionOperator::FluxUse::Immediate) {
        if (op_.first_order_start != first_order_start) {
            op_.first_order_start = first_order_start;
            op_.reset_rate_history();
            // У BDF потоки прошлого шага могли сохраниться для следующего CFL.
            // После смены порядка их надо вычислить заново на том же поле.
            accepted_fluxes_ = false;
            if (!first_order_start && !world_.rank)
                std::cout << "Reconstruction = " << run_.reconstruction.name() << " (first-order startup complete)" << '\n';
        }
        if (!accepted_fluxes_) {
            op_.assemble_fluxes(fields_.current,fields_.initial,timing,use);
            accepted_fluxes_ = true;
        }
        else op_.refresh_accepted_ddes(fields_.current,timing);
    }

    // Готовит первые потоки шага и исходную стационарную невязку.
    double prepare_first_stage(bool first_order_start, SolverTimings& timing) {
        prepare_state_fluxes(first_order_start, timing, PartitionOperator::FluxUse::BeforeCfl);
        // После перехода с первого порядка оцениваем тем же полем начальную
        // невязку новой схемы. Подготовка этого поля не считается принятым шагом.
        auto* spread = op_.step_spread();
        if (spread && spread->last() < 0.)
            spread->start(op_.steady_residual(fields_.current, fields_.initial));
        WallTimer timer(timing.counter(SolverTimings::Cfl));
        return op_.cfl_step(courant());
    }

    // Норму уже собрали по всем процессам. Стоимость шага берём из того же решения
    // СЛАУ, которое попадает в отчёт. Повтор после отказа не входит в статистику.
    double steady_residual(bool accepted) {
        auto* spread = op_.step_spread();
        // После recovery сохранённая статистика не заменяет проверку текущих потоков:
        // граничные условия могли измениться при той же реконструкции.
        const double norm = op_.steady_residual(fields_.current, fields_.initial, accepted, true);
        if (accepted && spread) spread->accepted(norm, newton_.linear_iterations);
        return norm;
    }

    // Выполняет выбранный явный или неявный шаг с учётом отчётности.
    void advance(const TimeStep& step, SolverTimings& timing) {
        if (!run_.uses_implicit_time()) {
            advance_explicit(step, timing);
            return;
        }
        if (step.reporting) world_.local([&] { capture_report(step); });
        try {
#ifdef AERO_HAS_ROTATION
            // CFL получен по принятому слою. Граничные данные всей нелинейной
            // системы относятся к конечному углу, у Frozen Rotor угол зафиксирован.
            if (!run_.steady() && !run_.rotation_blocks.empty() && run_.rotation_blocks.front().omega!=0.) {
                op_.set_boundary_time(step.end);
            }
#endif
            newton_ = op_.advance_bdf(fields_.current, fields_.initial, step.dt,
                                       run_.implicit_settings, timing, run_.stabilization.active() ?
                                       std::function<bool()>([&] { return validate_stage(fields_.current); }) : std::function<bool()>());
            // Можно повторно использовать потоки Ньютона, пока принятое поле не изменилось.
            accepted_fluxes_ = true;
        } catch (const implicit::LinearSolveFailure&) {
            throw; // Обработчик попытки решает, можно ли повторить шаг.
        } catch (const std::exception& e) {
            throw implicit_error(step,e);
        }
        if (needs_finish(step)) world_.local([&] { finish_step(step, timing); });
        // Последний обмен Ньютона предшествует релаксации. Обновить соседей
        // должны все ранги, даже если на данном процессе нет ни одного узла слоя.
        if (!accepted_fluxes_ && world_.size > 1)
            op_.halo(fields_.current, timing.counter(SolverTimings::Halo));
    }

    // Даже процесс без собственных узлов участвует в сборе общей сводки.
    void write_report(const TimeStep& step, unsigned dimension, double cfl, double steady_residual, double relative_residual) {
        print_input_warnings(run_, world_, std::cout);
        auto details = step_report_details(run_, newton_, steady_residual, relative_residual);
        if (run_.steady()) {
            details.max_local_step = op_.largest_step(step.dt);
            if (run_.local_time_step == LocalStepMode::Auto) {
                details.step_spread_limit = op_.applied_step_ratio();
                details.local_rate_control = op_.has_node_rate_control();
                if (details.local_rate_control) {
                    details.rate_limited = op_.limited_rate_nodes();
                    details.rate_capped = op_.capped_rate_nodes();
                }
                details.rate_probe = run_.local_time_step_probe_node;
                if (details.rate_probe != ~MeshIndex(0)) op_.read_rate_probe(step.dt, details.probe, details.growth_nodes);
            }
            if (run_.local_time_step != LocalStepMode::Off && run_.local_time_step_neighbor_ratio > 0.) {
                details.edge_ratio_limit = run_.local_time_step_neighbor_ratio;
                details.edge_ratio_before = op_.neighbour_ratio_before();
                details.edge_ratio_after = op_.neighbour_ratio_after();
            }
        }
        if (!details.linear) {
            // Ведущий процесс хранит уникальные номера отказавших узлов со всех разделов.
            details.failed = take_failures();
            details.first_order = first_order_cells();
        }
        report_step(world_, summary_, dimension, step.number, step.end, cfl, step.dt, details);
    }

private:
    // Сохраняем энергию перед первой стадией и измеряем её изменение после последней.
    // В MPI обе операции выполняются внутри уже существующей синхронизации стадии.
    void capture_report(const TimeStep& step) {
        if (!step.reporting || !report_) return;
#ifdef AERO_WITH_KOKKOS_GPU
        if (device_steady_report()) return; // BDF сохраняет U_n для полной невязки и отката.
#endif
        op_.copy_owned(fields_.current, owned_state_);
        report_->capture(step.number, owned_state_);
    }
    // Не вводим дополнительную синхронизацию MPI на шагах без отчёта и поглощения.
    bool needs_finish(const TimeStep& step) const {
        if (!run_.steady() && !run_.sponge.profiles.empty()) return true;
        return step.reporting;
    }

    // Отдельный проход нужен после Ньютона и проверки отката. На совмещённой
    // последней стадии поле уже готово для отчёта, диагностики и recovery.
    void finish_step(const TimeStep& step, SolverTimings& timing) {
        if (!run_.steady() && !run_.sponge.profiles.empty()) {
            if (op_.separate_sponge()) {
                WallTimer timer(timing.counter(SolverTimings::Update));
                op_.apply_sponge(fields_.current,step.dt,step.end);
#ifdef AERO_HAS_ROTATION
                // Нормаль движется вместе с блоком, а скорость эталона
                // задана в неподвижных осях. После смешивания возвращаем связь.
                if (!run_.rotation_blocks.empty()) op_.apply_symmetry(fields_.current,false);
#endif
            }
            // У BDF в памяти остались потоки последней итерации до релаксации.
            accepted_fluxes_ = false;
        }
        if (!step.reporting || !report_) return;
#ifdef AERO_WITH_KOKKOS_GPU
        if (device_steady_report()) {
            summary_=op_.steady_report(step.number,*report_,owned_state_);
            return;
        }
#endif
        op_.copy_owned(fields_.current, owned_state_);
        summary_ = report_->measure(step.number, owned_state_);
    }
#ifdef AERO_WITH_KOKKOS_GPU
    // U_n и правая часть доступны после однослойного BDF на целой сетке.
    // Грубосеточная коррекция имеет отдельный порядок владения этими буферами.
    bool device_steady_report() const {
        return run_.use_cuda && world_.size==1 && run_.steady() && !run_.background.active() &&
               !run_.implicit_settings.steady_multigrid && op_.owned.size()==op_.state_nodes() && op_.owned.size()>=1024;
    }
#endif

    // Выполняет явные стадии с обменами и проверкой состояния.
    void advance_explicit(const TimeStep& step, SolverTimings& timing) {
        // Пересчитывает пространственную невязку для текущей явной стадии.
        const auto assemble = [&](double stage_time) {
            op_.set_boundary_time(stage_time);
            // Первый остаток и CFL уже готовы на принятом слое. Внутри SSPRK3
            // та же невязка обновляет поле при ранее выбранном шаге по времени.
            op_.assemble_fluxes(fields_.current,fields_.initial,timing,PartitionOperator::FluxUse::Intermediate,
                                false,run_.stabilization.active());
        };
        // Применяет выбранное обновление рабочих полей текущего этапа решателя.
        const auto update = [&](explicit_detail::StepStage stage) {
            world_.local([&] {
                if (stage.first()) capture_report(step);
                update_stage(stage, step, timing);
                if (!run_.stabilization.active() && stage.last()) finish_step(step, timing);
            });
            if (run_.stabilization.active()) {
                validate_stage(fields_.current);
                if (stage.last() && needs_finish(step)) world_.local([&] { finish_step(step, timing); });
            }
        };
        // Обновляет halo-значения после изменения собственного поля.
        const auto exchange = [&] {
            if (world_.size > 1) {
                op_.halo(fields_.current, timing.counter(SolverTimings::Halo));
            }
        };
        explicit_detail::advance_stages(stages_, step.start, step.dt,
                                        explicit_detail::FirstResidual::Prepared, assemble, update, exchange);
    }

    // Для SSPRK3 сохраняем U_n в начале шага и используем его на следующих стадиях.
    void update_stage(explicit_detail::StepStage stage, const TimeStep& step, SolverTimings& timing) {
        // Стадия использует потоки входного поля, затем меняет само поле.
        // Для выходного состояния следующая сборка понадобится один раз.
        accepted_fluxes_ = false;
        WallTimer timer(timing.counter(SolverTimings::Update));
        // copy_backup завершён перед входом в интегратор. Полный снимок читается
        // все три стадии; отчёт по-прежнему использует только свой рабочий вектор.
        auto& start = host_stages_use_backup() ? backup_ : owned_state_;
        op_.update_owned(stage.formula, start, step.dt, fields_.current, stage.save_start_for_later(),
                         run_.stabilization.active() ? &backup_ : nullptr, stage.last());
    }

    PartitionState& fields_;             // Исходное и текущее состояния подобласти.
    std::vector<double> backup_; // Принятый слой газа и данные отката для явных стадий.
    implicit::NewtonResult newton_{};    // Итог последнего принятого неявного шага.
    explicit_detail::Stages stages_;     // Коэффициенты и число стадий схемы по времени.
    std::unique_ptr<Report> report_; // Измерения на узлах этого процесса.
    std::vector<double> owned_state_;    // Буфер для стадий и снимков собственных узлов.
    FlowSummary summary_;                // Локальное измерение последнего отчётного шага.
};

// Измеряет только подготовку оператора. В отчёт MPI попадает время самого медленного ранга.
template<class Prepare>
void timed_preparation(const RunSettings& run, const Processes& world, const char* name, const Prepare& prepare) {
    double seconds = 0.;
    {
        WallTimer preparation(run.mpi_timing ? &seconds : nullptr);
        prepare();
    }
    if (world.size == 1) done();
    if (run.mpi_timing) {
        const double slowest = world.reduce_double(seconds, true);
        if (!world.rank) std::cout << name << " preparation (s) = " << slowest << '\n';
    }
}

// Строит поверхности и шаблоны реконструкции. Временные данные архива освобождаются при выходе.
std::unique_ptr<PartitionOperator>
prepare_partition_operator(const RunSettings& run, const Processes& world,
                           const MeshPartition& part, CaseGeometry& geometry,
                           const ResidualFrame& frame, std::unique_ptr<PartitionInput> input) {
    const bool needs_stencil = run.needs_stencil();
    const bool single = world.size == 1;
    const auto* seam = geometry.periodic_partition();
    const auto& boundaries = geometry.boundaries;
    if (single) {
        stage("Preparing flux surfaces");
    }

    StencilRequests requests;
    requests.sector=geometry.sector.get();
    std::unique_ptr<PartitionOperator> op;
    // Для неявного шага потребовалось бы согласовать старый поток CFL и новый слой Ньютона.
    // Поддерживаем физическое время явных схем с уже заданными временами стадий.
    bool synthetic = false;
    for (const auto& profile : boundaries.patches.profiles) synthetic |= bool(profile.synthetic);
    if (synthetic && (run.steady() || run.uses_implicit_time()))
        throw std::invalid_argument("SEM requires explicit physical time integration");
    world.local([&] {
        auto physics=case_physics(run);
        op.reset(new PartitionOperator(part, geometry.dual->view(), seam, boundaries.patches, physics, frame,
                                       world, needs_stencil ? &requests : nullptr, run.use_cuda, run.cell_height_cfl));
#ifdef AERO_HAS_ROTATION
        if (geometry.motion) op->bind_rotation(std::move(geometry.motion),part,geometry.dual->view(),frame);
#endif
        if (!run.uses_implicit_time()) op->bind_symmetry(part,frame);
        if (geometry.sector) {
            op->bind_sector(*geometry.sector,frame,run.use_cuda,run.turbulence.uses_sa());
        }
    });
    if (synthetic) {
        const auto total = world.sum(op->synthetic_sites());
        if (!total) throw std::invalid_argument("SEM: no active sites on the selected inlets");
        if (!world.rank) std::cout << "SEM: " << total << " active boundary pieces" << std::endl;
    }
    for (const auto& zone:run.output_zones) for (const auto& name:zone.variables) {
        if (diagnostic::needs_time(name)) op->enable_time_samples();
        if (diagnostic::column(name) == diagnostic::DpDt) op->enable_pressure_rate();
    }
    if (run.local_time_step_probe_node != ~MeshIndex(0)) op->set_rate_probe(run.local_time_step_probe_node);
    if (run.steady()) world.local([&] { op->prepare_steady_steps(run.use_cuda, run.local_time_step, run.local_time_step_max_ratio,
                                                             run.local_time_step_residual_limit, run.adaptive_step); });
    Id downgraded = 0;
    if (single) done();
    if (needs_stencil) {
        if (single) stage("Building reconstruction stencils");
        auto options=stencil_options(run.reconstruction,part,[&](Id p) {return &boundaries.patches.by_patch[p];});
        timed_preparation(run, world, "Stencil", [&] {
            downgraded = op->prepare_stencil(part, seam, boundaries.periodic_pairs, input.get(), requests, options);
        });
    }
    if (run.viscosity.law != "off") {
        if (single) stage("Preparing viscous operator");
        op->prepare_viscosity(part,seam,frame,run);
        if (single) done();
    }
    if(run.turbulence.uses_sa()) {
        if (single) stage("Preparing SA transport");
        timed_preparation(run, world, "SA transport", [&] {
            auto pairs=boundaries.periodic_pairs;
            if (geometry.sector) pairs.push_back(geometry.sector->pair);
            op->prepare_sa(part,seam,boundaries.patches,pairs,run.turbulence,
                           run.use_cuda,run.uses_implicit_time(),needs_stencil);
        });
    }
    geometry.sector.reset();
    if (single) {
        const auto edges = seam ? seam->edges.size() : part.mesh.view().edge_count;
        std::cout << "Computational nodes = " << op->state_nodes() << "  edges = " << edges << "  ";
    }
    if (!world.rank) {
        std::cout << "downgraded reconstruction sides = " << downgraded << '\n';
    }
    return op;
}

#ifdef AERO_WITH_KOKKOS_GPU
// Сначала все карты пробуют зарезервировать память. При отказе хотя бы одной карты
// вызывающий код освободит пробные буферы и повторит разбиение сетки.
bool prepare_gpu_memory(PartitionOperator& op, const MeshPartition& part, const RunSettings& run,
                        const Processes& world, bool compact, GpuMemoryFit& fit) {
    const bool single = world.size == 1;
    const bool pg_only=fit.pg.total()!=0 && !run.uses_implicit_time();
    world.local([&] {
        if (!world.rank)
            std::cout << "Reserving GPU memory..." << std::endl;
        // Драйвер может разрешить выделение сверх физической памяти карты.
        // Учитываем её свободный объём и при запуске одного процесса, чтобы
        // солвер успел выбрать более компактное хранение до такой подкачки.
        const bool distributed_limits = single && run.mpi_gpu_memory_mib.size()>1;
        query_gpu_memory(fit, distributed_limits ? std::vector<double>{} : run.mpi_gpu_memory_mib, world);
        fit.first = part.first_leaf;
        fit.end = part.end_leaf;
        if (pg_only) {
            // Для явной PG карта получает только потоковый оператор.
            fit.required=fit.total_bytes();
            fit.failed=fit.required>fit.budget;
        } else {
            const auto settings=run.gpu_workspace_settings();
            op.reserve_gpu(compact, fit, run.uses_implicit_time() ? &settings : nullptr);
        }
    });
    if (single) {
        std::cout << gpu_plan_report(fit) << std::endl;
        if (fit.failed) {
            throw std::runtime_error("Insufficient GPU memory for the mesh: arrays "
                + gpu_gb(fit.layout_bytes) + (fit.pg.total()?", PG "+gpu_gb(fit.pg.total()):"") + ", estimated total "
                + gpu_gb(fit.required) + ", budget " + gpu_gb(fit.budget));
        }
    } else {
        const bool retry = world.sum(fit.failed ? 1 : 0) != 0;
        const auto lines = world.gather_text(
            "rank " + std::to_string(world.rank) + " leaves [" + std::to_string(fit.first) + "," +
            std::to_string(fit.end) + ") required_bytes " + std::to_string(fit.required) + " budget_bytes " +
            std::to_string(fit.budget) + (fit.failed ? " rejected" : " reserved")+
            (fit.pg.total()?" pg_bytes "+std::to_string(fit.pg.total())+" "+pg_gpu_breakdown(fit.pg):""));
        if (!world.rank) {
            for (const auto& line : lines) {
                std::cout << "MPI GPU fit: " << line << '\n';
            }
        }
        if (retry) {
            return false;
        }
    }
    if (pg_only) return true;
    // Размер берём из той же раскладки, по которой сейчас будут загружены массивы.
    std::ostringstream placement;
    if (!single)
        placement << "Rank " << world.rank << ": ";
    placement << "Placing " << fit.array_count << (fit.pg.total() ? " base arrays on GPU (" : " arrays on GPU (")
              << gpu_gb(fit.layout_bytes) << ")...";
    const auto lines = single ? Processes::Messages{placement.str()} : world.gather_text(placement.str());
    if (!world.rank) {
        for (const auto& line : lines)
            std::cout << line << '\n';
        std::cout.flush();
    }
    world.local([&] { op.layout_gpu(compact); });
    if (!world.rank)
        std::cout << (fit.pg.total() ? "Base GPU arrays ready." : "GPU arrays ready.") << std::endl;
    return true;
}
#endif

// Вывод идёт после успешной подготовки устройства: по этой строке QA проверяет выбранного исполнителя.
void report_active_backend(const RunSettings& run, const Processes& world) {
    if (world.size == 1) {
        std::cout << "Active backend = "
                  << (run.use_cuda ? std::string(gpu_backend_label) + " device " + std::to_string(run.devices.front()) : "CPU") << '\n';
    } else if (!world.rank) {
        std::cout << "Active backend = " << (run.use_cuda ? gpu_backend_label : "CPU")
                  << " (MPI), processes = " << world.size << '\n';
    }
#ifdef AERO_WITH_KOKKOS_GPU
    if (run.use_cuda) {
        std::string description;
        world.local([&] {
            int device = 0;
            char name[256] = {};
            gpu::checked(gpu::current(&device));
            gpu::checked(gpu::selected_device_name(name, sizeof(name)));
            description = std::string(gpu_backend_label) + " device" + std::to_string(device) + ": " + name;
            if (world.size > 1) description += " (MPI rank " + std::to_string(world.rank) + ")";
        });
        if (world.size == 1) {
            std::cout << description << '\n';
            return;
        }
        const auto lines = world.gather_text(description);
        if (!world.rank) for (const auto& line : lines) std::cout << line << '\n';
    }
#endif
}

// Общий цикл времени вызывает эти операции и в обычном расчёте, и при разбиении.
// Поля остаются на выбранном исполнителе. Копию с GPU загружаем на CPU, когда её запросил вывод.
void integrate_partition(const RunSettings& run, const Processes& world, unsigned dimension,
                         PartitionStepper& stepper, PartitionOperator& op, PartitionState& fields,
                         PartitionOutput& output, Recovery& recovery, ExactError* error) {
    StepOperations operations;
    operations.control = [&](Id step, bool& changed) { return stepper.control(step,changed); };
    // Включая первый вызов после recovery и повтор отклонённого шага.
    operations.cfl_step = [&](double time, bool first_order_start, SolverTimings& timing) {
        op.set_boundary_time(run.steady()?0.:time);
        return stepper.prepare_first_stage(first_order_start, timing);
    };
    if (run.steady()) {
        operations.steady_residual = [&](bool accepted,bool first_order_start,SolverTimings& timing) {
            stepper.prepare_state_fluxes(first_order_start,timing);
            return stepper.steady_residual(accepted);
        };
    }
    bool sample_time=false, write_sa=false;
    for (const auto& zone:run.output_zones) for (const auto& name:zone.variables) {
        sample_time |= diagnostic::needs_time(name);
        write_sa |= diagnostic::turbulent(name);
    }
    op.start_samples(fields.current,recovery.samples,recovery.has_samples);
    recovery.has_samples=sample_time;
    if (output.monitors()) output.begin_step(0,0.,stepper.courant(),0.);
    operations.advance = [&](const TimeStep& step, SolverTimings& timing) {
        // При повторе значения заменяются. Записывает их только принятый шаг.
        if (output.monitors()) output.begin_step(step.number,step.end,stepper.courant(),step.dt);
        if (!stepper.attempt(step,timing)) return false;
        if (sample_time) world.local([&]{op.sample_accepted(fields.current,step.dt);});
        return true;
    };
    if (run.stabilization.active()) operations.accepted = [&](bool startup_finished) { stepper.accepted(startup_finished); };
    operations.output_state = [&](OutputReadback mode) -> const std::vector<double>& {
        if (run.use_cuda && mode!=OutputReadback::None) {
            world.local([&] { op.download(fields.current,mode!=OutputReadback::Full,
                                          mode==OutputReadback::Probes ? output.probe_count() : ~std::size_t(0)); });
        }
        return fields.current;
    };
    operations.checkpoint_history = [&](implicit::BdfHistory& history) {
        world.local([&] {
            output.flush();
            if (run.implicit_settings.second_order) op.implicit_step().export_history(history);
            recovery.stabilization_state = stepper.checkpoint();
            if (sample_time) op.copy_samples(recovery.samples);
            if(recovery.scalar) op.sa_checkpoint(recovery.scalar->current,recovery.scalar->previous,false,history.dt);
        });
    };
    if (error) operations.exact_error = [&](const TimeStep& step, const std::vector<double>& state) {
        error->write(step.number, step.end, state);
    };
    operations.report = [&](const TimeStep& step, double criterion) { stepper.write_report(step, dimension, stepper.courant(), criterion,
            run.steady_absolute ? recovery.relative_steady_residual(criterion) : criterion); };
    operations.write_fields = [&](const TimeStep& step, const std::vector<double>& snapshot,
                                  bool final_field, SolverTimings& timing) {
        // Производные принятого слоя могут использоваться для следующего CFL.
        op.set_boundary_time(run.steady()?0.:step.end);
        diagnostic::Fields data;
        std::vector<diagnostic::Moments> samples;
        std::vector<double> rotation, scalars, pressure_rate;
        if (output.schedule.column_due(diagnostic::DpDt, step.number, step.end, final_field)) {
            // После явного шага или релаксации готовим потоки принятого поля.
            // Если поле осталось прежним, BDF повторно использует потоки Ньютона.
            stepper.prepare_state_fluxes(run.first_order_start(step.end, step.number), timing);
            pressure_rate = op.output_pressure_rate(snapshot);
            data.pressure_rate = pressure_rate.data();
        }
        if (sample_time) for (unsigned c=diagnostic::DensityPrime;c<=diagnostic::EnergyPrime;++c) {
            if (!output.schedule.column_due(c,step.number,step.end,final_field)) continue;
            world.local([&]{op.copy_samples(samples);data.moments=samples.data();});
            break;
        }
        const bool write_rotation=output.schedule.column_due(diagnostic::Vorticity,step.number,step.end,final_field);
        const bool write_schlieren=output.schedule.column_due(diagnostic::Schlieren,step.number,step.end,final_field);
        std::vector<double> schlieren;
        if (write_rotation || write_schlieren) {
            op.output_gradients(snapshot,write_rotation ? &rotation : nullptr,write_schlieren ? &schlieren : nullptr);
            data.rotation=rotation.data();
            data.schlieren=schlieren.data();
        }
        const bool sa_due=write_sa && (output.schedule.column_due(diagnostic::WorkingNu,step.number,step.end,final_field) ||
                                      output.schedule.column_due(diagnostic::EddyNu,step.number,step.end,final_field));
        if (sa_due && dimension==3 && run.turbulence.uses_sigma()) stepper.prepare_state_fluxes(run.first_order_start(step.end, step.number),timing);
        if(sa_due) world.local([&]{scalars=op.sa_output(snapshot);data.sa=scalars.data();});
        output.write(step.number, step.end, snapshot, final_field,data);
    };
    integrate_time(run, world, output.schedule, recovery, fields.initial, operations);
}

// Настраивает затухание, обмен границами и дополнительные данные ограничителей шага.
void connect_partition(RunSettings& run, const MeshPartition& part, CaseGeometry& geometry,
                       const Processes& world, PartitionOperator& op) {
    if (!run.sponge.profiles.empty()) {
        Id active = 0;
        world.local([&] { active = op.prepare_sponge(part, geometry.periodic_partition(), run); });
        // При пустой выборке во всей задаче сохраняем кэш BDF и пропускаем обмен.
        if (!sponge::report(world,run,active)) run.sponge.profiles.clear();
    }
    if (world.size != 1) {
        op.connect(run.use_cuda, run.uses_implicit_time());
    }
    if (run.local_time_step_residual_limit == ResidualLimit::Stencil)
        world.local([&] { op.prepare_stencil_rates(run.use_cuda); });
    if (run.local_time_step_neighbor_ratio > 0.)
        op.prepare_neighbour_step_limit(run.local_time_step_neighbor_ratio, run.use_cuda);
}

// Восстанавливает собственные узлы и синхронизирует соседние копии. Возвращает признак загрузки из файла.
bool initialize_partition_fields(const RunSettings& run, const MeshPartition& part, CaseGeometry& geometry,
                                 const Processes& world, PartitionOperator& op, PartitionState& fields, Recovery& recovery) {
    const bool single = world.size == 1;
    // Контрольная точка хранит только собственные узлы. Соседние значения восстанавливаем обменом.
    const bool read_checkpoint = recovery.restore(fields.current, fields.initial, fields.initial_checkpoint);
    world.local([&] {
        op.apply_symmetry(fields.initial,true);
        if (run.directories.recover) op.apply_symmetry(fields.current,true);
    });
    if (!single) {
        if (run.directories.recover) op.halo_host(fields.current);
        op.halo_host(fields.initial);
    }
    world.local([&] {
        if (!run.directories.recover) fields.start_from_initial(part, geometry.periodic_partition());
    });
    if (run.viscosity.law != "off") {
        op.apply_wall(fields.initial);
        op.apply_wall(fields.current);
        if (!single) {
            op.halo_host(fields.initial);
            op.halo_host(fields.current);
        }
    }
    op.check_sector_state(fields.initial);
    if (run.directories.recover) op.check_sector_state(fields.current);
    return read_checkpoint;
}

// Готовит одну подобласть и ведёт расчёт до конечного времени.
// Возвращает -1, если для MPI с GPU нужно заново распределить сетку по картам.
int run_partition(RunSettings& run, const Processes& world,
                  const LeafLayout& layout, GpuMemoryFit* gpu, bool first_attempt, bool archive) {
#ifndef AERO_WITH_KOKKOS_GPU
    (void)gpu;
#endif
    std::unique_ptr<PartitionInput> input;
    const bool single = world.size == 1;
    auto part = load_case_mesh(run, world, archive, layout, &input);
    const auto mesh = part.mesh.view();
    const unsigned width = mesh.dimension + 2;
    CaseGeometry geometry;
    if (!prepare_case_geometry(run, part, world, first_attempt, geometry)) {
        return 2;
    }

    auto& seam = geometry.seam;
    const auto frame = momentum_frame(mesh, world, &part);
#ifdef AERO_HAS_PETROVGALERKIN
    if (is_sparse_pg(run.reconstruction.scheme)) {
        // PG собирает собственный внутренний поток. Узловая часть Aero обслуживает
        // физические площадки, стенки, модели переноса и штатный вывод полей.
        if (geometry.sector) throw MeshError("PG: sector rotation is not supported");
        auto host=run;
        host.use_cuda=run.use_cuda && run.uses_implicit_time();
        auto native=prepare_partition_operator(host,world,part,geometry,frame,std::move(input));
        connect_partition(host,part,geometry,world,*native);
        // Только после построения групп и строк известна фактическая длина
        // CSR на каждом ранге. До загрузки на карту разрешён повтор разбиения.
        const auto prepare=[&](const PgGpuMemory& plan) {
#ifdef AERO_WITH_KOKKOS_GPU
            if (run.use_cuda) {
                GpuMemoryFit local;
                auto& fit=single?local:*gpu;
                fit.pg=plan;
                if (!prepare_gpu_memory(*native,part,run,world,false,fit)) return false;
            }
#else
            (void)plan;
#endif
            report_active_backend(run,world);
            return true;
        };
        return pg::integrate(run,part,geometry,world,*native,prepare);
    }
#endif
    PartitionState fields;
    std::uint64_t stencil_peak = 0;
    auto op = prepare_partition_operator(run, world, part, geometry, frame, std::move(input));
    // После упаковки поверхностей периодическому оператору нужны только
    // нумерация, объёмы и высоты шва. Освобождаем исходную геометрию до
    // выделения буферов обмена и памяти GPU. У сектора остаётся сам MedianDual.
    geometry.release_stencil_geometry();
    const double* volumes = geometry.periodic() ? seam.volumes.data() : geometry.dual->view().volumes;
    PartitionStepper stepper(*op, fields, world, run);
    connect_partition(run, part, geometry, world, *op);
#ifdef AERO_WITH_KOKKOS_GPU
    GpuMemoryFit single_fit;
    if (single && run.use_cuda) {
        gpu = &single_fit;
    }
    if (gpu) {
        const bool compact = stepper.needs_compact_buffer();
        if (!prepare_gpu_memory(*op, part, run, world, compact, *gpu)) {
            return -1;
        }
    }
#endif
    const PartitionFileLayout file_layout(run, part, geometry.periodic_partition(), world);
    // Контрольная точка и общий файл полей используют одну таблицу исходных номеров.
    const auto hash = archive ? part.mesh_sha256 : FieldSnapshot::mesh_fingerprint(part.mesh);
    Recovery recovery(run, world, part.global_counts[0], mesh.dimension, hash, file_layout.rows);
    recovery.average_rows = &file_layout.average_rows;
    world.local([&] {
        stepper.prepare_control_file();
        if (!single) {
            stencil_peak = process_peak_kib();
        }
        geometry.swap_sector_weights(false);
        stepper.prepare_report(run, mesh.dimension, volumes);
        stepper.prepare_storage(run.use_cuda, width);
        fields.prepare(run, part, geometry.periodic_partition(), file_layout.selection, op->state_nodes(),
                       world);
    });

    const bool read_checkpoint = initialize_partition_fields(run, part, geometry, world, *op, fields, recovery);
    const auto& base = recovery.fields_directory();
    std::unique_ptr<ExactError> error;
    std::unique_ptr<PartitionOutput> output;
    if (!run.sponge.profiles.empty())
        op->bind_sponge(run,file_layout.selection,hash,fields.initial);
    // Старый формат recovery содержит исходное поле, но не его норму.
    // Вычисляем её до восстановления рабочего поля SA и параметров из control.txt.
    if (run.steady() && run.directories.recover && recovery.steady_reference < 0.) {
        SolverTimings timing(world, false, run.use_cuda, 0);
        op->first_order_start = run.first_order_start(0., 0);
#ifdef AERO_WITH_KOKKOS_GPU
        if (gpu) world.local([&] { op->upload_state(fields.initial, fields.initial); });
#endif
        op->assemble_fluxes(fields.initial, fields.initial, timing);
        recovery.steady_reference = op->steady_residual(fields.initial, fields.initial);
    }
    world.local([&] {
#ifdef AERO_WITH_KOKKOS_GPU
        if (gpu) {
            op->upload_state(fields.current, fields.initial);
            // Замер цикла начинается после завершения начальной загрузки на карту.
            if (run.mpi_timing)
                PartitionGpu::synchronize();
        }
#endif
        if (run.implicit_settings.second_order && recovery.history.dt > 0.) {
            op->implicit_step().import_history(recovery.history);
        }
        if (read_checkpoint && recovery.scalar)
            op->sa_checkpoint(recovery.scalar->current,recovery.scalar->previous,true,recovery.history.dt);
        recovery.history = implicit::BdfHistory{};
        if (run.exact_solution != ExactSolution::Off)
            error.reset(new ExactError(run, world, part, geometry.periodic_partition(), file_layout.selection,
                                       volumes, base));
        geometry.swap_sector_weights(true);
        output.reset(
            new PartitionOutput(run, part, file_layout, world, base, seam.node_dof, op.get(),geometry.boundaries.patches,recovery.averages));
        if (run.directories.recover) output->resume_histories(run.directories.output,recovery.step,recovery.time);
#ifdef AERO_WITH_KOKKOS_GPU
        if (run.use_cuda) op->prepare_surface_readback(output->surface_slots());
#endif
    });
    if (!single && run.turbulence.enabled) op->halo(fields.current,nullptr);
    if (!single) {
        write_partition_report(world, op->work(part.end_leaf - part.first_leaf), stencil_peak, std::cout);
    }
    if (run.directories.recover) {
        op->first_order_start = run.first_order_start(recovery.time, recovery.step);
        stepper.resume(recovery.stabilization_state);
    }
    print_input_warnings(run, world, std::cerr);
    report_active_backend(run, world);
    integrate_partition(run, world, mesh.dimension, stepper, *op, fields, *output, recovery, error.get());
    return 0;
}
}

// Выполняет расчёт на процессах world, уточняя размещение в run. Значение archive
// выбирает чтение разделов .mdec. Возвращает код завершения программы.
int calculate_case(RunSettings& run, const Processes& world, bool archive) {
    prepare_partition_ranks(run,world);
#ifdef AERO_WITH_KOKKOS_GPU
    if (world.size > 1 && run.use_cuda) {
        GpuPlacement gpu;
        for (bool first = true;; first = false) {
            world.local([&] { query_gpu_memory(gpu.local, run.mpi_gpu_memory_mib, world); });
            const auto plan = plan_partition(run, world, &gpu);
            // Уточнения настроек для неудачного разбиения не переносятся в следующую попытку.
            auto attempt = run;
            const int result = run_partition(attempt, world, plan, &gpu.local, first, archive);
            if (result >= 0) {
                return result;
            }
        }
    }
#endif
    return run_partition(run, world, plan_partition(run, world), nullptr, true, archive);
}
}
