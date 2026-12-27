#include "time_loop.h"
#include "steady_forecast.h"
#include "recovery.h"
#include "../io/report.h"
#include "../io/scheduled_output.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <limits>
#include <memory>

namespace aero {
namespace {
// Между двумя прогнозами измеряем реальное время, включая повторные попытки
// и вывод файлов. При продолжении расчёта первое окно начинается с recovery.
class CompletionForecast {
    // Монотонные часы измерения длительности шага.
    using Clock = WallTimer::Clock;
    // Момент взятия отсчёта для прогноза.
    Clock::time_point sample_;
    // Расчётное время для отсчёта.
    double time_;
    std::unique_ptr<SteadyResidualTrend> steady_trend_; // Выделяется только на ведущем процессе при включённом прогнозе steady.
    // Момент последнего принятого шага по часам исполнения.
    Clock::time_point last_accepted_;
    double step_cost_ = 0.; // Секунды на принятый шаг с учётом повторов и вывода.
    // Число доступных измерений стоимости шага.
    unsigned cost_samples_ = 0;
    // Признаки фазы первого порядка и перезапуска оценки стоимости.
    bool was_startup_ = false, restart_cost_ = false;

    // Переводит оставшееся время в календарный срок с проверкой переполнения.
    static std::string finish_time(double remaining) {
        const auto now = std::time(nullptr);
        // Слабое продвижение способно дать очень большой срок. Проверяем диапазон
        // до перевода в целые секунды, чтобы переполнение не дало дату в прошлом.
        const double seconds = std::ceil(remaining);
        if (!std::isfinite(seconds) || seconds < 0. ||
            seconds >= std::difftime((std::numeric_limits<std::time_t>::max)(), now))
            return "out of range";
        std::ostringstream out;
        out << local_date_time(now + static_cast<std::time_t>(seconds)) << " (in " << std::fixed
            << std::setprecision(1) << remaining << " s)";
        return out.str();
    }

  public:
    // Начинает измерение скорости расчёта и при необходимости создаёт тренд стационарной невязки.
    CompletionForecast(double time, bool steady)
        : sample_(Clock::now()), time_(time),
          steady_trend_(steady ? new SteadyResidualTrend : nullptr), last_accepted_(sample_) {}

    // Вызывается после записи полей принятого слоя. Неудачные попытки входят во
    // время этого шага, но не создают дополнительных значений невязки.
    void accepted_steady(double residual, bool startup, bool settings_changed) {
        if (!steady_trend_) return;
        const auto now = Clock::now();
        const double elapsed = std::chrono::duration<double>(now-last_accepted_).count();
        last_accepted_ = now;
        // У итоговой реконструкции и нового режима LTS может быть другая цена шага.
        if (restart_cost_ || was_startup_ != startup) cost_samples_ = 0;
        was_startup_ = startup;
        restart_cost_ = settings_changed;
        if (cost_samples_ < 128) ++cost_samples_;
        step_cost_ += (elapsed-step_cost_)/cost_samples_;
        // Первый порядок на старте имеет другую пространственную невязку.
        // После ручного изменения режима новая история начинается со следующего шага.
        if (settings_changed) *steady_trend_ = SteadyResidualTrend{};
        else if (!startup) steady_trend_->add(residual);
    }

    // Обновляет оценку скорости расчёта и печатает прогноз завершения.
    void report(const TimeStep& accepted, const RunSettings& run, bool finished) {
        const auto now = Clock::now();
        const double elapsed = std::chrono::duration<double>(now - sample_).count();
        std::ostringstream out;
        out << "ETA  step " << accepted.number << "  |  ";
        if (finished) {
            out << "finished " << finish_time(0.);
        } else if (!run.steady()) {
            // Используем продвижение физического времени: dt может меняться от шага к шагу.
            const double advanced = accepted.end - time_;
            out << "final time: " << finish_time(elapsed * ((run.final_time - accepted.end) / advanced));
        } else {
            out << "residual target: ";
            const double target_steps = steady_trend_->remaining_steps(run.steady_tol);
            if (target_steps > 0.)
                out << finish_time(step_cost_ * target_steps);
            else
                out << "trend unavailable";
            const double steps_left = static_cast<double>(run.steady_max_steps - accepted.number);
            out << "  |  step limit: " << finish_time(steps_left * step_cost_);
        }
        std::cout << out.str() << std::endl;
        time_ = accepted.end;
        sample_ = now;
    }
};

// Готовит шаг для интегратора по уже вычисленному ограничению CFL.
// Расписание только ограничивает длину шага. Запись полей происходит после его выполнения.
TimeStep choose_time_step(std::uint64_t next_number, double current_time, double cfl_dt,
                          const RunSettings& run, const OutputSchedule& output) {
    // Сначала ограничиваем шаг концом расчёта, затем ближайшим сроком записи полей.
    double deadline = run.steady() ? std::numeric_limits<double>::infinity() : run.final_time;
    // Все стадии шага используют один порядок. Попадаем точно в t_fo,
    // даже если CFL или расписание вывода допускают более длинный шаг.
    if (current_time < run.t_fo && run.reconstruction.scheme != ReconstructionScheme::FirstOrder) deadline = std::min(deadline, run.t_fo);
    deadline = std::min(deadline, output.next_deadline(current_time));
    const double remaining = deadline - current_time;
#ifdef AERO_HAS_ROTATION
    // Одинаковый предел для всех стадий и итераций слоя, включая повторные
    // попытки. Само значение CFL и расписание записи при этом не меняются.
    cfl_dt = run.rotation_step.limit(cfl_dt);
#endif
    const double dt = std::min(cfl_dt, remaining);
    if (!(dt > 0. && std::isfinite(dt)))
        throw std::runtime_error("Invalid time step");

    // На последнем шаге берём заданное конечное время напрямую, чтобы округление
    // при сложении не оставило ещё один шаг до конца расчёта.
    const double end_time = (dt == remaining) ? deadline : current_time + dt;
    // Даже положительный dt может быть слишком мал, чтобы изменить current_time.
    if (!std::isfinite(end_time) || !(end_time > current_time)) {
        throw std::runtime_error("Time step too small to advance time");
    }

    const bool reporting = Report::due(next_number, run.report_every);
    return {next_number, current_time, end_time, dt, reporting};
}

// Выполняет все виды вывода, назначенные на уже завершённый шаг.
void write_step_results(const TimeStep& step, OutputSchedule& output, Recovery& recovery,
                        const std::vector<double>& initial, const StepOperations& operations,
                        SolverTimings& timing, bool use_cuda, bool final_step) {
    const bool fields_due = output.due(step.number, step.end, final_step);
    const bool checkpoint_due = final_step || recovery.due(step.number);

    // Снимок полей и контрольная точка используют один и тот же буфер.
    // На GPU это одна выгрузка на оба файла. Для одного отчёта она не нужна.
    const std::vector<double>* state = nullptr;
    const bool error_due = operations.exact_error && (step.reporting || final_step);
    if (fields_due || checkpoint_due || error_due) {
        WallTimer timer(use_cuda ? timing.counter(SolverTimings::Readback) : nullptr);
        const auto mode=use_cuda && !checkpoint_due && !error_due
            ? output.readback(step.number,step.end) : OutputReadback::Full;
        state = &operations.output_state(mode);
    }
    if (error_due) operations.exact_error(step, *state);
    if (fields_due) {
        WallTimer timer(timing.counter(SolverTimings::Fields));
        operations.write_fields(step, *state, final_step, timing);
    }
    if (checkpoint_due) {
        WallTimer timer(timing.counter(SolverTimings::Recovery));
        if (operations.checkpoint_history) operations.checkpoint_history(recovery.history);
        recovery.save(step.number, step.end, *state, initial);
        recovery.history = implicit::BdfHistory{};
    }
}
}

// Ведёт расчёт до конечного времени от начального состояния или контрольной точки.
void integrate_time(const RunSettings& run, const Processes& world, OutputSchedule& output,
                    Recovery& recovery, const std::vector<double>& initial,
                    const StepOperations& operations) {
    std::uint64_t number = recovery.step;
    double time = recovery.time;
    // Даже при выводе в файл сообщение должно появиться до первого шага на любом процессе MPI.
    world.local([&] {
        if (!world.rank) {
#ifdef AERO_HAS_ROTATION
            if (std::isfinite(run.rotation_step.maximum()))
                std::cout << "Rotation time step limit = " << run.rotation_step.maximum() << '\n';
#endif
            std::cout << "Starting time integration" << std::endl;
        }
    });
    // При продолжении расчёта пропускаем уже записанные снимки.
    if (number || run.directories.recover)
        world.local([&] { output.resume(number, time); });

    SolverTimings timing(world, run.mpi_timing, run.use_cuda, number);
    // Вне CFL, невязки и попытки шага локальное время относится к управлению
    // и выводу. Вложенные фазы обменов выделяются также при отклонении шага.
    std::unique_ptr<MpiProfile> profile;
    if (run.mpi_detail) profile.reset(new MpiProfile(world.rank));
    const auto first_step = number;
    CompletionForecast forecast(time, !world.rank && run.steady() && run.prophecy_every_step);
    double& reference = recovery.steady_reference;
    double criterion = 0.;
    // Абсолютный критерий измеряется в единицах |R|/V, относительный —
    // в долях начальной нормы. Нулевой исходный отток означает стационар.
    const auto steady_measure = [&](double norm) {
        return run.steady_absolute ? norm : recovery.relative_steady_residual(norm);
    };
    const char* criterion_name = run.steady_absolute ? "absolute" : "relative";
    const bool steady = run.steady();
    bool stopped = false;
    bool check_initial = steady;
    // Возможен запуск с final_time = 0 или продолжение с уже достигнутого времени.
    // В обоих случаях итоговые файлы относятся к загруженному состоянию.
    if (!steady && time >= run.final_time)
        write_step_results({number,time,time,0.,false}, output,recovery,initial,operations,timing,run.use_cuda,true);
    else if (!number && output.due(number,time))
        write_step_results({number,time,time,0.,false}, output,recovery,initial,operations,timing,run.use_cuda,false);
    while (steady || time < run.final_time) {
        if (number == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("Step number overflow");
        }
        const bool first_order_start = run.first_order_start(time, number);
        double cfl_dt;
        {
            MpiProfile::Scope compute(MpiProfile::Local);
            cfl_dt=operations.cfl_step(time,first_order_start,timing);
        }
        // При продолжении сравниваем загруженное поле с исходным полем всего расчёта.
        if (check_initial) {
            double norm;
            {
                MpiProfile::Scope compute(MpiProfile::Local);
                norm=operations.steady_residual(false,first_order_start,timing);
            }
            if (reference < 0.) reference = norm;
            criterion = steady_measure(norm);
            check_initial = false;
            const bool converged = !first_order_start && criterion <= run.steady_tol;
            if (converged || number >= run.steady_max_steps) {
                write_step_results({number,time,time,0.,false}, output,recovery,initial,operations,timing,run.use_cuda,true);
                if (converged) break;
                throw std::runtime_error("Steady: pseudo-step limit reached before convergence");
            }
        }
        const TimeStep step = choose_time_step(number + 1, time, cfl_dt, run, output);
        {
            MpiProfile::Scope compute(MpiProfile::Local);
            if (!operations.advance(step, timing)) continue; // Время и расписание вывода остаются прежними.
        }
        number = step.number;
        time = step.end;
        const bool next_first_order_start=run.first_order_start(time,number);
        const bool startup_finished=first_order_start && !next_first_order_start;
        bool converged = false, exhausted = false;
        if (steady) {
            // Внутренняя сходимость Ньютона относится к одному псевдошагу.
            // Для стационара отдельно проверяем полный отток из каждого объёма.
            // Даже при остановке ровно на t_fo/steps_fo проверяем выбранную
            // реконструкцию на принятом поле. История её LTS пока не получает
            // наблюдение о работе последнего шага первого порядка.
            MpiProfile::Scope compute(MpiProfile::Local);
            criterion = steady_measure(operations.steady_residual(!startup_finished,next_first_order_start,timing));
            // Выход на стационар проверяем по невязке выбранной схемы.
            converged = !next_first_order_start && criterion <= run.steady_tol;
            exhausted = number >= run.steady_max_steps;
        }
        // Отчёт относится к только что выполненному шагу. Затем выбираем CFL следующего шага
        // и применяем ручные команды. В контрольную точку попадёт уже готовое к продолжению состояние.
        if (step.reporting) operations.report(step, criterion);
        if (operations.accepted) operations.accepted(startup_finished);
        bool settings_changed = false;
        if (run.control_every && (number == first_step + 1 || number % run.control_every == 0) && operations.control)
            stopped = operations.control(number,settings_changed);
        const bool final_step = stopped || converged || exhausted || (!steady && time == run.final_time);
        // Один вызов обслуживает и расписание, и завершение: у зоны multi=1
        // будет ровно один снимок с номером последнего принятого шага.
        write_step_results(step, output, recovery, initial, operations, timing, run.use_cuda, final_step);
        forecast.accepted_steady(criterion, first_order_start, settings_changed);
        if (!world.rank && run.prophecy_every_step && number % run.prophecy_every_step == 0)
            forecast.report(step, run, final_step);
        if (steady && !world.rank && !step.reporting && (converged || exhausted))
            std::cout << "Steady " << criterion_name << " residual, step " << number << ": " << criterion << '\n';
        if (stopped || converged) break;
        if (exhausted) throw std::runtime_error("Steady: pseudo-step limit reached before convergence");
    }
    timing.report(number, std::cout);
    if (!world.rank) {
        if (stopped) std::cout << "STOP: final fields and recovery saved at step " << number << std::endl;
        else if (steady)
            std::cout << "Steady state converged, " << criterion_name << " spatial residual = " << criterion << '\n';
        std::cout << "Completed " << number << (run.local_time_step != LocalStepMode::Off ? " steps. Accumulated minimum pseudo-time step = " :
                                               steady ? " steps. Pseudo-time = " : " steps. Final time = ")
                  << time << '\n';
    }
}
}
