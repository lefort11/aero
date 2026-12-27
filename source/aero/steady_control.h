#pragma once
#include "../io/settings.h"
#include "../implicit/bdf1_step.h"
#include "../parallel/processes.h"
#include "../parallel/kokkos_host.h"
#include "../residual/step_execution.h"
#include "../timestep/steady_step_spread.h"
#include "../multigrid/schedule.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../parallel/device_check.h"
#include "../parallel/device_work.h"
#endif
#include <iomanip>
#include <iostream>
#include <sstream>

namespace aero {
namespace multigrid {class CycleSchedule;}
namespace steady_detail {
// Возвращает идентификатор оператора для продолжения расписания и статистики.
// На этапе запуска first временно заменяет пользовательскую реконструкцию.
inline std::string reconstruction_key(const RunSettings& run,bool first) {
    std::ostringstream key;
    key.imbue(std::locale::classic());
    const auto& scheme = run.reconstruction;
    key << (first ? "first_order" : scheme.name())
        << '/' << run.reconstruction_variables << '/' << run.riemann_solver
        << '/' << stencil_geometry_name(scheme.geometry) << '/' << std::setprecision(17) << scheme.max_turn_degrees
        << '/' << run.upw_coeff << '/' << run.mp6_hybrid << '/' << scheme.mpweno_ad_corr;
    if (run.entropy_fix != 0.) key << "/entropy=" << run.entropy_fix;
    if (run.turkel) key << "/turkel=" << run.turkel_min_mach;
    // Ключ контрольной точки читается одним словом. При смене зоны обновляем отсчёт невязки.
    if (!run.turbulence_zone.empty()) {
        key << "/zone=";
        for (unsigned char c : run.turbulence_zone) if (c>' ') key << c;
    }
    return key.str();
}

// Режимы ограничения по стоимости решения и росту узловой невязки.
inline bool work_limit(ResidualLimit mode) {
    return mode==ResidualLimit::Work || mode==ResidualLimit::Cfl || mode==ResidualLimit::Stencil;
}
// Выбирает режимы, для которых нужно запоминать нормы отдельных строк.
inline bool rate_limit(ResidualLimit mode) {
    return mode==ResidualLimit::Node || mode==ResidualLimit::Stencil;
}
// Сокращает отклонённый минимум и проверяет, что повтор действительно уменьшит шаг.
inline double reduced_time(double failed,double factor) {
    const double next=failed*factor;
    if (!(next>0. && next<failed))
        throw std::runtime_error("Auto LTS: cannot reduce the rejected pseudo-time step further");
    return next;
}
// Возвращает шаг после отказа BiCGSTAB и обновляет число последовательных отказов.
inline double retry(unsigned& retries,double failed) {
    if (++retries>12) throw std::runtime_error("Auto LTS: BiCGSTAB failed after 12 step reductions");
    return reduced_time(failed,.5);
}
// После принятия сбрасывает счётчики и сообщает, нужно ли сдержать рост следующего шага.
inline bool accepted(unsigned& retries,double& retry_time,unsigned iterations) {
    const bool hold=retry_time>0. || iterations>=100;
    retries=0;
    retry_time=0.;
    return hold;
}

// Общая часть адаптации шага. Состояния принадлежат исполнителю решателя.
// После повтора hold удерживает уменьшенный шаг при повышении CFL.
inline AdaptiveStepChange gas_change(const AdaptiveStepSettings& targets,unsigned dim,double gamma,
        const double* previous,const double* current,double accepted,double cfl,double last_cfl,
        bool scale_after_limit,bool hold) {
    AdaptiveStepChange change{};
    change.targets=targets;
    change.dim=dim;
    change.gamma=gamma;
    change.old_field=previous;
    change.field=current;
    const double ratio=cfl/last_cfl;
    change.fraction=scale_after_limit?accepted/last_cfl:accepted*(hold?std::min(ratio,1.):ratio);
    change.ceiling=hold?1.:targets.max_factor;
    return change;
}

// Рассчитывает узловые псевдошаги на активном исполнителе и применяет общий
// потолок. В возвращённом диапазоне счётчики ограничений локальны для ранга.
inline residual_detail::StepRange collect(const Processes& world,bool gpu,
        const residual_detail::LocalSteadySteps& steps,double ratio) {
    (void)gpu;
    residual_detail::StepRange range{max_finite_double,0.,0,0};
    double minimum,maximum;
    world.local([&] {
        if (!steps.gas.count) return;
#ifdef AERO_WITH_KOKKOS_GPU
        if (gpu) {
            device_work::check(device_work::aero_device_local_steps(steps, &range));
            return;
        }
#endif
        host_parallel::ensure_runtime();
        residual_detail::collect_local_steps(host_parallel::Range(0, steps.gas.count), steps, range);
    });
    minimum = world.minimum(range.minimum);
    maximum = world.reduce_double(range.maximum, true);
    if (!(minimum > 0. && maximum >= minimum))
        throw std::domain_error("Invalid local steady time step");
    // Минимум уже учитывает и газ, и SA на всех процессах. Ограничиваем поле один
    // раз перед Ньютоном: матрица, невязка и перенос SA затем читают один шаг узла.
    // В auto ограничиваем уже адаптированный шаг относительно минимума текущего слоя.
    if (ratio >= 1. && minimum <= max_finite_double / ratio) {
        const double ceiling = minimum * ratio;
        if (maximum > ceiling) {
            world.local([&] {
                if (range.maximum <= ceiling) return;
                const residual_detail::LimitLocalSteps limit{steps.gas.owned, steps.steps, ceiling};
#ifdef AERO_WITH_KOKKOS_GPU
                if (gpu) {
                    device_work::check(device_work::aero_device_limit_local_steps(limit, steps.gas.count));
                    return;
                }
#endif
                residual_detail::cap_local_steps(host_parallel::Range(0, steps.gas.count), limit);
            });
            maximum = ceiling; // В report попадает фактически применённый максимум.
        }
    }
    range.minimum=minimum;
    range.maximum=maximum;
    return range;
}

// Один алгоритм согласования соседних шагов. Только план обмена зависит
// от того, содержит ли граф переменные стыки. scratch и current могут меняться местами.
template<class Limit,class Exchange>
void neighbours(const Processes& world,bool gpu,const residual_detail::FluxCfl& gas,MeshIndex edges,
        double minimum,double& maximum,double*& current,Limit& limit,const Exchange& exchange) {
    (void)gpu;
    if (maximum == minimum) {
        limit.before = limit.after = 1.;
        return; // Все фактические шаги одинаковы, включая случай общего max_ratio=1.
    }
    bool first = true;
    for (;;) {
        exchange(current);
        const residual_detail::NeighbourStepSweep sweep{gas.owned, gas.offsets, gas.speeds.incidence,
            gas.speeds.surfaces, edges, current, limit.scratch, limit.ratio, minimum};
        residual_detail::NeighbourStepRange range{1., 0., 0};
        world.local([&] {
            if (!gas.count) return; // Пустой ранг всё равно участвует в обменах и проверке сходимости.
#ifdef AERO_WITH_KOKKOS_GPU
            if (gpu) {
                device_work::check(device_work::aero_device_neighbour_steps(sweep, gas.count, &range));
                return;
            }
#endif
            host_parallel::ensure_runtime();
            residual_detail::sweep_neighbour_steps(host_parallel::Range(0,gas.count), sweep, range);
        });
        if (first) limit.before = world.reduce_double(range.ratio, true);
        // Минимальный узловой dt не меняется: каждому соседу разрешён как минимум
        // этот шаг. Пропорциональное уменьшение всей попытки тоже сохраняет все отношения.
        if (limit.ratio == 1.) {
            std::swap(current, limit.scratch);
            maximum = minimum;
            limit.after = 1.;
            return;
        }
        const bool changed = world.size == 1 ? range.changed != 0 : world.sum(range.changed) != 0;
        if (!changed) {
            // Записанные значения уже совпадают с исходными. Оставляем поле с заполненными halo.
            maximum = world.reduce_double(range.maximum, true);
            limit.after = first ? limit.before : world.reduce_double(range.ratio, true);
            return;
        }
        // Одновременно переходим к новым шагам на ВСЕХ разделах, даже если
        // на этом ранге пока не было уменьшения. Следующий проход увидит изменения соседа.
        std::swap(current, limit.scratch);
        first = false;
    }
}

// Псевдошаг, который передаётся в BDF после локальных ограничений и повторов.
inline double step_fraction(const SteadyNodeSteps* local,double dt,double minimum) {
    return local && local->local?dt/minimum:dt;
}

// Переносит множитель CFL на стадию после ограничения, если включён этот режим.
inline double proposed_time(double minimum,double maximum,bool scale,double cfl) {
    if (!scale) return minimum;
    const double dt=minimum*cfl;
    if (!(dt>0.) || !std::isfinite(maximum*cfl))
        throw std::domain_error("Invalid CFL-scaled local steady time step");
    return dt;
}

// Проверяет расписание и передаёт пробу в общий решатель грубой коррекции.
// measure пересчитывает полную пространственную невязку, restore восстанавливает
// потоки принятого поля, other учитывает дополнительные уравнения переноса.
template<class Measure,class Restore>
void try_multigrid(const Processes& world,multigrid::CycleSchedule& cycle,implicit::BdfStep& bdf,
        double* state,const double* initial,const double* volumes,const EulerFluxResult* flux,
        double dt,const implicit::NewtonSettings& settings,double other,const Measure& measure,const Restore& restore) {
    if (!cycle.due()) {cycle.ordinary_step();return;}
    double after=HUGE_VAL,best_trial=HUGE_VAL;
    const auto trial_norm=[&] {
        after=measure();
        best_trial=std::min(best_trial,after);
        return after;
    };
    const auto correction=bdf.correct_steady(state,initial,volumes,flux,dt,settings,other,trial_norm,restore);
    const double fraction = correction.scale;
    const double before = correction.initial_norm;
    cycle.tested(fraction > 0.);
    if (world.rank == 0) {
        std::cout << "Steady multigrid: " << (fraction > 0. ? "accepted" : "skipped")
            << ", scale = " << fraction << ", spatial residual = " << before << " -> "
            << (fraction > 0. ? after : before);
        if (!fraction && std::isfinite(best_trial)) std::cout << ", best trial = " << best_trial;
        if (fraction > 0.) std::cout << ", direction = " << (correction.history ? "last step" : "aggregates");
        std::cout << '\n';
    }
}

// Записывает продолжение цикла и статистику работы в формате штатного recovery.
inline void save(std::ostream& out,const std::string& scheme,const multigrid::CycleSchedule* cycle,
                 const SteadyStepSpread* spread) {
    if (cycle) out<<" multigrid_cycle "<<scheme<<' '<<cycle->interval()<<' '<<cycle->remaining();
    if (spread && spread->reference()>=0.) {
        out<<" step_spread "<<scheme<<' ';
        spread->write(out);
    }
}

// Читает одну запись из потока, пропуская применение при смене схемы.
// Неизвестный тип возвращает false для диагностики вызывающим кодом.
inline bool resume(std::istream& in,const std::string& key,const std::string& expected,
                   multigrid::CycleSchedule* cycle,SteadyStepSpread* spread) {
    std::string scheme;
    if (key=="multigrid_cycle") {
        unsigned interval,remaining;
        if (!(in>>scheme>>interval>>remaining)) throw std::runtime_error("Invalid checkpoint multigrid cycle");
        if (cycle && scheme==expected) cycle->restore(interval,remaining);
    } else if (key=="step_spread") {
        if (!(in>>scheme)) throw std::runtime_error("Missing checkpoint reconstruction for local time steps");
        SteadyStepSpread restored;
        restored.read(in);
        if (spread && scheme==expected) *spread=restored;
    } else return false;
    return true;
}
}
}
