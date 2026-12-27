#ifndef AERO_SOLVER_H
#define AERO_SOLVER_H
#include "../mesh/partition.h"
#include "../residual/residual.h"
#include "../parallel/processes.h"
#include "../io/settings.h"

namespace aero {
struct FlowSummary;
struct ReportDetails;
namespace implicit { struct NewtonResult; }
// Возвращает общую часть отчёта из настроек run, результата Ньютона newton
// и норм установления steady_residual и relative_residual на принятом шаге.
ReportDetails step_report_details(const RunSettings& run, const implicit::NewtonResult& newton,
                                  double steady_residual, double relative_residual);
// Собирает локальную статистику local по процессам world и печатает её на ранге 0.
// dimension задаёт размерность, step, time, cfl и dt относятся к шагу из details.
void report_step(const Processes& world, const FlowSummary& local, unsigned dimension, std::uint64_t step,
                 double time, double cfl, double dt, const ReportDetails& details);

// Настраивает штатный поток по параметрам запуска независимо от геометрии сетки.
inline ResidualOptions case_physics(const RunSettings& run) {
    auto physics=residual_options(run.reconstruction_variables,run.riemann_solver,run.gamma,
                                  run.trace_ratio_min,run.trace_ratio_max);
    physics.entropy_fix=run.entropy_fix;
    physics.upw_coeff=run.upw_coeff;
    physics.mp6_hybrid=run.mp6_hybrid;
    physics.retry_nonphysical=run.stabilization.active();
    physics.background=run.background;
    // При β≡1 используем штатную ветвь вплоть до округлений.
    if (run.turkel && run.turkel_min_mach<1.)
        physics.turkel_min_mach=run.turkel_min_mach;
    return physics;
}
// Выбирает общий для всех процессов базис компонент импульса.
ResidualFrame momentum_frame(MeshView mesh, const Processes& world, const MeshPartition* partition = nullptr);
// Выполняет расчёт на процессах world, уточняя размещение в run. Значение archive
// выбирает чтение разделов .mdec. Возвращает код завершения программы.
int calculate_case(RunSettings& run, const Processes& world, bool archive);
}
#endif
