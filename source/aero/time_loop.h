#ifndef AERO_TIME_LOOP_H
#define AERO_TIME_LOOP_H
#include "solver_timings.h"
#include <functional>

namespace aero {
class OutputSchedule;
enum class OutputReadback;
class Recovery;
namespace implicit { struct BdfHistory; }
struct RunSettings;

// Параметры одного шага, общие для всех стадий интегрирования.
struct TimeStep {
    std::uint64_t number; // Номер выполняемого шага, начиная с единицы.
    double start;         // Физическое время в начале шага.
    double end;           // Физическое время, которое примет решатель после шага.
    double dt;            // Длина шага для обновления полей на стадиях интегратора.
    bool reporting;       // Нужно ли собрать данные для отчёта за этот шаг.
};

// Операции решателя, которыми пользуется общий цикл по времени.
struct StepOperations {
    // Вычисляет ограничение CFL и оставляет потоки готовыми для первой стадии.
    std::function<double(double time, bool first_order_start, SolverTimings&)> cfl_step;
    // Готовит потоки нужного порядка и проверяет стационар. На переходе accepted=false:
    // это начальное поле новой схемы, а не её первый выполненный псевдошаг.
    std::function<double(bool accepted, bool first_order_start, SolverTimings&)> steady_residual;
    // Выполняет все стадии шага и обмен значениями в граничных узлах подобластей.
    std::function<bool(const TimeStep&, SolverTimings&)> advance;
    std::function<bool(std::uint64_t,bool&)> control; // Возвращает STOP, второй аргумент сообщает об изменении режима для прогноза.
    std::function<void(bool startup_finished)> accepted; // Выбирает CFL следующего шага до записи recovery.
    // Даёт текущее состояние в памяти CPU для вывода полей и контрольной точки.
    std::function<const std::vector<double>&(OutputReadback mode)> output_state;
    // Сравнивает принятое поле с эталоном на отчётном шаге.
    std::function<void(const TimeStep&, const std::vector<double>&)> exact_error;
    // Выгружает предыдущий принятый слой только при записи контрольной точки BDF2.
    std::function<void(implicit::BdfHistory&)> checkpoint_history;
    // Печатает сводку, собранную при выполнении шага.
    std::function<void(const TimeStep&, double)> report;
    // Записывает из одного снимка все зоны, которым подошёл срок вывода.
    // Флаг завершения запрашивает запись всех заданных зон.
    std::function<void(const TimeStep&, const std::vector<double>&, bool, SolverTimings&)> write_fields;
};

// Ведёт расчёт до конечного времени от начального состояния или контрольной точки.
void integrate_time(const RunSettings& run, const Processes& world, OutputSchedule& output,
                    Recovery& recovery, const std::vector<double>& initial, const StepOperations& operations);
}
#endif
