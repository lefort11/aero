#ifndef AERO_IMPLICIT_BDF1_STEP_H
#define AERO_IMPLICIT_BDF1_STEP_H
#include <functional>
#include <memory>
#include <vector>
#include <stdexcept>
#include "partition.h"
#include "implicit_settings.h"
#include "phase_timing.h"

namespace aero {
struct EulerFluxResult;
namespace residual_detail { struct Geometry; }
namespace implicit {
struct ScalarTopology;
// История принятых шагов в локальной нумерации узлов для контрольной точки.
struct BdfHistory {
    double dt = 0.;                 // Ноль означает первый шаг или старую контрольную точку BDF1.
    std::vector<double> previous;   // U_(n-1) при текущем состоянии U_n.
};
// Линейный решатель закончил попытку без решения. Газ к моменту перехвата уже восстановлен.
struct LinearSolveFailure : std::runtime_error { using std::runtime_error::runtime_error; };
// Действие связанного переноса SA при выборе начального приближения газа.
enum class CoupledStart {
    Predict, // Построить пробную рабочую вязкость перед общей сборкой на новом газе.
    Solve,   // Вычислить исходную невязку с решённым уравнением SA на старом газе.
    Restore  // Восстановить старую вязкость и заново согласовать оба уравнения.
};
// Итог одного вызова переноса при фиксированном газе.
struct TransportResult {
    double residual;       // Дефект SA; при передаче в общий Ньютон он нормирован по допуску слоя.
    unsigned corrections;  // Выполненные поправки Ньютона после проверки предиктора.
};
// Исходная невязка и принятый масштаб пробной стационарной коррекции.
struct SteadyCorrection {
    double initial_norm; // Общая норма газа и дополнительных уравнений до грубой поправки.
    double scale;        // Принятый множитель. Ноль означает отказ или равновесие.
    bool history;        // Поправка направлена вдоль изменения газа за предыдущий псевдошаг.
};
// Число поправок Ньютона и достигнутая относительная нелинейная невязка.
struct NewtonResult {
    unsigned iterations;       // Сколько поправок применили к полю.
    double relative_residual;  // Отношение норм после последней проверки полного уравнения выбранной схемы BDF.
    unsigned linear_iterations; // Сумма итераций BiCGSTAB по всем поправкам на шаге.
    std::vector<unsigned> correction_iterations; // Итерации BiCGSTAB отдельно для каждой поправки Ньютона.
    unsigned jacobian_assemblies; // Сколько раз на шаге заново дифференцировали потоки.
};
// Геометрия и потоки принадлежат пространственному оператору и живут дольше решателя.
// CPU строит структуру матрицы по host, значения блоков вычисляются по active на выбранном устройстве.
class BdfStep {
public:
    // Создаёт неявный интегратор с геометрией и обменами заданной подобласти.
    BdfStep(const residual_detail::Geometry& host, const residual_detail::Geometry& active, int device,
             const Partition& partition = Partition());
    // Освобождает принадлежащие объекту ресурсы при завершении его времени жизни.
    ~BdfStep();
    // Для подвижного графа меняет соседей и ореол в host, active и partition.
    // Исполнитель и нумерация собственных строк неизменны. История BDF2 остаётся на месте.
    void rebind_graph(const residual_detail::Geometry& host, const residual_detail::Geometry& active,
                      const Partition& partition);
    // Максимум |R_i|/V_i по собственным узлам всех процессов и всем уравнениям.
    // Для источников steady нужен state на активном исполнителе, включая
    // проверку пробного поля multigrid. Без источников достаточно потоков.
    double spatial_rate_norm(const double* volumes, const EulerFluxResult* flux, bool save_rows = false,
                             bool save_balance = false, double* state = nullptr);
    // После изменения потоков следующий шаг заново собирает начальную правую часть.
    void invalidate_spatial_balance();
    // Вычисляет пространственные скорости изменения поля без временного вклада BDF.
    const double* spatial_rates() const; // Временный буфер доступен до следующей поправки Ньютона.
    // Возвращает сохранённое поле начала текущего шага.
    const double* start_field() const; // U_n по собственным строкам последнего шага BDF1.
    // После принятия шага правая часть свободна до следующего расчёта невязки.
    double* report_workspace() const;
    // После смены оператора прошлые пространственные балансы теряют смысл.
    void clear_prediction_history();
    // Пробуем уменьшить невязку стационарного уравнения после обычного шага.
    SteadyCorrection correct_steady(double* state, const double* initial, const double* volumes,
                                    const EulerFluxResult* flux, double dt, const NewtonSettings& settings,
                                    double other_rate, const std::function<double()>& trial_norm,
                                    const std::function<void()>& restore_flux);
    // Копирует предыдущий слой BDF и его шаг для контрольной точки.
    void export_history(BdfHistory& history) const;
    // Восстанавливает предыдущий слой BDF и длительность его шага.
    void import_history(const BdfHistory& history);
    // На входе потоки уже вычислены при выборе dt. После каждой поправки refresh_fluxes
    // пересчитывает их тем же пространственным оператором. При ошибке восстанавливаем U_n.
    NewtonResult advance(double* state, const double* initial, const double* volumes,
                         const EulerFluxResult* flux, double dt, const NewtonSettings& settings,
                         const std::function<void()>& refresh_fluxes,
                         const std::function<bool()>& try_prediction_fluxes = {},
                         const std::function<bool()>& confirm_prediction = {}, const PhaseTiming& timing = {},
                         bool allow_extrapolation = true, double auto_pseudo_dt = 0.,
                         const std::function<void(CoupledStart)>& coupled_start = {},
                         const std::function<TransportResult()>& advance_transport = {});
    // Необязательный обработчик пробного поля пересчитывает те же потоки.
    // false означает физически недопустимую пробу, которую надо откатить.
    // Даёт скалярному блоку уже подготовленную связность этой же сетки.
    ScalarTopology scalar_topology(bool colored);
private:
    struct Storage;
    // История шагов и рабочие поля метода Ньютона.
    std::unique_ptr<Storage> storage_;
};
using Bdf1Step = BdfStep;
}
}
#endif
