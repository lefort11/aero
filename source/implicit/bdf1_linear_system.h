#ifndef AERO_BDF1_LINEAR_SYSTEM_H
#define AERO_BDF1_LINEAR_SYSTEM_H
#include <memory>
#include "partition.h"
#include "implicit_settings.h"
#include "phase_timing.h"

namespace aero {
class SpatialResidual;
namespace residual_detail { struct Geometry; }
namespace implicit {
struct ScalarTopology;
enum class LinearStatus { Converged, IterationLimit, Breakdown };

// Относительный и абсолютный допуски линейного решения.
struct LinearTolerance {
    double relative = 1.e-8;       // Доля от максимальной по модулю компоненты правой части.
    double absolute = 0.;          // Допуск в единицах невязки.
    unsigned max_iterations = default_solver_max_iter; // Полные итерации BiCGSTAB, включая итерации после перезапуска.
};
// Статус сходимости, число итераций и итоговая норма линейной невязки.
struct LinearResult {
    // Причина завершения линейной итерации.
    LinearStatus status;
    unsigned iterations;          // Ноль, если начальное приближение уже удовлетворяет допуску.
    double residual_norm;         // Фактическая норма ||b−A*x||∞ для возвращённого x.
};

// Линейная система одной итерации Ньютона для BDF. Хранит матрицу, предобуславливатель
// и рабочие векторы BiCGSTAB на том же исполнителе, что и пространственная невязка.
class BdfLinearSystem {
public:
    // Создаёт пространственную матрицу, предобусловливатель и рабочие векторы BiCGSTAB.
    explicit BdfLinearSystem(const SpatialResidual& residual);
    // Создаёт пространственную матрицу, предобусловливатель и рабочие векторы BiCGSTAB.
    BdfLinearSystem(const residual_detail::Geometry& host, const residual_detail::Geometry& active, int device,
                     const Partition& partition = Partition());
    // Освобождает принадлежащие объекту ресурсы при завершении его времени жизни.
    ~BdfLinearSystem();
    // volumes содержит по одному положительному объёму на узел. initial —
    // фиксированное поле для граничных условий. time_start задаёт собственные
    // строки начала псевдошага Turkel. Поля читаются во время сборки.
    void assemble(const double* state, const double* initial, const double* volumes, double dt,
                  const MatrixSettings& settings = MatrixSettings(), bool cache_diagonal = false,
                  const PhaseTiming& timing = {}, TimeOrigin time_start = {});
    // Для нового шага BDF обновляет временную диагональ и её LU-разложение в BJ/CSGS.
    void update_time_diagonal(const double* volumes, double dt);
    // Сокращённая форма для существующих вызовов с якобианом LF и блочным Якоби.
    void assemble(const double* state, const double* initial, const double* volumes, double dt, bool simplified) {
        MatrixSettings settings;
        settings.simplified_jacobian = simplified;
        assemble(state, initial, volumes, dt, settings);
    }
    // Вычисляет (J + V/dt)*x. Вход и выход расположены в разных массивах.
    void apply(const double* x, double* result) const;
    // Одно применение выбранного предобусловливателя для пробного поля газа.
    void predict(const double* rhs,double* correction) const;
    // Максимум модуля по всем уравнениям и узлам на том же устройстве, что и матрица.
    double infinity_norm(const double* values) const;
    // Решает A*x=b с нулевой начальной поправки. b и x — отдельные массивы.
    // При исчерпании итераций или вырождении возвращает достигнутую поправку и её невязку.
    LinearResult solve(const double* b, double* x, const LinearTolerance& tolerance = LinearTolerance());
    // Даёт скалярному блоку уже подготовленную связность этой же сетки.
    ScalarTopology scalar_topology(bool colored);
private:
    // Интегратор имеет доступ к внутренней сборке системы шага.
    friend class BdfStep;
    // Заменяет только зависящую от соседей часть системы при прежних собственных строках.
    void rebind_graph(const residual_detail::Geometry& host, const residual_detail::Geometry& active,
                      const Partition& partition);
    // Отдаёт для межшаговой истории только векторы без совмещения с пространственным оператором.
    KrylovScratch prediction_storage() const;
    // Пространственный предиктор пишет в рабочий z BiCGSTAB. Вектор отката
    // сохраняет предыдущую газовую пробу до применения фильтра.
    double* predict_in_workspace(const double* rhs) const;
    // Ньютон уже измерил глобальную норму этой правой части. Передаём её в
    // BiCGSTAB, чтобы не делать вторую редукцию того же вектора на GPU и в MPI.
    LinearResult solve_with_rhs_norm(const double* b, double* x, const LinearTolerance& tolerance, double rhs_norm,
                                     double* shifted_rhs = nullptr);
    struct Storage;
    // Владеет матрицей и рабочими данными линейного решателя.
    std::unique_ptr<Storage> storage_;
};
using Bdf1LinearSystem = BdfLinearSystem;
}
}
#endif
