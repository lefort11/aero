#ifndef AERO_RESIDUAL_H
#define AERO_RESIDUAL_H

#include "../riemannsolver/linear_euler.h"
#include "../viscosity/transport.h"
#include "../viscosity/wall.h"

namespace aero {
namespace implicit { class SpatialJacobian; }
namespace residual_detail { struct Geometry; }
enum class ResidualVariables : unsigned char { Conservative, Characteristic, Flux, CharacteristicFlux };
enum class ResidualSolver : unsigned char { Roe, LocalLF };
// Параметры потоков, реконструкции, вязкости и фонового состояния.
struct ResidualOptions {
    const viscosity::Row* diffusion = nullptr; // Интегральный вклад AES в невязку каждого узла.
    const unsigned char* wall = nullptr; // Маска узлов прилипания.
    viscosity::WallData motion{}; // Кинематика и тепловые связи закреплённых узлов.
    // Возвращает ограничения узла i в базисе газа.
    AERO_HOST_DEVICE viscosity::WallState wall_state(MeshIndex i,unsigned d) const {return motion.at(wall,i,d);}
    LinearBackground background; // Параметры линейных уравнений, общие для всех граней.
    // Переменные для реконструкции на площадке.
    ResidualVariables variables;
    // Численный поток для задачи Римана.
    ResidualSolver solver;
    bool retry_nonphysical = false; // Активный откат сам собирает номера всех отказавших узлов.
    double turkel_min_mach = 0.; // Нижняя граница β, безразмерная. Ноль отключает Turkel.
    double entropy_fix = 0.; // Ноль сохраняет исходные модули собственных значений Роу.
    double upw_coeff = 1; // Вес EBR в реконструкции и множитель диссипации LF/Roe. Оценка CFL полная.
    // Показатель адиабаты газа.
    double gamma;
    double mp6_hybrid = 0; // Доля ограниченной центральной поправки на полном MP-шаблоне.
    // Допустимые отношения величин на грани к узловым значениям.
    double trace_ratio_min, trace_ratio_max;
    // Задаёт способ реконструкции, поток, параметры газа и пределы допустимости.
    ResidualOptions(ResidualVariables v = ResidualVariables::Conservative,
                    ResidualSolver s = ResidualSolver::Roe, double g = 1.4, double lo = 0, double hi = 1e16)
        : variables(v), solver(s), gamma(g), trace_ratio_min(lo), trace_ratio_max(hi) {}
};
}

#if !defined(AERO_RESIDUAL_KERNEL_ONLY)
#include "../bc/periodic.h"
#include <memory>

namespace aero {
// Переносит настройки постановки в параметры пространственного оператора.
ResidualOptions residual_options(const std::string& variables, const std::string& solver, double gamma,
                                 double trace_ratio_min = 0, double trace_ratio_max = 1e16);

// Импульс и нормаль выражены в одном ортонормированном базисе. Для вложенной 1D/2D-сетки
// касательные оси задаются в мировых координатах.
struct ResidualFrame {
    // Оси локального базиса площадки.
    CvVector axis[3];
    // Инициализирует декартов базис компонент импульса.
    ResidualFrame() : axis{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}} {}
};

// Собирает потоки площадок и пространственную невязку узлов.
class SpatialResidual {
public:
    // Подготавливает геометрию, реконструкцию и границы пространственного оператора.
    SpatialResidual(MeshView mesh, CvView cv, ReconstructionStencil stencil, const BoundaryPatches& patches,
                    ResidualOptions options, int device = -1, const ResidualFrame& frame = ResidualFrame());
    // Подготавливает геометрию, реконструкцию и границы пространственного оператора.
    SpatialResidual(unsigned dimension, PeriodicView grid, ReconstructionStencil stencil,
                    const BoundaryPatches& patches, ResidualOptions options, int device = -1,
                    const ResidualFrame& frame = ResidualFrame());
    // Освобождает принадлежащие объекту ресурсы при завершении его времени жизни.
    ~SpatialResidual();
    // Запрещает копирование, чтобы ресурсы объекта сохраняли единственного владельца.
    SpatialResidual(const SpatialResidual&) = delete;
    // Запрещает копирование, чтобы ресурсы объекта сохраняли единственного владельца.
    SpatialResidual& operator=(const SpatialResidual&) = delete;

    // Устанавливает время стадии для последующих сборок с нестационарным входом.
    void set_boundary_time(double time);

    // Все указатели относятся к выбранному исполнителю. Размещение U, U0 и R — [узел][d+2].
    // U0 может отсутствовать, если граничным условиям не нужны начальные значения. Выходные массивы должны
    // занимать отдельную память. При ошибке их значения отбрасывают. Скорости следуют порядку рёбер и граничных площадок.
    void assemble(const double* u, const double* u0, double* residual, double* edge_speeds,
                  double* boundary_speeds, void* stream = nullptr);
    // На CPU можно накапливать время цикла по граням в секундах.
    void assemble(const double* u, const double* u0, double* residual, double* edge_speeds,
                  double* boundary_speeds, void* stream, double* flux_seconds);
    // На принятом состоянии сохранённые потоки и связи с узлами используются также для CFL.
    // Объёмы и u находятся на одном исполнителе. На следующих стадиях нужна только правая часть.
    double assemble_cfl(const double* u, const double* u0, double* residual, const double* volumes,
                        double courant, void* stream = nullptr, double* flux_seconds = nullptr,
                        double* cfl_seconds = nullptr);
    // Переводит интегральную невязку в правую часть временного уравнения.
    void assemble_rhs(const double* u, const double* u0, double* residual, void* stream = nullptr,
                      double* flux_seconds = nullptr);

private:
    // Якобиан использует геометрию и потоки того же оператора.
    friend class implicit::SpatialJacobian;
    // Для якобиана используем уже спроецированные площади и ту же таблицу границ.
    int jacobian_geometry(residual_detail::Geometry& host, residual_detail::Geometry& active) const;
    struct Impl;
    std::shared_ptr<Impl> p_; // Геометрия остаётся живой, пока ей пользуется матрица.
};
}
#endif
#endif
