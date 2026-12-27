#ifndef AERO_IMPLICIT_PARTITION_H
#define AERO_IMPLICIT_PARTITION_H
#include "../timestep/node_step.h"
#include "../mesh/mesh_index.h"
#include "krylov_scratch.h"
#include <functional>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <vector>
#include "../sponge/steady.h"
#ifdef AERO_HAS_ROTATION
#include "../rotation/implicit.h"
#endif
#include "../viscosity/transport.h"

namespace aero {
struct EulerFluxResult;
struct IndexScratch;
namespace multigrid { struct Aggregates; }
namespace residual_detail { struct Geometry; }
namespace implicit {
struct GpuMatrixPlan;
// Связь численного метода с разбиением сетки. Сам решатель не зависит от MPI:
// в обычном расчёте списки пусты, номера узлов и строк совпадают.
struct Partition {
    EulerFluxResult* trial_flux = nullptr; // Потоки целой сетки исполнителя для локальной подстановки перед полной сборкой.
    std::shared_ptr<const multigrid::Aggregates> coarse_graph; // Подготовленный при оценке памяти граф агрегатов.
    std::shared_ptr<GpuMatrixPlan> gpu_matrix_plan; // Граф и раскраска из проверки размещения на карте.
    KrylovScratch krylov_scratch; // Пуст для CPU и для раздельных рабочих массивов GPU.
    double* step_start = nullptr; // Совместимая копия U_n для отката BDF1 на одной карте.
    bool coarse_product_persistent = false; // Пробы multigrid не перезаписывают поле correction Ньютона.
    bool shared_csgs = false; // Для GPU с выбранным CSGS собираем матрицу сразу в порядке проходов.
    sponge::SteadySource absorption{}; // Общие данные источника для невязки и матрицы steady.
    const SteadyNodeSteps* steady_steps = nullptr; // Владелец меняет режим между принятыми шагами.
    bool compact_jacobian = false; // Для вязких блоков использовать граф рёбер конвективного оператора.
    viscosity::Operator host_aes{}, active_aes{}; // Топология для CSR и массивы исполнителя для производных.
    MeshIndex rows = 0, faces = 0;       // Число собственных узлов и вычисляемых площадок.
    const MeshIndex* host_owned = nullptr; // Соответствие строки CSR узлу для построения структуры на CPU.
    const IndexScratch* dynamic_columns=nullptr; // Временная память для разметки изменяемого графа, nullptr для постоянной сетки.
    // Границы неизменных диапазонов узлов, включая конец последнего. Если
    // заданы, меняются только связи между диапазонами и с хвостом ореола.
    const std::vector<MeshIndex>* fixed_blocks=nullptr;
    const MeshIndex* owned = nullptr;    // То же соответствие на исполнителе данной подобласти.
    const MeshIndex* computed = nullptr; // Площадки, за производные которых отвечает процесс.
    std::function<void(double*)> share_state; // Обновить копии узлов после поправки или отката.
    std::function<void(double*,bool,bool)> sector; // Проекция поля, признаки скаляра SA и компактной нумерации.
    // Согласует парные строки вектора или решения. Вне сектора обмен отсутствует.
    void project(double* field,bool scalar=false,bool compact=true) const {
        if (sector) sector(field,scalar,compact);
    }
    std::function<void(double*)> share_blocks; // Отправить оба блока производных владельцу второго конца.
    std::function<const double*(const double*)> extend_vector; // Добавить значения вектора соседних узлов.
    std::function<double(double, bool)> reduce; // Общие максимум нормы или сумма произведений.
    std::function<void(const std::function<void()>&)> checked; // Согласовать ошибку до следующего обмена.

#ifdef AERO_HAS_ROTATION
    rotation::LinearMotion motion{}; // Данные ALE в памяти исполнителя.
    const double* phase_time = nullptr; // Время границ на CPU, меняется только между физическими шагами.
#endif

    // Выполняет локальную операцию с согласованной обработкой ошибок между рангами.
    template<class Work> void local(const Work& work) const {
        if (checked) checked(work);
        else work();
    }

    // Возвращает максимум или сумму измерений measure. Исключение одного
    // ранга отмечаем бесконечным вкладом, как при редукциях BiCGSTAB.
    // Только при нештатном результате выясняем номер ранга и исходную причину.
    template<class Measure> double checked_reduction(const Measure& measure,bool maximum) const {
        double value=0.;
        if (!reduce) {
            local([&]{value=measure();});
            return value;
        }
        std::exception_ptr failure;
        try {value=measure();}
        catch (...) {failure=std::current_exception();}
        // MPI_MAX может скрыть NaN даже при наличии ошибки на другом ранге.
        // При таком входе сначала проверяем исключения, затем воспроизводим
        // исходную редукцию без подмены значения в критерии сходимости.
        const bool marker=failure || (maximum && !std::isfinite(value));
        const auto result=reduce(marker?std::numeric_limits<double>::infinity():value,maximum);
        if (std::isfinite(result)) return result;
        local([&]{if (failure) std::rethrow_exception(failure);});
        return maximum?reduce(value,true):result;
    }

    // Возвращает общую максимальную норму без отдельного барьера при успехе.
    template<class Measure> double maximum_norm(const Measure& measure) const {
        return checked_reduction(measure,true);
    }
};
// Топология для построения CSR и адреса этой же сетки на исполнителе ранга.
struct LinearGrid {
    // Геометрия CPU для построения структуры матрицы.
    const residual_detail::Geometry& host;
    // Геометрия по адресам активного исполнителя.
    const residual_detail::Geometry& active;
    // Номер GPU или признак исполнения на CPU.
    int device;
    // Данные владения строками и обмена для распределённой матрицы.
    Partition partition;
};
}
}
#endif
