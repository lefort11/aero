#ifndef AERO_PARTITION_KERNELS_H
#define AERO_PARTITION_KERNELS_H
#include "../parallel/kernel_math.h"
#include "../residual/residual_detail.h"
#include "../explicit/explicit_stage.h"
#include <type_traits>
#ifdef AERO_HAS_ROTATION
#include "../rotation/motion.h"
#endif
#include "../mesh/mesh_index.h"
#include "../sponge/step.h"

namespace aero {
namespace viscosity { struct Operator; }
namespace turbulence { struct View; }
namespace partition_detail {
using residual_detail::Index;
// Какие поля первая стадия SSPRK должна сохранить перед обновлением узла.
enum class StageSave : unsigned char {
    None,      // Эйлер или поздняя стадия SSPRK.
    GasAndSa,  // Начала шага газа и SA записываются при обновлении строки.
    SaOnly     // Полный снимок газа уже подготовлен для отката этой попытки.
};
// Один выбор на запуск CPU/GPU. Совпадение непустых адресов гарантирует, что
// следующие стадии прочитают тот же U_n, который восстановит откат.
inline StageSave stage_save(bool save_start, const double* original, const double* backup) {
    if (!save_start) return StageSave::None;
    return backup && original == backup ? StageSave::SaOnly : StageSave::GasAndSa;
}
// Указатели этого представления действительны на устройстве, выбранном данным MPI-процессом.
struct Grid {
    // Связность и метрики для обхода контрольных объёмов.
    residual_detail::Geometry geometry;
    // Списки вычисляемых узлов и узлов во владении ранга.
    const MeshIndex *computed, *owned;
    // Число элементов в каждом из двух списков.
    Index computed_count, owned_count;
    // Объёмы узловых контрольных объёмов.
    const double* volumes;
    // Начальные данные, текущее состояние и сохранённое поле шага.
    double *initial, *state, *original;
    // Потоки газа, индексируемые по площадке.
    EulerFluxResult* flux;
    const viscosity::Operator* filtered_gas; // На цельной сетке готовим материал при обновлении газа.
    // Рабочая память для регистрации недопустимых состояний.
    Index* bad;
    Index *failed_count, *failed_nodes; // Список недопустимых собственных узлов для отката на GPU.
#ifdef AERO_HAS_ROTATION
    rotation::Spin spin; // Общая для пакета ось и угловая скорость в базисе импульса.
    Index stage_offset; // Начало диапазона ошибок узлов этой стадии в очереди одного GPU.
#endif
    sponge::Stage absorption; // Заполняется только для совмещённой последней стадии.
};
// Переводит приращение residual в приращение давления в состоянии u размерности dim.
// Для газа используется показатель gamma, а при linear давление уже хранится в поле.
AERO_HOST_DEVICE inline double pressure_derivative(unsigned dim,double gamma,bool linear,
                                                   const double* u,const double* residual) {
    // В Linear последняя компонента состояния уже является пульсацией давления.
    double pressure_balance = residual[dim + 1];
    if (!linear) {
        // В Euler p = (gamma-1)*(E - |m|²/(2*rho)). Дифференцируем по
        // консервативным переменным в состоянии именно записываемого слоя.
        double speed_squared = 0.;
        for (unsigned axis = 0; axis < dim; ++axis) {
            const double velocity = u[1 + axis] / u[0];
            pressure_balance -= velocity * residual[1 + axis];
            speed_squared += velocity * velocity;
        }
        pressure_balance = (gamma - 1.) *
                           (pressure_balance + .5 * speed_squared * residual[0]);
    }
    return pressure_balance;
}
// Пространственный оператор хранит интегральные потоки на гранях. Складываем их
// с теми же знаками и вязкими членами, что и при обновлении решения.
struct PressureRate {
    // Геометрия для суммирования потоков вокруг узла.
    residual_detail::Geometry geometry;
    // Потоки через площадки на текущем поле.
    const EulerFluxResult* flux;
    // Объём и консервативное поле для пересчёта скорости изменения давления.
    const double *volumes, *state;
    // Отображение собственной строки в узел подобласти.
    const MeshIndex* owned;
    double* values; // По одному результату на собственный узел процесса.

    // Вычисляет производную давления одного собственного узла из собранной невязки.
    AERO_HOST_DEVICE void operator()(Index row) const {
        const Index node = owned ? owned[row] : row;
        double residual[5]{};
        if (!residual_detail::assemble_node_residual(geometry, node, flux, residual)) {
            values[row] = HUGE_VAL; // Процесс сообщит номер недопустимого узла до обмена.
            return;
        }
        const unsigned dim = geometry.dim;
        const double pressure_balance=pressure_derivative(dim,geometry.options.gamma,
            geometry.options.background.active(),geometry.node_row(state,node),residual);
        // Невязка положительна при оттоке. Правая часть для узла равна -R/V.
        values[row] = -pressure_balance / volumes[node];
    }
};
// Тот же критерий плотности и давления используется на обеих архитектурах.
AERO_HOST_DEVICE inline bool admissible_node(const residual_detail::Geometry& geometry, const double* state, Index node,
                                            EulerState* validated = nullptr) {
    EulerState temporary;
    // Для целой сетки проверка Ньютона сразу наполняет существующий кэш потока.
    // Неполный MPI-раздел проверяет владельца, а полный кэш формирует после обмена.
    EulerState* gas = validated ? validated + node : &temporary;
    return euler_state(geometry.dim, geometry.node_row(state, node), geometry.options.gamma, gas) == EulerStatus::Success;
}
// Кэш описывает всё текущее поле только при проверке каждого локального узла.
// Добавляет в failed локальные номера недопустимых собственных строк.
// При наличии cache одновременно сохраняет декодированный газ для расчёта потоков.
template<class Nodes,class Failures>
inline void failed_gas_nodes(const residual_detail::Geometry& geometry,const double* field,
                             const Nodes& owned,Failures& failed,EulerState* cache=nullptr) {
    for (Index node:owned)
        if (!admissible_node(geometry,field,node,cache)) failed.push_back(node);
}

inline EulerState* validation_cache(const residual_detail::Geometry& geometry, bool whole_mesh, MeshIndex owned) {
    return whole_mesh && geometry.packed.state_nodes == owned ? geometry.packed.gas : nullptr;
}
// Обновляет один собственный узел. k — его номер среди узлов процесса.
// За шаг dt применяет stage, при save_original сохраняет состояние до шага.
// absorb включает гашение после явного обновления, dense означает прямую
// нумерацию с кэшем газа. Возвращает false при недопустимом состоянии.
template<bool absorb=false, bool dense=false, bool inviscid=false, class Stage=explicit_detail::Stage>
KOKKOS_FORCEINLINE_FUNCTION bool update_node(const Grid& g, Index k, Stage stage,
                                             double dt, bool save_original) {
    const auto& geometry = g.geometry;
    const Index node = dense || !g.owned ? k : g.owned[k];
    // У совмещённого ядра наличие кэша определено до запуска. В обычной
    // стадии оставляем прежнюю проверку, в том числе для режима отката.
    const bool cache = absorb ? dense : !g.owned && geometry.packed.gas;
    const unsigned width = geometry.components();
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    // На CPU вычисляем экспоненту до накопления невязки, чтобы вызов
    // математической библиотеки не вытеснял пять готовых сумм из регистров.
    const auto damp=absorb?g.absorption.prepare(width,node,dt):sponge::Damping{nullptr,sponge::Weights(0.)};
#endif
    double residual[5];
    // Сначала собираем всю строку выходящих потоков из готового буфера стадии.
    if (!residual_detail::assemble_node_residual<false,inviscid>(geometry, node, g.flux, residual))
        return false;

    // В поле есть и узлы соседей. В компактном снимке k считает только собственные узлы.
    double* current=g.state+node*width;
    double* start=g.original ? g.original+k*width : nullptr;
    // Поворот и гашение завершаются в строке невязки до записи газа в поле.
    // На обычной стадии обновляем поле сразу, как и при откате.
    constexpr bool buffered = absorb || !std::is_same<Stage,explicit_detail::Stage>::value;
    double* next = buffered ? residual : current;
    if (!advance_gas(stage,width,start,current,residual,g.volumes[node],dt,next,save_original))
        return false;
    if (absorb) {
        // На GPU адрес эталона и вес нужны лишь в момент смешивания.
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const auto damp=g.absorption.prepare(width,node,dt);
#endif
        if (!damp.finish(width,geometry.options.gamma,
                geometry.options.background.active(),cache,residual)) return false;
    }
    if (!inviscid) geometry.options.wall_state(node,width-2).impose(width-2,next);
    // У вращения и поглощения временная строка уже содержит результат.
    // Сохраняем его в поле и декодируем напрямую, без повторного чтения поля.
    if (buffered) for (unsigned c=0;c<5;++c) if (c<width) current[c]=residual[c];
    // Без списка owned обрабатываем всё поле. Пока строка в кэше, готовим газ для следующей стадии.
    // В разделённой сетке сначала должен закончиться обмен состояниями с соседями.
    if (cache) {
        residual_detail::decode_gas_row(geometry.dim,next,geometry.options.gamma,geometry.packed.gas[node]);
        if (!geometry.options.retry_nonphysical && !(geometry.packed.gas[node].density > 0.)) return false;
    } else if (!absorb && !geometry.options.retry_nonphysical && !geometry.options.background.active()) {
        // Даже на последней стадии проверяем допустимость принятого состояния.
        EulerState gas;
        if (euler_state(geometry.dim, g.state + node * width, geometry.options.gamma, &gas) != EulerStatus::Success)
            return false;
    }
    return true;
}

// При совмещении с подготовкой материала GPU обрабатывает всю сетку в прямой нумерации.
template<bool fused_sa, bool absorb, bool dense, class Stage>
KOKKOS_FORCEINLINE_FUNCTION bool advance_owned_node(const Grid& g, Index k, Stage stage,
        double dt, StageSave save, const viscosity::Operator* material, const turbulence::View* sa) {
    if (fused_sa) sa = material ? &material->sa : nullptr;
    if (sa && (!fused_sa || sa->active))
        sa->advance_explicit(fused_sa || !g.owned ? k : g.owned[k],stage,dt,save != StageSave::None);
    if (!update_node<absorb,dense>(g,k,stage,dt,save == StageSave::GasAndSa)) return false;
    if (material) material->prepare_gas(k,g.state,g.geometry.packed.gas);
    return true;
}
// Вид передаваемой записи. Обычное поле имеет width последовательных чисел.
 // Для потока к ним добавляется оценка скорости, хранящаяся отдельно в EulerFluxResult.
struct RecordField {
    // Число компонент в записываемой строке.
    unsigned width;
    // Плоский буфер компонент поля.
    double* values;
    // Буфер результатов вычисления потоков.
    EulerFluxResult* flux;
    // Возвращает число значений записи, включая скорость волны для потоков.
    AERO_HOST_DEVICE unsigned stride() const { return width + unsigned(flux != nullptr); }
    // Переносит одну запись состояния или потока между индексированным полем и буфером обмена.
    AERO_HOST_DEVICE void copy_record(MeshIndex i, MeshIndex k, const double* input, double* output) const {
        double* field = flux ? flux[i].flux : values + i * width;
        const auto offset = k * stride();
        for (unsigned v = 0; v < width; ++v) {
            if (output) output[offset + v] = field[v];
            else field[v] = input[offset + v];
        }
        if (flux) {
            if (output) output[offset + width] = flux[i].max_wave_speed;
            else flux[i].max_wave_speed = input[offset + width];
        }
    }
};
// Запускает обновление только собственных степеней свободы MPI-процесса.
void check_newton_nodes(Grid grid);
// Запускает GPU-обновление собственных узлов выбранной явной стадией.
void update(Grid grid, explicit_detail::Stage stage, double dt, StageSave save);
// Переносит выбранные узловые записи между полем и файлом по заданным смещениям.
void transfer(RecordField field, const MeshIndex* ids, Index count, const double* input, double* output);
}
}
#endif
