#ifndef AERO_RESIDUAL_DETAIL_H
#define AERO_RESIDUAL_DETAIL_H
#include "../parallel/kernel_math.h"
#include "residual.h"
#include "../mesh/mesh_index.h"
#include "../bc/bc.h"
#include "../eulersolver/roe.h"
#include "../bc/linear_boundary.h"
#include "../eulersolver/lax_friedrichs.h"
#include "../reconstruction/reconstruction.h"
#include "mp6_cartesian.h"
#include <cstring>
namespace aero {
namespace residual_detail {
using Index = ReconstructionIndex;

// Ограничение MP остаётся в силе. Снаружи зоны отключаем только антидиссипативную
// добавку к весам MPWENO5. Газ, расщеплённый поток и перенос SA используют один выбор.
AERO_HOST_DEVICE inline Mp5Settings edge_mp5(const Surface& face, Mp5Settings mp) {
    if (face.outside_zone) mp.correction=false;
    return mp;
}

// При самостоятельном вызове оператор читает форму переменных из настроек.
struct ConfiguredVariables {
    // Возвращает текущее представление поля.
    AERO_HOST_DEVICE static ResidualVariables select(ResidualVariables configured) { return configured; }
};

// Хост один раз выбирает представление для пакета рёбер. Компилятор может
// исключить из ядра чтение и временные массивы, нужные только другой форме.
template<ResidualVariables form>
struct FixedVariables {
    // Возвращает форму, уже проверенную до запуска пакета.
    AERO_HOST_DEVICE static ResidualVariables select(ResidualVariables) { return form; }
};

#if !defined(__CUDACC_RTC__) && !defined(AERO_RESIDUAL_KERNEL_ONLY)
// Переводит вектор площади в базис компонент импульса решателя.
void project_surface(Surface&, CvVector area, unsigned dimension, const ResidualFrame&);
// Однородная среда у неподвижной стенки может двигаться только вдоль неё.
void validate_linear_walls(const Geometry&);
// Строит CSR-списки ориентированных площадок каждого узла.
void build_incidence(Index nodes, Index edges, const std::vector<Surface>& surfaces,
                     std::vector<Index>& offsets, std::vector<OrientedFace>& incidence);
// Определяет, требуется ли заменить реконструированные следы узловыми значениями.
inline bool needs_nodal_traces(BoundaryType type) {
    // На открытой метке режим меняется во времени. Для всех её узлов нужны внутренние состояния.
    return type == BoundaryType::Free;
}
#endif
// Порядок строк в упаковке обоих концов ребра. Центральная и ближние строки хранятся по одному разу.
enum WenoSlopeRow : unsigned { CentralSlope, NearLeftSlope, NearRightSlope, FarLeftSlope, FarRightSlope };

// В исходном шаблоне первые четыре строки принадлежат левой стороне, следующие четыре — правой.
// При укороченной левой стороне её противоположный наклон берём из собственной строки правой.
AERO_HOST_DEVICE constexpr unsigned edge_slope_offset(unsigned slope, unsigned left_order) {
    return slope == FarRightSlope ? 7u : (slope == NearRightSlope && left_order != 5 ? 5u : slope);
}

// Единичная нормаль площадки в базисе компонент импульса.
struct FaceNormal { double axis[3]; }; // Единичный вектор в базисе решателя.
// Невладеющие геометрия, реконструкция и параметры расчёта потоков.
struct Geometry {
    unsigned dim;              // Число компонент импульса.
    Index nodes, edges, faces; // faces включает рёбра и следующие за ними физические площадки.
    SurfaceTable surfaces;   // Геометрия в порядке буфера потоков.
    IndexArray<Index> offsets;      // Узлу i принадлежат записи от offsets[i] до offsets[i+1], не включая конец.
    FaceIncidence incidence;     // Поверхности узла со знаками для суммирования.
    BoundaryPatchView patches;         // Метки и отдельные данные для free на текущем устройстве.
    ReconstructionStencilView stencil; // Геометрические веса для восстановления состояний на рёбрах.
    ResidualOptions options;           // Переменные реконструкции, газ и решатель потока.

    // Величины, общие для смежных площадок.
    struct {
        FaceNormal* normals;        // Единичные нормали рёбер, подготовленные на текущем устройстве.
        EulerState* gas;            // Физические величины в узлах текущей стадии.
        Index state_nodes;          // Включает удалённые узлы шаблона.
    } packed;
    bool initial_on_boundary; // На GPU начальные данные можно хранить по номеру граничной площадки.

    // Возвращает число консервативных компонент состояния: размерность плюс две.
    template<unsigned fixed_dimension=0>
    AERO_HOST_DEVICE unsigned components() const { return (fixed_dimension ? fixed_dimension : dim) + 2; } // Плотность, импульс и энергия.
    // Возвращает строку площадок указанного узла.
    template <unsigned fixed_dimension=0,class T> AERO_HOST_DEVICE T* node_row(T* field, Index node) const {
        return field + node * components<fixed_dimension>();
    }
    // Вызывается только на физической границе. На CPU исходное поле адресуется
    // по узлу; на карте одна запись соответствует одной граничной площадке.
    AERO_HOST_DEVICE const double* boundary_initial(const double* initial, Index face) const {
        if (!initial) return nullptr;
        return node_row(initial, initial_on_boundary ? face - edges : surfaces[face].begin);
    }
};
// Величины одного узла нужны всем его рёбрам. Нулевая плотность отмечает ошибку разбора.
// Передаём одну готовую строку, чтобы после гашения не читать поле обратно из памяти.
KOKKOS_FORCEINLINE_FUNCTION void decode_gas_row(unsigned dimension, const double* row, double gamma,
                                               EulerState& gas) {
    if (euler_state(dimension, row, gamma, &gas) != EulerStatus::Success)
        gas.density = 0;
}

// При самостоятельной подготовке кэша выбираем строку по номеру узла.
AERO_HOST_DEVICE inline void decode_nodal_gas(unsigned dimension, const double* field, double gamma,
                                              Index i, EulerState* gas) {
    decode_gas_row(dimension, field + (dimension + 2) * i, gamma, gas[i]);
}

// Читает и преобразует компоненты текущего поля для реконструкции потока.
template<unsigned dimension>
struct GasFieldReader {
    static constexpr unsigned fixed_dimension = dimension; // Размерность пакета. Нуль означает выбор из геометрии.
    const Geometry& g;           // Размерность, параметры и готовый шаблон.
    const double* field;         // Консервативные переменные текущей стадии по узлам.
    const Surface& surface;      // Ребро, для которого восстанавливаем состояния с двух сторон.
    const EulerRoeBasis& basis;  // Один базис Роу для всех узлов шаблона данного ребра.
    const double* normal;        // Единичная нормаль этого базиса.
    ResidualVariables variables; // Величины, к которым применяются веса шаблона.
    // Переводит уже собранный наклон консервативных переменных в амплитуды волн на ребре.
    AERO_HOST_DEVICE EulerStatus project(const double* u, double* q) const {
        return euler_detail::project_characteristic<dimension>(basis, normal, g.options.gamma,
                                                    basis.kinetic_energy(), u, q);
    }
    // Физический поток в узле проецируем на нормаль текущего ребра.
    AERO_HOST_DEVICE EulerStatus physical_flux(Index node, const double* u, double* q) const {
        double speed;
        if (g.packed.gas) {
            // Номер берём из шаблона: он уже известен до чтения состояния.
            // Все компоненты физического потока используют один и тот же газ.
            const auto& gas = g.packed.gas[node];
            if (!gas.density)
                return EulerStatus::InvalidDensity;
            return euler_detail::project_flux(dimension ? dimension : g.dim, u, gas, normal, q, &speed);
        }
        return euler_flux(dimension ? dimension : g.dim, u, surface.area, g.options.gamma, q, &speed);
    }
};

// Самостоятельная проекция читает размерность из геометрии.
using Reader = GasFieldReader<0>;

// Уравнения выбираются до обхода шаблона. Один и тот же код геометрических
// сумм, нелинейных весов и ограничителей работает с обоими типами полей.
struct LinearReader {
    static constexpr unsigned fixed_dimension = 0; // Линейный оператор передаёт размерность своего фона.
    // Геометрия при чтении линеаризованных данных.
    const Geometry& g;
    // Узловое поле пульсаций.
    const double* field;
    // Площадка между реконструируемыми состояниями.
    const Surface& surface;
    // Нормаль площадки для проекции пульсаций.
    const double* normal;
    // Выбранное представление переменных реконструкции.
    ResidualVariables variables;
    // Линеаризованный оператор на данной площадке.
    const LinearFace& face;
    // Касательные оси локального базиса.
    FixedMatrix<double,2,3> tangent;
    // Физический поток в узле проецируем на нормаль текущего ребра.
    AERO_HOST_DEVICE EulerStatus physical_flux(Index, const double* q, double* flux) const {
        face.physical(q,flux);
        return EulerStatus::Success;
    }
};

// Представляет те же данные читателя в форме, известной при компиляции.
// Базовая часть используется общими проекциями газа и линеаризованных уравнений.
template<ResidualVariables form,class FieldReader>
struct EdgeFieldReader : FieldReader {
    static constexpr ResidualVariables variables = form; // Способ чтения всех опор этой реконструкции.
    // Передаёт выбранное представление также проекциям, принимающим базовый тип читателя.
    AERO_HOST_DEVICE explicit EdgeFieldReader(const FieldReader& reader) : FieldReader(reader) {
        FieldReader::variables = form;
    }
};
// Проецирует приращение состояния или потока в выбранный базис реконструкции.
template<unsigned dimension>
AERO_HOST_DEVICE inline bool project_slope(const GasFieldReader<dimension>& r, bool characteristic, double* slope) {
    return !characteristic || r.project(slope,slope) == EulerStatus::Success;
}
// Проецирует приращение состояния или потока в выбранный базис реконструкции.
AERO_HOST_DEVICE inline bool project_slope(const LinearReader& r, bool characteristic, double* q) {
    const auto& gas = r.face.gas;
    const unsigned d = r.g.dim;
    if (characteristic) {
        // Порядок совпадает с полными уравнениями: акустика, энтропия,
        // касательные компоненты и вторая акустическая характеристика.
        double w[5] = {};
        r.face.acoustic(q,w[0],w[d+1]);
        w[1] = q[0]-(w[0]+w[d+1]);
        for (unsigned t=0; t+1<d; ++t) w[2+t] = gas.rho*euler_detail::dot(d,q+1,r.tangent.row(t));
        for (unsigned k=0; k<d+2; ++k) q[k] = w[k];
    } else if (r.variables == ResidualVariables::Conservative) {
        gas.to_conservative(d,q,r.g.options.gamma);
    }
    return true;
}

// Для характеристик переносим линейную проекцию за сумму. Физический поток нелинеен,
// поэтому в режиме Flux по-прежнему вычисляем его отдельно в каждом узле до суммирования.
template<class FieldReader>
KOKKOS_FORCEINLINE_FUNCTION bool transformed_row(const FieldReader& reader, Index owner, const double* own,
                                             StencilRow row, double* out, unsigned stride) {
    const Index count = row.count;
    const unsigned width = reader.g.template components<FieldReader::fixed_dimension>();
    // Пустая строка даёт точный нулевой наклон. У такого шаблона массивы номеров и весов могут быть пусты.
    if (!count) {
        for (unsigned c = 0; c < width; ++c)
            out[c * stride] = 0;
        return true;
    }
    // Возвращает компоненты опорного поля в выбранных переменных реконструкции.
    const auto values = [&](Index i, double* buffer) -> const double* {
        const Index node = row.node(i);
        const double* state = reader.field + node * width;
        if (reader.variables != ResidualVariables::Flux)
            return state;
        if (node == owner)
            return own;
        return reader.physical_flux(node, state, buffer) == EulerStatus::Success ? buffer : nullptr;
    };
    // Возвращает вес опоры в текущей строке реконструкции.
    const auto weight = [&](Index i) { return row.weight(i); };
    double slope[5];
    if (!reconstruction_detail::sum_slope(width, count, values, weight, slope))
        return false;
    if (!project_slope(reader, reader.variables == ResidualVariables::Characteristic, slope))
        return false;
    for (unsigned c = 0; c < width; ++c)
        out[c * stride] = slope[c];
    return true;
}

// Сохраняет для каждой компоненты строки одной стороны в порядке, принятом
// в nonlinear_increment: центральная, ближняя, противоположная ближняя и дальняя.
template<class FieldReader>
KOKKOS_FORCEINLINE_FUNCTION bool read_side_slopes(const FieldReader& reader, Index row, const double* own,
                                                           double* slopes) {
    const auto& st = reader.g.stencil;
    for (unsigned k = 0; k < weno_slope_count(st.weno_order[row]); ++k)
        if (!transformed_row(reader, st.owner(row), own, st.slope_row(4*row+k), slopes + k, 4))
            return false;
    return true;
}

// По строкам этой стороны восстанавливает удвоенное приращение от узла до грани.
KOKKOS_FORCEINLINE_FUNCTION void side_increments(const ReconstructionStencilView& st, Mp5Settings mp, Index row, unsigned width,
                                             const double* slopes, double* out) {
    for (unsigned k = 0; k < width; ++k)
        out[k] = nonlinear_increment(st.weno_order[row], slopes + 4*k, st.epsilon(row), mp);
}

// Вычисляет WENO-приращение в преобразованных переменных.
template<class FieldReader>
KOKKOS_FORCEINLINE_FUNCTION bool transformed_weno_increment(const FieldReader& reader, Index row, const double* own,
                                                                    double* out) {
    const auto& st = reader.g.stencil;
    if (!st.weno_order[row])
        return transformed_row(reader, st.owner(row), own, st.linear_row(row), out, 1);
    double slopes[5 * 4];
    if (!read_side_slopes(reader, row, own, slopes)) return false;
    side_increments(st, edge_mp5(reader.surface,st.mp5), row, reader.g.template components<FieldReader::fixed_dimension>(), slopes, out);
    return true;
}

// Восстановленные значения с двух сторон одной грани, до решения задачи о распаде разрыва.
struct EdgeTraces {
    double left[5];  // Значение со стороны begin.
    double right[5]; // Значение со стороны end.
};

// Смешивает два следа EBR с их общим центральным значением до ограничения.
// Пусть L = Qi + Ql_EBR/2 и R = Qj - Qr_EBR/2. При GradC = Qj - Qi
// центральные приращения GradC ± (Ql_EBR - Qr_EBR)/2 дают один след (L + R)/2.
// Поэтому достаточно сохранить среднее следов и умножить их полуразность на upw_coeff.
AERO_HOST_DEVICE inline void blend_ebr_traces(EdgeTraces& traces, unsigned width, double upw_coeff) {
    for (unsigned k = 0; k < width; ++k) {
        const double left = 0.5 * traces.left[k];
        const double right = 0.5 * traces.right[k];
        const double center = left + right;
        const double half_jump = upw_coeff * (left - right);
        traces.left[k] = center + half_jump;
        traces.right[k] = center - half_jump;
    }
}

// После вычисления приращения сдвигаемся от своего узла к середине ребра.
AERO_HOST_DEVICE inline void add_half_increment(unsigned width, const double* node, const double* increment,
                                                 bool right, double* value) {
    for (unsigned k = 0; k < width; ++k)
        value[k] = node[k] + (right ? -0.5 : 0.5) * increment[k];
}

// Приращение схемы вдвое больше сдвига от узла к середине ребра.
// При работе с волнами сначала переводим только приращение обратно в консервативные переменные.
template<unsigned fixed_dimension=0>
KOKKOS_FORCEINLINE_FUNCTION bool trace_from_increment(unsigned width, const EulerRoeBasis* basis, const double* own,
                                                  double* increment, bool right, double* trace) {
    if (basis && euler_detail::expand_characteristic<fixed_dimension>(width, *basis, increment, increment)
                     != EulerStatus::Success)
        return false;
    add_half_increment(width,own,increment,right,trace);
    return true;
}

// Добавляет восстановленное приращение к узловому следу.
template<unsigned dimension>
AERO_HOST_DEVICE inline bool add_increment(const GasFieldReader<dimension>& r, bool characteristic, const double* own,
                                          double* increment, bool right, double* trace) {
    return trace_from_increment<dimension>(r.g.template components<dimension>(),characteristic ? &r.basis : nullptr,own,increment,right,trace);
}
// Добавляет восстановленное приращение к узловому следу.
AERO_HOST_DEVICE inline bool add_increment(const LinearReader& r, bool characteristic, const double* own,
                                          double* increment, bool right, double* trace) {
    const unsigned d = r.g.dim;
    double q[5] = {};
    if (characteristic) {
        q[0] = increment[1];
        for (unsigned t=0; t+1<d; ++t)
            for (unsigned j=0; j<d; ++j) q[j+1] += r.tangent(t, j)*increment[2+t]/r.face.gas.rho;
        r.face.add_acoustic(increment[0],increment[d+1],q);
        increment = q;
    } else if (r.variables == ResidualVariables::Conservative) {
        r.face.gas.to_primitive(d,increment,r.g.options.gamma);
    }
    return trace_from_increment(d+2,nullptr,own,increment,right,trace);
}

// Для conservative и flux базовые приращения считаем по собственным четырём
// строкам каждой стороны, тем же вызовом, что при выключенном гибриде.
template<class FieldReader>
AERO_HOST_DEVICE inline bool cartesian_hybrid_increments(const FieldReader& reader, Index row, const FixedMatrix<double,2,5>& own,
                                                         EdgeTraces& increments) {
    const auto& st = reader.g.stencil;
    const unsigned width = reader.g.template components<FieldReader::fixed_dimension>();
    double left_rows[5*4], right_rows[5*4];
    FixedMatrix<double,5,5> slopes;
    // У сторон разные геометрические строки. Отдельные массивы дают ядру GPU
    // известный адрес четырёх наклонов каждой компоненты даже в трёхмерном случае.
    if (!read_side_slopes(reader, row, own.row(0), left_rows) ||
        !read_side_slopes(reader, row+1, own.row(1), right_rows))
        return false;
    const auto mp=edge_mp5(reader.surface,st.mp5);
    side_increments(st, mp, row, width, left_rows, increments.left);
    side_increments(st, mp, row+1, width, right_rows, increments.right);
    // Центральную и обе ближние разности берём в ориентации ребра. Только
    // для дальней точки справа нужна последняя строка правой стороны.
    for (unsigned k = 0; k < width; ++k) {
        for (unsigned j = 0; j < 4; ++j)
            slopes(j, k) = left_rows[4*k+j];
        slopes(FarRightSlope, k) = right_rows[4*k+3];
    }
    const FaceMomentumAxes axes(FieldReader::fixed_dimension ? FieldReader::fixed_dimension : reader.g.dim, reader.surface.area, reader.normal);
    const double h = reader.surface.hybrid(reader.g.options.mp6_hybrid);
    if (mp.weno)
        correct_cartesian_pair<true,FieldReader::fixed_dimension>(axes, slopes, mp, h, increments.left, increments.right);
    else
        correct_cartesian_pair<false,FieldReader::fixed_dimension>(axes, slopes, mp, h, increments.left, increments.right);
    return true;
}

// Одна пара следов на характеристику или декартову компоненту полного шаблона.
KOKKOS_FORCEINLINE_FUNCTION void mpweno_pair_increment(const FixedMatrix<double,5,5>& slopes, unsigned c,
                                                  const Mp5Settings& settings, EdgeTraces& increments) {
    mpweno5::pair<true>(slopes(FarLeftSlope,c),slopes(NearLeftSlope,c),slopes(CentralSlope,c),
                        slopes(NearRightSlope,c),slopes(FarRightSlope,c),settings.alpha,settings.correction,
                        increments.left[c],increments.right[c]);
}

// В исходном CSR пять строк полного ребра адресуются напрямую. Двухточечная строка
// даёт взвешенную разность, длинная сохраняет порядок суммирования сборщика.
template<unsigned dimension>
KOKKOS_FORCEINLINE_FUNCTION bool full_characteristic_mpweno_traces(const GasFieldReader<dimension>& reader, Index edge,
        const double* left, const double* right, EdgeTraces& traces) {
    const unsigned width = reader.g.template components<dimension>();
    const auto& stencil = reader.g.stencil;
    FixedMatrix<double,5,5> waves;
    for (unsigned k = 0; k < 5; ++k) {
        const Index r = 8*edge + edge_slope_offset(k,5);
        const Index first = stencil.slope_offsets[r];
        const Index count = stencil.slope_offsets[r+1] - first;
        double slope[5];
        if (count == 2) {
            const double* a = reader.field + width*stencil.slope_nodes[first];
            const double* b = reader.field + width*stencil.slope_nodes[first+1];
            const double w = stencil.slope_weights[first+1];
            for (unsigned c = 0; c < width; ++c) slope[c] = w*(b[c]-a[c]);
        } else {
            const auto state = [&](Index i, double*) { return reader.field + width*stencil.slope_nodes[first+i]; };
            const auto weight = [&](Index i) { return stencil.slope_weights[first+i]; };
            if (!reconstruction_detail::sum_slope(width,count,state,weight,slope)) return false;
        }
        if (reader.project(slope,waves.row(k)) != EulerStatus::Success) return false;
    }
    const auto mp=edge_mp5(reader.surface,stencil.mp5);
    for (unsigned c = 0; c < width; ++c)
        mpweno_pair_increment(waves,c,mp,traces);
    return trace_from_increment<dimension>(width,&reader.basis,left,traces.left,false,traces.left) &&
           trace_from_increment<dimension>(width,&reader.basis,right,traces.right,true,traces.right);
}

// Каждая сторона третьего порядка использует центральную и свою ближнюю строку.
// Для пятого порядка добавляются противоположная ближняя и собственная дальняя.
template<class FieldReader>
AERO_HOST_DEVICE inline bool common_mp_increments(const FieldReader& reader, Index row, const FixedMatrix<double,2,5>& own,
                                                 unsigned left_order, unsigned right_order, EdgeTraces& increments) {
    const auto& st = reader.g.stencil;
    const unsigned width = reader.g.template components<FieldReader::fixed_dimension>();
    FixedMatrix<double,5,5> slopes;
    for (unsigned k = 0; k < 5; ++k) {
        if ((k == FarLeftSlope && left_order != 5) || (k == FarRightSlope && right_order != 5)) continue;
        const unsigned offset = edge_slope_offset(k, left_order);
        const unsigned side = offset / 4;
        if (!transformed_row(reader,st.owner(row+side),own.row(side),st.slope_row(4*row+offset),slopes.row(k),1))
            return false;
    }
    const bool full = left_order == 5 && right_order == 5;
    const auto mp=edge_mp5(reader.surface,st.mp5);
    const double hybrid = full ? reader.surface.hybrid(reader.g.options.mp6_hybrid) : 0.;
    if (hybrid > 0. && reader.variables == ResidualVariables::Characteristic) {
        if (mp.weno) mp6::reconstruct<true,false,5,5,FieldReader::fixed_dimension>(slopes,width,mp,hybrid,increments.left,increments.right);
        else mp6::reconstruct<false,false,5,5,FieldReader::fixed_dimension>(slopes,width,mp,hybrid,increments.left,increments.right);
        return true;
    }
    for (unsigned c = 0; c < width; ++c) {
        const double center=slopes(CentralSlope,c), left=slopes(NearLeftSlope,c), right=slopes(NearRightSlope,c);
        if (full && mp.weno) {
            mpweno_pair_increment(slopes,c,mp,increments);
        } else if (full) {
            increments.left[c]=mp5::increment(slopes(FarLeftSlope,c),left,center,right,mp.alpha);
            increments.right[c]=mp5::increment(slopes(FarRightSlope,c),right,center,left,mp.alpha);
        } else {
            const double l[] = {center,left,right,left_order == 5 ? slopes(FarLeftSlope,c) : 0.};
            const double r[] = {center,right,left,right_order == 5 ? slopes(FarRightSlope,c) : 0.};
            increments.left[c]=nonlinear_increment(left_order,l,st.epsilon(row),mp);
            increments.right[c]=nonlinear_increment(right_order,r,st.epsilon(row+1),mp);
        }
    }
    if (hybrid > 0.) {
        const FaceMomentumAxes axes(FieldReader::fixed_dimension ? FieldReader::fixed_dimension : reader.g.dim,reader.surface.area,reader.normal);
        correct_cartesian_pair<true,FieldReader::fixed_dimension>(axes,slopes,mp,hybrid,increments.left,increments.right);
    }
    return true;
}

template<class FieldReader>
AERO_HOST_DEVICE inline bool mp_edge_traces(const FieldReader& reader, Index edge, bool common_slopes,
                                           EdgeTraces& traces) {
    const auto& st = reader.g.stencil;
    const unsigned width = reader.g.template components<FieldReader::fixed_dimension>();
    const Index row = 2*edge;
    FixedMatrix<double,2,5> own;
    for (unsigned side = 0; side < 2; ++side) {
        const Index node = side ? reader.surface.end : reader.surface.begin;
        const double* state = reader.field + node * width;
        if (reader.variables == ResidualVariables::Flux) {
            if (reader.physical_flux(node, state, own.row(side)) != EulerStatus::Success) return false;
        } else {
            for (unsigned k = 0; k < width; ++k) own(side, k) = state[k];
        }
    }
    if (common_slopes || reader.variables == ResidualVariables::Characteristic) {
        if (!common_mp_increments(reader,row,own,st.weno_order[row],st.weno_order[row+1],traces))
            return false;
    } else if (!cartesian_hybrid_increments(reader, row, own, traces))
        return false;
    const bool characteristic = reader.variables == ResidualVariables::Characteristic;
    return add_increment(reader,characteristic,own.row(0),traces.left,false,traces.left) &&
           add_increment(reader,characteristic,own.row(1),traces.right,true,traces.right);
}

// Граница с узловыми следами уже обработана в integrated_edge_flux. Здесь обе стороны используют шаблон.
template<class FieldReader>
KOKKOS_FORCEINLINE_FUNCTION bool reconstruct_edge_traces(const FieldReader& reader, Index edge, EdgeTraces& traces) {
    const auto& stencil = reader.g.stencil;
    if (stencil.weno_order && (stencil.mp5.enabled || stencil.mp5.weno)) {
        const unsigned left = stencil.weno_order[2*edge], right = stencil.weno_order[2*edge+1];
        const bool shared_mpweno = stencil.mp5.weno && stencil.can_reuse_slopes() && left && right;
        const bool shared_mp5 = stencil.shared_edge_slopes && stencil.mp5.enabled && !stencil.mp5.weno &&
                                reader.variables == ResidualVariables::Characteristic;
        if (shared_mpweno || ((reader.surface.hybrid(reader.g.options.mp6_hybrid) > 0. || shared_mp5) && left == 5 && right == 5))
            return mp_edge_traces(reader,edge,shared_mpweno,traces);
    }
    const unsigned width = reader.g.template components<FieldReader::fixed_dimension>();
    for (unsigned side = 0; side < 2; ++side) {
        const Index node = side ? reader.surface.end : reader.surface.begin;
        const double* u = reader.field + node * width;
        double* dst = side ? traces.right : traces.left;
        double physical_flux[5], increment[5]{};
        const double* own = u;
        if (reader.variables == ResidualVariables::Flux) {
            if (reader.physical_flux(node, u, physical_flux) != EulerStatus::Success)
                return false;
            own = physical_flux;
        }
        const Index row = 2 * edge + side;
        const bool valid = stencil.weno_order
            ? transformed_weno_increment(reader, row, own, increment)
            : transformed_row(reader, node, own, stencil.linear_row(row), increment, 1);
        if (!valid)
            return false;
        const bool characteristic = reader.variables == ResidualVariables::Characteristic;
        if (!add_increment(reader, characteristic, characteristic ? u : own,
                                  increment, side != 0, dst))
            return false;
    }
    // Узловые следы обрабатываются до входа сюда. Из схем со строками шаблона
    // только EBR хранит линейные веса без массива порядков WENO. Для чистой EBR
    // возвращаем исходные значения без дополнительного округления.
    const double upwind=reader.surface.upwind(reader.g.options.upw_coeff);
    if (!stencil.weno_order && upwind < 1)
        blend_ebr_traces(traces, width, upwind);
    return true;
}

// Выбирает допустимую долю приращения по ограничениям физического состояния.
AERO_HOST_DEVICE inline double limit_ratio(double base, double value, const ResidualOptions& o) {
    const double lo = base * o.trace_ratio_min, hi = base * o.trace_ratio_max;
    if (value < lo)
        return (lo - base) / (value - base);
    if (value > hi)
        return (hi - base) / (value - base);
    return 1;
}

// Ограничиваем примитивные переменные одним коэффициентом смешения.
KOKKOS_FORCEINLINE_FUNCTION bool limit_trace(unsigned d, const ResidualOptions& o, const double* node,
                                         double* trace, const double* area, double* reconstructed_flux,
                                         const EulerState* known_base = nullptr, EulerState* limited_gas = nullptr) {
    if (d < 1 || d > 3)
        return false;
    // Если след совпал с узлом, можно использовать уже проверенное состояние газа.
    if (known_base && limited_gas && !reconstructed_flux) {
        unsigned k = 0;
        while (k < d + 2 && trace[k] == node[k]) ++k;
        if (k == d + 2) {
            *limited_gas = *known_base;
            return true;
        }
    }
    EulerState decoded;
    if (!known_base && euler_state(d, node, o.gamma, &decoded) != EulerStatus::Success)
        return false;
    const EulerState& base = known_base ? *known_base : decoded;
    EulerState candidate = {};
    double weight = 0;
    if (trace[0] > 0 && trace[0] <= 1e16) {
        const auto status = euler_detail::decode_state(d, trace, o.gamma, candidate);
        if (status != EulerStatus::Success && status != EulerStatus::InvalidPressure)
            return false;
        if (status == EulerStatus::Success && candidate.pressure > 0 && candidate.pressure <= 1e16)
            weight = ::fmin(limit_ratio(base.density, candidate.density, o),
                            limit_ratio(base.pressure, candidate.pressure, o));
        else if (status == EulerStatus::InvalidPressure && candidate.pressure <= 0) {
            // При p <= 0 оставляем запас до нуля, даже если относительная нижняя граница отключена.
            const double floor = base.pressure * ::fmax(0.01, o.trace_ratio_min);
            weight = ::fmin(limit_ratio(base.density, candidate.density, o),
                            (base.pressure - floor) / (base.pressure - candidate.pressure));
        }
    } else {
        // В обычном диапазоне все компоненты уже проверены в euler_state. При возврате
        // к узловому следу проверяем их здесь, чтобы отличить выброс плотности от NaN.
        for (unsigned k = 0; k < d + 2; ++k)
            if (!euler_detail::finite(trace[k]))
                return false;
    }
    if (weight == 1) {
        if (limited_gas)
            *limited_gas = candidate;
        return true;
    }
    if (weight == 0) {
        for (unsigned k = 0; k < d + 2; ++k)
            trace[k] = node[k];
    } else {
        const double keep = 1 - weight;
        trace[0] = keep * base.density + weight * candidate.density;
        const double p = keep * base.pressure + weight * candidate.pressure;
        double kinetic = 0;
        for (unsigned k = 0; k < d; ++k) {
            const double v = keep * base.velocity[k] + weight * candidate.velocity[k];
            trace[k + 1] = trace[0] * v;
            kinetic += 0.5 * trace[k + 1] * v;
        }
        trace[d + 1] = p / (o.gamma - 1) + kinetic;
        // При больших скоростях округление полной энергии может поглотить внутреннюю.
        if (candidate.pressure <= 0) {
            EulerState checked;
            if (euler_state(d, trace, o.gamma, &checked) != EulerStatus::Success) {
                weight = 0;
                for (unsigned k = 0; k < d + 2; ++k)
                    trace[k] = node[k];
            }
        }
    }
    if (limited_gas) {
        if (weight == 0)
            *limited_gas = base;
        else if (euler_state(d, trace, o.gamma, limited_gas) != EulerStatus::Success)
            return false;
    }
    if (reconstructed_flux) {
        // В потоковых переменных тем же коэффициентом ограничиваем и восстановленный физический поток.
        double nodal_flux[5], speed;
        if (euler_flux(d, node, area, o.gamma, nodal_flux, &speed) != EulerStatus::Success)
            return false;
        for (unsigned k = 0; k < d + 2; ++k)
            reconstructed_flux[k] = (1 - weight) * nodal_flux[k] + weight * reconstructed_flux[k];
    }
    return true;
}

// Решатель выдаёт поток на единицу площади. Умножаем компоненты на площадь один раз.
// max_wave_speed остаётся скоростью: площадь для шага CFL учитывается отдельно.
AERO_HOST_DEVICE inline bool integrate_flux(unsigned width, double measure, EulerFluxResult& out) {
    for (unsigned c = 0; c < width; ++c) {
        out.flux[c] *= measure;
        if (!euler_detail::finite(out.flux[c]))
            return false;
    }
    return true;
}

// Решатель использует скорости и давления, которые уже вычислены при ограничении следов.
template<unsigned dimension=0>
KOKKOS_FORCEINLINE_FUNCTION bool solve_edge_flux(const Geometry& g, const Surface& surface,
                                              const double* left, const double* right,
                                              const euler_detail::InterfaceGas& nodal_gas,
                                              const euler_detail::InterfaceGas& trace_gas, const EdgeTraces* physical,
                                              EulerFluxResult& out, const EulerRoeBasis* nodal_basis = nullptr) {
    const unsigned dim = dimension ? dimension : g.dim;
    EdgeTraces local;
    double speed;
    if (physical) {
        if (euler_detail::interface_wave_speed(dim, trace_gas, speed) != EulerStatus::Success)
            return false;
    } else {
        // В режиме реконструкции состояний физический поток получаем по двум следам.
        double sl, sr;
        if (euler_detail::project_flux(dim, left, trace_gas.left, trace_gas.normal, local.left, &sl) != EulerStatus::Success ||
            euler_detail::project_flux(dim, right, trace_gas.right, trace_gas.normal, local.right, &sr) != EulerStatus::Success)
            return false;
        speed = sl > sr ? sl : sr;
        physical = &local;
    }
    const euler_detail::FaceStates face = {dim, left, right, surface.area, g.options.gamma, surface.upwind(g.options.upw_coeff)};
    // Матрица Роу заморожена по узлам ребра. К ней прикладывается скачок ограниченных следов.
    EulerStatus status;
    if (g.options.solver != ResidualSolver::Roe) {
        status = euler_detail::RusanovFlux::combine(face, trace_gas, physical->left, physical->right, speed, &out);
    } else if (nodal_basis) {
        const auto average = euler_detail::RoeAverage::from_basis(*nodal_basis);
        status = roe_detail::RoeFlux::combine_waves(face, nodal_gas.normal, average,
                physical->left, physical->right, speed, &out, g.options.entropy_fix);
    } else {
        status = roe_detail::RoeFlux::combine(face, nodal_gas, physical->left, physical->right,
                speed, &out, g.options.entropy_fix);
    }
    return status == EulerStatus::Success && integrate_flux(dim + 2, surface.measure, out);
}

// Нормаль хранится в трёх координатах, но в 1D и 2D заполнены только рабочие оси.
// Проверяем размерность до записи, в том числе при чтении уже подготовленной нормали.
AERO_HOST_DEVICE inline bool copy_face_normal(unsigned dim, const double (&source)[3], double (&target)[3]) {
    if (dim < 1 || dim > 3)
        return false;
    for (unsigned k = 0; k < dim; ++k)
        target[k] = source[k];
    return true;
}

// Из полей узлов собирает физические величины для базиса, ограничителя и потока первого порядка.
template<unsigned dimension=0>
AERO_HOST_DEVICE inline bool edge_gas(const Geometry& g, Index edge, const Surface& surface, const double* begin,
                                      const double* end, euler_detail::InterfaceGas& base) {
    const unsigned dim = dimension ? dimension : g.dim;
    if (g.packed.gas) {
        base.left = g.packed.gas[surface.begin];
        base.right = g.packed.gas[surface.end];
        if (!base.left.density || !base.right.density)
            return false;
        if (g.packed.normals) {
            const auto& n = g.packed.normals[edge];
            return copy_face_normal(dim, n.axis, base.normal);
        }
        return euler_unit_direction(dim, surface.area, base.normal) == EulerStatus::Success;
    }
    return euler_detail::read_interface_states(dim, begin, end, surface.area, g.options.gamma,
                                               base.left, base.right, base.normal) == EulerStatus::Success;
}

// После реконструкции подставляем состояние узла только с отказавшей стороны.
// Для реконструкции потоков заменяем также её физический поток в нормали ребра.
KOKKOS_FORCEINLINE_FUNCTION bool use_first_order_side(unsigned d, const double* node, const EulerState& gas,
        const double* normal, double* state, double* flux) {
    for (unsigned k = 0; k < d + 2; ++k) state[k] = node[k];
    double speed;
    return !flux || euler_detail::project_flux(d, node, gas, normal, flux, &speed) == EulerStatus::Success;
}

// Ограничиваем след каждой стороны относительно своего узла. В тот же момент получаем газ для потока.
template<unsigned dimension=0>
KOKKOS_FORCEINLINE_FUNCTION bool finish_edge_flux(const Geometry& g, const Surface& surface, const double* begin,
                                              const double* end, const euler_detail::InterfaceGas& base,
                                              EdgeTraces& state, EdgeTraces* physical, EulerFluxResult& out,
                                              const EulerRoeBasis* nodal_basis = nullptr) {
    const unsigned dim = dimension ? dimension : g.dim;
    euler_detail::InterfaceGas gas;
    if (!copy_face_normal(dim, base.normal, gas.normal))
        return false;
    // Маска принадлежит ребру и обновляется при откате или снятии меток.
    // Этим кодом пользуются как полные шаблоны WENO/MP, так и разреженные.
    const unsigned mask = surface.use_nodal_traces;
    if (mask > 1) {
        if ((mask & 2) && !use_first_order_side(dim, begin, base.left, base.normal,
                state.left, physical ? physical->left : nullptr)) return false;
        if ((mask & 4) && !use_first_order_side(dim, end, base.right, base.normal,
                state.right, physical ? physical->right : nullptr)) return false;
    }
    // Если восстановлены состояния, ограничителю нужны только они. В режиме Flux дополнительно
    // передаём физический поток соответствующей стороны, который ограничивается тем же коэффициентом.
    if (!limit_trace(dim, g.options, begin, state.left, surface.area, physical ? physical->left : nullptr,
                     &base.left, &gas.left) ||
        !limit_trace(dim, g.options, end, state.right, surface.area, physical ? physical->right : nullptr,
                     &base.right, &gas.right))
        return false;
    return solve_edge_flux<dimension>(g, surface, state.left, state.right, base, gas, physical, out, nodal_basis);
}

// Здесь обе стороны пятого порядка. Ограничение следов и решатель потока общие
// с остальными рёбрами независимо от размерности и формата шаблона.
template<unsigned dimension=0>
AERO_HOST_DEVICE inline bool full_characteristic_mpweno_flux(const Geometry& g, Index edge, const double* field,
        const Surface& surface, const double* begin, const double* end, const euler_detail::InterfaceGas& base,
        EulerFluxResult& out) {
    EulerRoeBasis basis;
    if (euler_detail::build_roe_basis(dimension ? dimension : g.dim,base.left,base.right,surface.area,base.normal,g.options.gamma,&basis)
            != EulerStatus::Success) return false;
    const GasFieldReader<dimension> reader{g,field,surface,basis,base.normal,ResidualVariables::Characteristic};
    EdgeTraces state;
    return full_characteristic_mpweno_traces(reader,edge,begin,end,state) &&
           finish_edge_flux<dimension>(g,surface,begin,end,base,state,nullptr,out,&basis);
}

// Решает, нужен ли базис Роу для реконструкции или только проверка допустимости газа.
template<bool reconstruction = true,class Variables = ConfiguredVariables,unsigned dimension=0>
KOKKOS_FORCEINLINE_FUNCTION bool prepare_edge_basis(const Geometry& g, const Surface& surface,
                                                            const euler_detail::InterfaceGas& base,
                                                            EulerRoeBasis& basis) {
    // При узловых следах поток Роу сам проверяет базис. Для характеристического LF проверяем его здесь.
    const bool reconstruct_states = reconstruction && g.stencil.has_owners() && surface.use_nodal_traces != 1;
    const bool project_waves = reconstruct_states && g.stencil.weno_order;
    if (Variables::select(g.options.variables) != ResidualVariables::Characteristic ||
        (!reconstruct_states && g.options.solver == ResidualSolver::Roe))
        return true;
    // Для линейной EBR достаточно проверить средний газ. Матрицы нужны только
    // при проекции наклонов WENO и MP в характеристики.
    return euler_detail::build_roe_basis(dimension ? dimension : g.dim, base.left, base.right, surface.area, base.normal,
                                      g.options.gamma, project_waves ? &basis : nullptr) == EulerStatus::Success;
}

// Восстанавливает левый и правый следы на внутреннем ребре.
template<class Variables = ConfiguredVariables,class FieldReader>
KOKKOS_FORCEINLINE_FUNCTION bool reconstruct_pair(const Geometry& g, Index edge, FieldReader& reader,
        EdgeTraces& state, EdgeTraces& reconstructed_flux, EdgeTraces*& physical_flux) {
    // Для обоих концов нужны две строки одного шаблона, в том числе при совместном расчёте U и F(U).
    if (edge >= g.stencil.edge_count || !g.stencil.has_owners())
        return false;
    // У EBR все компоненты имеют одинаковые постоянные веса. Для базиса этого ребра
    // R·(Σ aᵢ L·Uᵢ) = Σ aᵢ Uᵢ, поскольку R и L взаимно обратны. Считаем линейную
    // строку сразу по состояниям. У WENO веса зависят от каждой характеристики отдельно.
    const auto form = Variables::select(reader.variables);
    if (form == ResidualVariables::Characteristic && g.stencil.weno_order)
        return reconstruct_edge_traces(EdgeFieldReader<ResidualVariables::Characteristic,FieldReader>{reader},edge,state);
    if (form == ResidualVariables::Flux) {
        physical_flux = &reconstructed_flux;
        if (!reconstruct_edge_traces(EdgeFieldReader<ResidualVariables::Flux,FieldReader>{reader},edge,reconstructed_flux))
            return false;
    }
    if (form == ResidualVariables::CharacteristicFlux)
        return reconstruct_edge_traces(reader,edge,state);
    return reconstruct_edge_traces(EdgeFieldReader<ResidualVariables::Conservative,FieldReader>{reader},edge,state);
}

// Для линейных уравнений фильтр положительности к пульсациям неприменим:
// обе стороны могут иметь любое конечное значение, включая ноль.
AERO_HOST_DEVICE inline bool linear_edge_flux(const Geometry& g, Index edge, const double* field, EulerFluxResult& out) {
    const auto& s = g.surfaces[edge];
    double n[3] = {};
    if (euler_unit_direction(g.dim,s.area,n) != EulerStatus::Success) return false;
    const LinearFace face(g.options.background,g.dim,n);
    const double* left = g.node_row(field,s.begin);
    const double* right = g.node_row(field,s.end);
    EdgeTraces state, flux;
    EdgeTraces* physical = nullptr;
    if (s.use_nodal_traces != 1 && g.stencil.has_owners()) {
        LinearReader reader = {g,field,s,n,g.options.variables,face,{}};
        if (reader.variables == ResidualVariables::Characteristic)
            euler_detail::face_tangents(g.dim,s.area,n,reader.tangent);
        if (!reconstruct_pair(g,edge,reader,state,flux,physical)) return false;
        left = state.left;
        right = state.right;
    }
    if (!physical) {
        face.physical(left,flux.left);
        face.physical(right,flux.right);
    }
    return face.numerical(g.options.solver == ResidualSolver::Roe,g.options.upw_coeff,left,right,
                          flux.left,flux.right,out,g.options.entropy_fix) && integrate_flux(g.components(),s.measure,out);
}

// Вычисляет поток внутренних следов с однократным умножением на площадь.
// Для целого пакета первого порядка параметр исключает локальные массивы реконструкции из ядра.
template<bool reconstruction = true,class Variables = ConfiguredVariables,unsigned dimension=0>
KOKKOS_FORCEINLINE_FUNCTION bool integrated_edge_flux(const Geometry& g, Index edge, const double* field,
                                                  EulerFluxResult& out) {
    const Surface& surface = g.surfaces[edge];
    const double* begin = g.node_row<dimension>(field, surface.begin);
    const double* end = g.node_row<dimension>(field, surface.end);
    euler_detail::InterfaceGas base;
    if (!edge_gas<dimension>(g, edge, surface, begin, end, base))
        return false;
    const auto& st = g.stencil;
    // Упакованные таблицы читаются через slope_row в mp_edge_traces и используют тот же парный ограничитель.
    const bool native_csr = st.slope_offsets && !st.central_from_edges && !st.pairs &&
                            !st.relative_pairs.codes && !st.slope_indices32;
    if (reconstruction && Variables::select(g.options.variables) == ResidualVariables::Characteristic && st.mp5.weno && native_csr &&
        surface.hybrid(g.options.mp6_hybrid) == 0. && st.has_owners() && st.can_reuse_slopes() && st.weno_order && edge < st.edge_count &&
        st.weno_order[2*edge] == 5 && st.weno_order[2*edge+1] == 5 && !surface.use_nodal_traces)
        return full_characteristic_mpweno_flux<dimension>(g,edge,field,surface,begin,end,base,out);

    EulerRoeBasis basis{};
    GasFieldReader<dimension> reader = {g, field, surface, basis, base.normal, g.options.variables};
    if (!prepare_edge_basis<reconstruction,Variables,dimension>(g, surface, base, basis))
        return false;
    if (!reconstruction || !st.has_owners() || surface.use_nodal_traces == 1)
        return solve_edge_flux<dimension>(g, surface, begin, end, base, base, nullptr, out);
    EdgeTraces state, reconstructed_flux;
    EdgeTraces* physical_flux = nullptr;
    if (!reconstruct_pair<Variables>(g,edge,reader,state,reconstructed_flux,physical_flux))
        return false;
    // У EBR проверяется только допустимость среднего газа. Заполненный для WENO/MP
    // базис содержит размерность, остальные пути оставляют её равной нулю.
    return finish_edge_flux<dimension>(g, surface, begin, end, base, state, physical_flux, out,
                            basis.dimension ? &basis : nullptr);
}

// У внешней площадки один узел. Граничное условие сразу возвращает поток через всю площадку наружу.
AERO_HOST_DEVICE inline bool integrated_boundary_flux(const Geometry& g, Index face, const double* state,
                                                      const double* initial, EulerFluxResult& out) {
    const auto& piece = g.surfaces[face];
    const auto patch = g.patches.by_patch[piece.patch];
    const double* initial_state = g.boundary_initial(initial, face);
    if (g.options.background.active()) {
        double n[3] = {};
        if (euler_unit_direction(g.dim,piece.area,n) != EulerStatus::Success) return false;
        return linear_boundary_flux(LinearFace(g.options.background,g.dim,n),patch,g.patches.free_rules,
                     g.node_row(state,piece.begin),initial_state,false,out) && integrate_flux(g.components(),piece.measure,out);
    }
    return boundary_flux(g.dim, patch, g.patches.free_rules, g.node_row(state, piece.begin), initial_state,
                         piece.area, g.options.gamma, &out, g.patches.profile(face-g.edges)) == BoundaryStatus::Success;
}

// При отсутствии списка индексов обходим все площадки в исходном порядке.
struct FaceBatch {
    Geometry geometry;        // Геометрия и схемы для всей локальной сетки.
    const MeshIndex* indices; // Поверхности данного процесса. nullptr означает последовательную нумерацию.
    Index count;              // Число поверхностей, на которых нужно вычислить поток.
    const double *state, *initial;         // Текущее и начальное состояния, необходимые граничному условию.
    EulerFluxResult* flux;                 // Одна запись на поверхность, общая для её узлов.
    double *edge_speeds, *boundary_speeds; // Необязательные выходные массивы скоростей волн.
    bool gas_current; // Стадия уже пересчитала газ во всех узлах этого поля.
    // Переключаем только представление для данной сборки потоков. Шаблоны
    // и локальные метки стабилизации остаются готовыми к использованию после t_fo.
    void use_first_order() {
        geometry.stencil = ReconstructionStencilView{};
    }
    // Определяет, требуется ли обновить кэш примитивных газовых параметров.
    bool needs_gas_update() const { return geometry.packed.gas && !gas_current; }
    // При плотном обходе k уже является номером грани. Выделенная группа
    // или подобласть MPI передаёт свой список; для GPU достаточно его адреса.
    AERO_HOST_DEVICE static Index face(const MeshIndex* selected, Index k) {
        if (!selected) return k;
        // Локальный предиктор использует память вектора поправки. Читаем представление
        // индекса по байтам, чтобы список можно было читать и из массива double без нарушения правил типов.
        MeshIndex value;
        ::memcpy(&value, reinterpret_cast<const unsigned char*>(selected) + k * sizeof(value), sizeof(value));
        return value;
    }
    // При плотном обходе k уже является номером грани. Выделенная группа
    // или подобласть MPI передаёт свой список; для GPU достаточно его адреса.
    AERO_HOST_DEVICE Index face(Index k) const { return face(indices, k); }
    // Вычисляет численный поток внутренней площадки между узлами.
    template<bool reconstruction = true,class Variables = ConfiguredVariables,unsigned dimension=0>
    AERO_HOST_DEVICE bool compute_edge(Index f) const {
        if (!integrated_edge_flux<reconstruction,Variables,dimension>(geometry, f, state, flux[f]))
            return false;
        save_speed(f);
        return true;
    }
    // Вычисляет поток внешней площадки с заданным граничным условием.
    AERO_HOST_DEVICE bool compute_boundary(Index f) const {
        if (!integrated_boundary_flux(geometry, f, state, initial, flux[f]))
            return false;
        save_speed(f);
        return true;
    }
    // Список MPI может перемежать внутренние рёбра и граничные площадки.
    // Для раздельных диапазонов исполнитель вызывает нужную функцию напрямую.
    AERO_HOST_DEVICE bool is_boundary(Index face) const { return face >= geometry.edges; }
    // Выбирает внутренний или граничный расчёт для данной площадки.
    template<bool reconstruction = true,class Variables = ConfiguredVariables,unsigned dimension=0>
    AERO_HOST_DEVICE bool compute_face(Index face) const {
        return is_boundary(face) ? compute_boundary(face) : compute_edge<reconstruction,Variables,dimension>(face);
    }
    // Вычисляет поток площадки для линеаризованной системы Эйлера.
    AERO_HOST_DEVICE bool compute_linear(Index f) const {
        if (is_boundary(f)) return compute_boundary(f);
        if (!linear_edge_flux(geometry,f,state,flux[f])) return false;
        save_speed(f);
        return true;
    }
    // Сохраняет скорость волн площадки для последующего ограничения CFL.
    AERO_HOST_DEVICE void save_speed(Index f) const {
        if (f < geometry.edges) {
            if (edge_speeds)
                edge_speeds[f] = flux[f].max_wave_speed;
        } else if (boundary_speeds)
            boundary_speeds[f - geometry.edges] = flux[f].max_wave_speed;
    }
};
// Вычисляет потоки набора внутренних и граничных площадок на CPU.
void cpu_face_fluxes(const FaceBatch&, const MeshIndex* global_nodes = nullptr);
// Готовит единичные нормали площадок на GPU.
void gpu_prepare_face_normals(const Geometry&);
// Вычисляет потоки набора площадок на GPU.
void gpu_face_fluxes(const FaceBatch&, Index* bad, void* stream);

// Собирает R одного узла в row. Один поток исполнения пишет все его компоненты.
// При известной размерности сумма остаётся в регистрах до конца обхода площадок.
template<unsigned dimension=0>
AERO_HOST_DEVICE inline bool assemble_node_residual(const Geometry& g, Index node,
                                                    const EulerFluxResult* flux, double* row) {
    const unsigned width = g.components<dimension>();
    double sum[5] = {};
    // Пять мест в локальном массиве соответствуют максимальной ширине строки.
    // Явная проверка ширины оставляет индексы суммы постоянными при развёртке
    // цикла на GPU. Укороченные строки читаем только в пределах размерности сетки.
    // Обходим только смежные поверхности в зафиксированном при подготовке порядке.
    for (Index i = g.offsets[node]; i < g.offsets[node + 1]; ++i) {
        const OrientedFace entry = g.incidence[i];
        const auto& stored = flux[entry.face()];
        // Поток наружу даёт +F, противоположная нормаль даёт −F. Площадь уже учтена.
        for (unsigned c=0;c<5;++c) if (c<width)
            sum[c] += entry.outward_flux(stored.flux[c]);
    }
    for (unsigned c=0;c<5;++c) if (c<width) {
#ifdef AERO_HAS_VISCOSITY
        if (g.options.diffusion) {
            sum[c] += g.options.diffusion[node].residual[c];
            // На неподвижной стенке скорость закреплена. Плотность и энергия остаются неизвестными.
            if (c > 0 && c+1 < width && g.options.wall[node]) sum[c] = 0.;
        }
#endif
        if (!euler_detail::finite(sum[c]))
            return false;
        row[c] = sum[c]; // Интегратор применит минус и разделит эту сумму на объём узла.
    }
    return true;
}
}
}
#endif
