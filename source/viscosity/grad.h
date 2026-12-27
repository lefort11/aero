#pragma once
#include "../mesh/coordinate.h"
#include "../mesh/mesh_index.h"
#include "../mesh/compact_table.h"
#include "../riemannsolver/euler.h"
#include "../parallel/fixed_matrix.h"
#include <array>

namespace aero {
namespace viscosity {
// Для геометрии нужны исходные точки, даже когда периодические вершины разделяют одну
// неизвестную. В MPI пересылаем описание элемента владельцам всех его расчётных узлов.
struct Element {
    // Индекс элемента и номера его вершин.
    MeshIndex id, nodes[8];
    // Ранги владельцев вершин.
    int owners[8];
    unsigned count, neighbours[8]; // Битовая маска исходных рёбер для каждой вершины.
    Coordinate position[8];       // Координаты в базисе уравнений, с масштабом сетки.
    // Возвращает число неупорядоченных пар различных вершин.
    unsigned pair_count() const { return count*(count-1)/2; }
    // Проверяет наличие исходного ребра между локальными вершинами.
    bool edge(unsigned a, unsigned b) const { return (neighbours[a] & (1u<<b)) != 0; }
};
// Четыре пространственные диагонали гексаэдра задают четыре триангуляции AES.
// Обходим тетраэдры в одном порядке при сборке таблицы и при вычислении по координатам.
template<class Visit>
inline bool for_hex_tetrahedra(const Element& element, Visit visit) {
    unsigned count=0;
    for (unsigned a=0;a<8;++a) for (unsigned b=a+1;b<8;++b) {
        if (element.edge(a,b) || (element.neighbours[a]&element.neighbours[b])) continue;
        for (unsigned i=0;i<8;++i) for (unsigned j=i+1;j<8;++j) {
            if (i==a || i==b || j==a || j==b || !element.edge(i,j)) continue;
            visit(a,b,i,j);
            ++count;
        }
    }
    return count==24;
}
// Объёмная часть ньютоновского тензора напряжений для трёх диагональных
// производных скорости. Порядок сложения одинаков для обеих геометрий AES.
AERO_HOST_DEVICE inline double stress_volume_part(double xx, double yy, double zz) {
    return (2. / 3.) * (xx + yy + zz);
}

// Коэффициенты пары постоянны на неподвижной сетке. При обходе в обратном
// направлении матрица напряжений транспонируется, а коэффициент тепла тот же.
struct PairMetric {
    // Тепловой вес по скалярному произведению градиентов для температуры p/rho.
    AERO_HOST_DEVICE static double heat_entry(double thermal,double gamma) {return thermal/(gamma-1.);}
    // Геометрические коэффициенты тензора вязких напряжений.
    FixedMatrix<double,3,3> stress;
    // Геометрический коэффициент теплопереноса.
    double heat;
    // Из интегралов P_mn = ∫ ∂mNi ∂nNj получаем производную вязкого напряжения.
    // Одна формула используется при упаковке, чтении формы и расчёте по координатам.
    AERO_HOST_DEVICE static double stress_entry(unsigned m,unsigned n,double trace,double p_mn,double p_nm) {
        return (m==n ? trace : 0.)+p_nm-(2./3.)*p_mn;
    }
};
// Вершины элемента, веса усреднения и геометрические коэффициенты диффузии.
struct Cell {
    // Число активных вершин ячейки.
    unsigned count;
    double inverse_count; // Вес вершины при усреднении коэффициентов переноса.
    // Номера вершин в локальном порядке.
    MeshIndex node[8];
    double diffusion[8]; // Сумма геометрических коэффициентов CFL для каждой вершины.
    MeshIndex first_pair, first_vertex; // Начало таблиц пар и вершин данного элемента.
    // Вычисляет начало строки пар вершин в треугольной упаковке.
    AERO_HOST_DEVICE static unsigned pair_offset(unsigned vertices,unsigned a,unsigned b) {
        return a*(2*vertices-a-1)/2 + b-a-1; // Верхний треугольник без диагонали, a < b.
    }
    // Преобразует пару локальных вершин в индекс упакованного коэффициента.
    AERO_HOST_DEVICE MeshIndex pair_index(unsigned i, unsigned j) const {
        const unsigned a = i < j ? i : j, b = i < j ? j : i;
        return first_pair + pair_offset(count,a,b);
    }
};
// Поля записи доступны без копирования массивов в локальную память GPU.
struct CellView {
    // Число доступных узлов представления.
    unsigned count;
    // Обратное число вершин для усреднения.
    double inverse_count;
    // Представление номеров вершин в выбранной разрядности.
    IndexArray<MeshIndex> node;
    // Геометрические коэффициенты диффузии.
    const double* diffusion;
    // Смещения первых пары и вершины в рабочих массивах.
    MeshIndex first_pair,first_vertex;
    // Пустое представление используется только неактивными потоками последней группы.
    AERO_HOST_DEVICE CellView() : count(0),inverse_count(0.),node(),diffusion(nullptr),first_pair(0),first_vertex(0) {}
    // Подключает массивы исходной 64-битной записи без копирования.
    AERO_HOST_DEVICE CellView(const Cell& c) : count(c.count),inverse_count(c.inverse_count),node(c.node),
        diffusion(c.diffusion),first_pair(c.first_pair),first_vertex(c.first_vertex) {}
    // Сохраняет прежнее треугольное расположение коэффициентов пар.
    AERO_HOST_DEVICE MeshIndex pair_index(unsigned i,unsigned j) const {
        return first_pair+Cell::pair_offset(count,i<j ? i : j,i<j ? j : i);
    }
};
// Упаковываются только целые номера; коэффициенты и веса усреднения остаются double.
struct Cell32 {
    // Обратное число вершин и геометрические коэффициенты двойной точности.
    double inverse_count,diffusion[8];
    // Короткие номера вершин, их количество и смещения.
    std::uint32_t node[8],count,first_pair,first_vertex;
    // Представление ячейки для чтения из обоих форматов.
    using View=CellView;
    // Учитывает адреса таблиц пар и вершин, которые могут быть больше числа ячеек.
    static bool fits(const Cell& c) {
        if (c.first_pair>UINT32_MAX || c.first_vertex>UINT32_MAX) return false;
        for (unsigned i=0;i<c.count;++i) if (c.node[i]>UINT32_MAX) return false;
        return true;
    }
    // Неиспользуемые позиции остаются нулевыми и никогда не читаются оператором.
    static Cell32 pack(const Cell& c) {
        Cell32 result{};
        result.count=c.count; result.inverse_count=c.inverse_count;
        result.first_pair=static_cast<std::uint32_t>(c.first_pair);
        result.first_vertex=static_cast<std::uint32_t>(c.first_vertex);
        for (unsigned i=0;i<c.count;++i) {
            result.node[i]=static_cast<std::uint32_t>(c.node[i]); result.diffusion[i]=c.diffusion[i];
        }
        return result;
    }
    // Возвращает представление исходного формата на CPU и больших сетках GPU.
    AERO_HOST_DEVICE static CellView view(const Cell& c) { return CellView(c); }
    // Адреса узлов и коэффициентов указывают непосредственно в постоянную таблицу.
    AERO_HOST_DEVICE static CellView view(const Cell32& c) {
        CellView result;
        result.count=c.count; result.inverse_count=c.inverse_count;
        result.node=IndexArray<MeshIndex>(c.node); result.diffusion=c.diffusion;
        result.first_pair=c.first_pair; result.first_vertex=c.first_vertex;
        return result;
    }
};
using CellTable=CompactTable<Cell,Cell32>;
// Вклад геометрии одной пары до умножения на коэффициенты переноса.
// Эти же линейные формулы применяются к разности полей и к её производной.
struct Gradient {
    // Компоненты вязкого напряжения и член теплопереноса.
    double stress[3], heat;

};
// Разности скорости и отношения давления к плотности между состояниями.
struct Difference {
    double velocity[3], thermal; // Приращения компонент u и величины p/rho.
};
// Вычисляет разности скорости и отношения p/rho между газовыми состояниями.
template<class GasState>
AERO_HOST_DEVICE inline Difference difference(unsigned dim, const GasState& from, const GasState& to) {
    Difference change{};
    change.thermal = to.pressure_over_density - from.pressure_over_density;
    for (unsigned k = 0; k < 3; ++k) if (k < dim)
        change.velocity[k] = to.velocity[k] - from.velocity[k];
    return change;
}
// Умножаем готовую геометрическую матрицу на разности скоростей. Тем же кодом
// якобиан обрабатывает производные этих разностей по консервативным переменным.
AERO_HOST_DEVICE inline void add_gradient(unsigned dim, const PairMetric& pair, bool reverse,
                                           const Difference& change, Gradient& sum) {
    sum.heat += pair.heat * change.thermal;
    // Как и при построении пары, индексы локальных массивов ограничены
    // их вместимостью. Неактивные компоненты не участвуют даже с нулевым весом.
    for (unsigned m = 0; m < 3; ++m) if (m < dim) {
        double stress = 0.;
        for (unsigned n = 0; n < 3; ++n) if (n < dim)
            stress += (reverse ? pair.stress(n, m) : pair.stress(m, n)) * change.velocity[n];
        sum.stress[m] += stress;
    }
}
// Геометрия газа и скалярной диффузии. У гексаэдров данные напряжений
// лежат в AffineHex, в остальных случаях используется запись переменной длины.
struct AffineView;
struct GradientStencil {
    // Возвращает уже собранные коэффициенты элемента смешанной сетки для границ и пар AES.
    AERO_HOST_DEVICE AffineView shape(unsigned dim,const CellView& cell) const;
    const double* coefficients; // Компактные формы смешанной или плоской сетки.
    const double* pair_heat; // Скалярные веса в исходном порядке пар.

    // Один вес пары используется в обоих направлениях и для диффузии SA.
    AERO_HOST_DEVICE double heat(const CellView& cell, unsigned i, unsigned j) const {
        return pair_heat[cell.pair_index(i, j)];
    }

    // Восстанавливает блок по запросу столбца Якобиана или узловой строки.
    AERO_HOST_DEVICE PairMetric metric(unsigned dim, const CellView&, unsigned i, unsigned j) const;

    // Обходит остальные вершины в порядке исходного элемента.
    template<class GasState>
    AERO_HOST_DEVICE Gradient vertex_gradient(unsigned dim, const CellView& cell, unsigned i, const GasState* gas) const {
        Gradient gradient{};
        const auto& here = gas[cell.node[i]];
        for (unsigned j = 0; j < cell.count; ++j) {
            if (j == i) continue;
            const auto change = difference(dim, here, gas[cell.node[j]]);
            add_gradient(dim, metric(dim, cell, i, j), false, change, gradient);
        }
        return gradient;
    }

    // Подготавливает все производные одного элемента для сборки матрицы.
    template<class GasState>
    AERO_HOST_DEVICE void cell_gradients(unsigned dim, const CellView& cell, const GasState* gas, Gradient* output) const {
        for (unsigned i = 0; i < cell.count; ++i)
            output[cell.first_vertex+i] = vertex_gradient(dim, cell, i, gas);
    }
};

// Интегральные характеристики формы для аффинного представления и фильтра LES.
struct MeanGradient {
    Coordinate basis[8]; // Средние по объёму производные базисных функций.
    // Объём элемента для нормировки среднего градиента.
    double volume;
};
// Строит локальные интегралы для одной формы. Кэш принадлежит сборщику сетки.
struct GradientBuilder {
    using ShapeKey = std::array<double,32>; // Координаты и смежность в исходном порядке.
    static constexpr unsigned cache_limit = 4096; // Максимум сохранённых ключей на поток.
    // Возвращает одинаковые ключи только для совпадающих форм.
    static ShapeKey shape_key(const Element&, unsigned dimension);
    // Временные блоки существуют только при упаковке одного элемента.
    static void build_metrics(const Element&, unsigned dimension, double gamma, double prandtl,
                              PairMetric* pairs, double* diffusion, MeanGradient* mean);
};
}
}
