#pragma once
#include "grad.h"

namespace aero {
namespace viscosity {
// Локальный порядок начинается с вершин опорного симплекса. За ними
// расположены узлы отклонений. Верхний треугольник симметричен по парам
// (номер дополнительной вершины, компонента скорости).
struct AffineHex {
    unsigned char node[8]; // Локальный номер в исходной нумерации.
    unsigned char ordered[8]; // Обратная перестановка исходных номеров.
    FixedMatrix<double,4,4> interpolation; // Веса продолжения с опорных узлов.
    FixedMatrix<double,3,8> basis; // Средние производные базисных функций.
    double volume; // Объём элемента.
    double stress[78]; // Верхний треугольник матрицы поправок размером 12 на 12.

    // Один индекс для обеих ориентаций связи.
    AERO_HOST_DEVICE static unsigned upper_index(unsigned i, unsigned j, unsigned n) {
        const unsigned row = i < j ? i : j;
        const unsigned column = i < j ? j : i;
        return row * (2 * n - 1 - row) / 2 + column;
    }

    // Читает коэффициент геометрии в локальной нумерации.
    AERO_HOST_DEVICE unsigned order(unsigned i) const { return ordered[i]; }
    // Возвращает меру исходного элемента.
    AERO_HOST_DEVICE double measure() const { return volume; }
    // Читает одну компоненту симметричной поправки.
    AERO_HOST_DEVICE double correction(unsigned k) const { return stress[k]; }
    // В неявном решателе вычисляем только запрошенный блок.
    AERO_HOST_DEVICE PairMetric metric(unsigned first, unsigned second, double heat) const;
};

// Запись переменной длины для смешанной сетки и младших размерностей.
// Внутри идут перестановка, мера, активные строки базиса, интерполяция
// и верхний треугольник. У симплекса два последних диапазона пусты.
struct AffineView {
    const double* data; // Первое слово компактной записи.
    unsigned dim; // Размерность пространства.
    unsigned count; // Число вершин этой формы.

    // Определяет точный объём записи в словах double до выделения буфера.
    AERO_HOST_DEVICE static unsigned words(unsigned d, unsigned n) {
        const unsigned extra = n - d - 1;
        const unsigned width = d * extra;
        return 2 + d*n + (d+1)*extra + width*(width+1)/2;
    }
    // Перестановка занимает до 24 бит, представимых в double без округления.
    AERO_HOST_DEVICE unsigned order(unsigned i) const { return (unsigned(data[0]) >> (3*i)) & 7u; }
    // Мера совпадает с нормировкой среднего градиента.
    AERO_HOST_DEVICE double measure() const { return data[1]; }
    // Строки базиса не имеют дополнения до восьми вершин.
    AERO_HOST_DEVICE double basis(unsigned axis, unsigned i) const { return data[2 + axis*count + i]; }
    // Читает вес опорного узла в продолжении для дополнительной вершины.
    AERO_HOST_DEVICE double interpolation(unsigned r, unsigned i) const {
        return data[2 + dim*count + r*(dim+1) + i];
    }
    // Возвращает одно слово верхнего треугольника.
    AERO_HOST_DEVICE double correction(unsigned k) const {
        return data[2 + dim*count + (count-dim-1)*(dim+1) + k];
    }
};

// Вычитает аффинное продолжение. На собственном дополнительном узле вес равен единице.
template<class Geometry>
AERO_HOST_DEVICE inline double departure_weight(const Geometry& g, unsigned anchors, unsigned r, unsigned i) {
    return i < anchors ? -g.interpolation(r, i) : double(i == anchors + r);
}

// Один оператор для компактного гексаэдра и записей переменной длины.
// Возвращает блок непосредственно в направлении first -> second.
template<class Geometry>
AERO_HOST_DEVICE inline PairMetric affine_pair(const Geometry& g, unsigned dim, unsigned count,
                                               unsigned first, unsigned second, double heat) {
    const unsigned i = g.order(first), j = g.order(second);
    const unsigned anchors = dim + 1, extra = count - anchors;
    const unsigned r0 = i < anchors ? 0 : i - anchors, r1 = i < anchors ? extra : r0 + 1;
    const unsigned s0 = j < anchors ? 0 : j - anchors, s1 = j < anchors ? extra : s0 + 1;
    double trace = 0.;
    for (unsigned d = 0; d < dim; ++d) trace += g.basis(d,i) * g.basis(d,j);
    PairMetric pair{};
    pair.heat = heat;
    for (unsigned m = 0; m < dim; ++m)
        for (unsigned k = 0; k < dim; ++k) {
            double value = g.measure() * PairMetric::stress_entry(m,k,trace,g.basis(m,i)*g.basis(k,j),
                                                                  g.basis(k,i)*g.basis(m,j));
            for (unsigned r = r0; r < r1; ++r)
                for (unsigned s = s0; s < s1; ++s) {
                    const auto entry = AffineHex::upper_index(dim*r+m, dim*s+k, dim*extra);
                    value += departure_weight(g,anchors,r,i) * g.correction(entry) * departure_weight(g,anchors,s,j);
                }
            pair.stress(m,k) = value;
        }
    return pair;
}

// В специализации гексаэдра размеры циклов известны при компиляции.
AERO_HOST_DEVICE inline PairMetric AffineHex::metric(unsigned i, unsigned j, double heat) const {
    return affine_pair(*this, 3, 8, i, j, heat);
}

// За последним скалярным весом формы хранится смещение компактных коэффициентов.
// Само поле весов остаётся доступным диффузии без чтения матриц напряжений.
AERO_HOST_DEVICE inline PairMetric GradientStencil::metric(unsigned dim, const CellView& cell,
                                                           unsigned i, unsigned j) const {
    const auto end = cell.first_pair + cell.count*(cell.count-1)/2;
    const auto start = static_cast<MeshIndex>(pair_heat[end]);
    const AffineView g{coefficients + start, dim, cell.count};
    return affine_pair(g, dim, cell.count, i, j, heat(cell,i,j));
}

// Строит одну компактную форму из локальных интегралов элемента.
AffineHex make_affine_hex(const Element&, const Cell&, const MeanGradient&, const PairMetric*, unsigned dim = 3);
// Записывает только активные компоненты одной формы смешанной сетки.
void pack_affine(const AffineHex&, unsigned dim, unsigned count, double* output);
}
}
