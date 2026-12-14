#include "affine_hex.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace aero {
namespace viscosity {
namespace {
// Определитель трёх рёбер равен ориентированному шестикратному объёму тетраэдра.
double determinant(const Coordinate &a, const Coordinate &b, const Coordinate &c) {
    return dot3(a,cross3(b,c));
}
// Для опор выбираем симплекс максимальной меры. Перебор идёт в том же
// лексикографическом порядке, что и у исходной трёхмерной специализации.
void choose_nodes(const Element& cell, unsigned dim, AffineHex& g) {
    double largest = 0.;
    const auto anchors = dim + 1;
    unsigned ids[] = {0, 1, 2, 3};
    for (;;) {
        const auto origin = cell.position[ids[0]];
        const auto a = cell.position[ids[1]] - origin;
        const auto b = dim >= 2 ? cell.position[ids[2]] - origin : Coordinate{};
        const double measure = std::abs(dim == 1 ? a[0] : dim == 2 ? a[0]*b[1] - a[1]*b[0] :
                                        determinant(a, b, cell.position[ids[3]] - origin));
        if (measure > largest) {
            largest = measure;
            for (unsigned i = 0; i < anchors; ++i) g.node[i] = static_cast<unsigned char>(ids[i]);
        }
        unsigned next = anchors;
        while (next && ids[next-1] == cell.count - anchors + next - 1) --next;
        if (!next) break;
        ++ids[next-1];
        for (unsigned i = next; i < anchors; ++i) ids[i] = ids[i-1]+1;
    }
    if (!(largest > 0.)) throw std::runtime_error("Singular affine AES geometry");
    unsigned next = anchors;
    for (unsigned i = 0; i < cell.count; ++i)
        if (std::find(g.node, g.node + anchors, i) == g.node + anchors)
            g.node[next++] = static_cast<unsigned char>(i);
}

// Для треугольника, отрезка и тетраэдра нет добавочных вершин.
// Для четырёхугольника используем те же определители в плоскости XY.
void prepare_interpolation(const Element& e, unsigned dim, AffineHex& g) {
    if (e.count == dim + 1) return;
    const auto origin = e.position[g.node[0]];
    const auto a = e.position[g.node[1]] - origin, b = e.position[g.node[2]] - origin;
    const auto c = dim == 3 ? e.position[g.node[3]] - origin : Coordinate{0., 0., 1.};
    const double volume = determinant(a,b,c);
    for (unsigned r = 0; r < e.count-dim-1; ++r) {
        const auto x = e.position[g.node[dim+1+r]] - origin;
        double* w = g.interpolation.row(r);
        w[1] = determinant(x,b,c) / volume;
        w[2] = determinant(a,x,c) / volume;
        if (dim == 3) w[3] = determinant(a,b,x) / volume;
        w[0] = 1. - w[1] - w[2] - w[3];
    }
}
// Диагональный блок определяется нулевой суммой строки локального оператора.
PairMetric block(const Cell &c, const PairMetric* table, unsigned i, unsigned j) {
    PairMetric result{};
    for (unsigned k = 0; k < c.count; ++k)
        if (k != i && (i == j || k == j)) {
            const auto &pair = table[c.pair_index(i, k)];
            const double sign = i == j ? -1. : 1.;
            result.heat += sign * pair.heat;
            for (unsigned m = 0; m < 3; ++m)
                for (unsigned d = 0; d < 3; ++d)
                    result.stress(m, d) += sign * (i > k ? pair.stress(d, m) : pair.stress(m, d));
        }
    return result;
}
}
// Проекция исходных пар на добавочные вершины сохраняет усреднение по всем симплексам.
AffineHex make_affine_hex(const Element& e, const Cell& c, const MeanGradient& mean,
                          const PairMetric* table, unsigned dim) {
    AffineHex g{};
    choose_nodes(e, dim, g);
    prepare_interpolation(e, dim, g);
    g.volume = mean.volume;
    for (unsigned i = 0; i < e.count; ++i) {
        g.ordered[g.node[i]] = static_cast<unsigned char>(i);
        for (unsigned d = 0; d < dim; ++d)
            g.basis(d,i) = mean.basis[g.node[i]][d];
    }
    const unsigned extra = e.count - dim - 1;
    for (unsigned r = 0; r < extra; ++r)
        for (unsigned s = r; s < extra; ++s) {
            const unsigned i = g.node[dim+1+r], j = g.node[dim+1+s];
            const auto pair = block(c, table, i, j);
            const auto& a = mean.basis[i];
            const auto& b = mean.basis[j];
            const double trace = a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
            for (unsigned m = 0; m < dim; ++m)
                for (unsigned d = 0; d < dim; ++d) {
                    if (r == s && m > d) continue;
                    const double average = PairMetric::stress_entry(m,d,trace,a[m]*b[d],a[d]*b[m]);
                    const auto index = AffineHex::upper_index(dim*r+m, dim*s+d, dim*extra);
                    g.stress[index] = pair.stress(m,d) - mean.volume * average;
                }
        }
    return g;
}

// Коэффициенты записываются без изменения точности. Число слов задаёт AffineView::words.
void pack_affine(const AffineHex& g, unsigned dim, unsigned count, double* output) {
    unsigned permutation = 0;
    for (unsigned i = 0; i < count; ++i) permutation |= unsigned(g.ordered[i]) << (3*i);
    *output++ = permutation;
    *output++ = g.volume;
    for (unsigned d = 0; d < dim; ++d)
        for (unsigned i = 0; i < count; ++i) *output++ = g.basis(d,i);
    const unsigned extra = count - dim - 1;
    for (unsigned r = 0; r < extra; ++r)
        for (unsigned i = 0; i <= dim; ++i) *output++ = g.interpolation(r,i);
    const auto width = dim * extra;
    std::copy_n(g.stress, width*(width+1)/2, output);
}
}
}
