#ifndef AERO_IMPLICIT_BLOCK_JACOBI_DETAIL_H
#define AERO_IMPLICIT_BLOCK_JACOBI_DETAIL_H
#include "../mesh/mesh_index.h"
#include "../parallel/kernel_math.h"
#include <limits>

namespace aero {
namespace implicit {
// Вид рабочих массивов, одинаковый в цикле CPU и в ядре Kokkos на GPU.
struct JacobiBlocks {
    MeshIndex nodes;        // Число собственных узлов процесса.
    unsigned width;         // Размер блока: одно уравнение переноса или компоненты газа.
    double* factors;        // Нижний и верхний треугольники LU хранятся в одном плотном блоке.
    unsigned char* pivots;  // С какой строкой поменяли местами строку k на шаге исключения k.
    const double* diagonal; // В экономном режиме диагональ принадлежит матрице до следующей сборки.
    const MeshIndex* rows;  // Начало строки CSR или nullptr, если блоки диагонали лежат подряд.

    // Находит диагональ и в обычной блочной CSR, и при раздельном хранении соседей.
    AERO_HOST_DEVICE const double* diagonal_block(MeshIndex node, const double* values,
                                                const MeshIndex* starts) const {
        return values + (starts ? starts[node] : node) * width * width;
    }

    // Разлагает один диагональный блок с частичным выбором главного элемента.
    // Слева от диагонали записываем множители L, на диагонали и справа — U.
    AERO_HOST_DEVICE bool factor_block(const double* source, double* lu, unsigned char* swaps) const {
        for (unsigned i = 0; i < width * width; ++i) {
            const double value = source[i];
            if (!(::fabs(value) <= max_finite_double))
                return false;
            lu[i] = value;
        }
        for (unsigned k = 0; k < width; ++k) {
            // Ведущая строка выбирается среди ещё не обработанных. Нулевая
            // диагональ исходного блока вполне допустима, если ниже есть ненулевой элемент.
            unsigned pivot = k;
            for (unsigned row = k + 1; row < width; ++row)
                if (::fabs(lu[row * width + k]) > ::fabs(lu[pivot * width + k]))
                    pivot = row;
            if (lu[pivot * width + k] == 0)
                return false;
            swaps[k] = static_cast<unsigned char>(pivot);
            if (pivot != k) {
                // Меняем и уже сохранённую часть L, иначе разложение переставленного блока неверно.
                for (unsigned col = 0; col < width; ++col) {
                    const double tmp = lu[k * width + col];
                    lu[k * width + col] = lu[pivot * width + col];
                    lu[pivot * width + col] = tmp;
                }
            }
            for (unsigned row = k + 1; row < width; ++row) {
                double* below = lu + row * width;
                below[k] /= lu[k * width + k];
                for (unsigned col = k + 1; col < width; ++col) {
                    below[col] -= below[k] * lu[k * width + col];
                    if (!(::fabs(below[col]) <= max_finite_double))
                        return false;
                }
            }
        }
        return true;
    }

    // При подготовке проверяем каждый блок, чтобы сразу сообщить номер вырожденного узла.
    // В обычном режиме разложение сохраняется. В экономном его строит поток при подстановке.
    AERO_HOST_DEVICE bool factor_node(MeshIndex node, const double* values, const MeshIndex* starts) const {
        const double* source = diagonal_block(node, values, starts);
        if (factors)
            return factor_block(source, factors + node*width*width, pivots + node*width);
        double lu[25];
        unsigned char swaps[5];
        return factor_block(source, lu, swaps);
    }

    // Применяет две треугольные подстановки одного узла. Другие узлы
    // решают свои системы независимо, поэтому обмен через MPI здесь не нужен.
    AERO_HOST_DEVICE void solve_node(MeshIndex node, const double* residual, double* correction) const {
        solve_block(node, residual + node*width, correction + node*width);
    }
    // Решает систему для одной строки, в том числе с правой частью прямого или обратного прохода.
    AERO_HOST_DEVICE void solve_block(MeshIndex node, const double* rhs, double* answer) const {
        if (factors) {
            solve_factored(factors + node*width*width, pivots + node*width, rhs, answer);
            return;
        }
        // Матрица неизменна между prepare и подстановкой. Порядок выбора строк и
        // арифметика LU те же, но рабочий блок живёт только до конца обработки узла.
        double lu[25];
        unsigned char swaps[5];
        if (!factor_block(diagonal_block(node, diagonal, rows), lu, swaps)) {
            // Неполное разложение не задаёт поправку. Нечисловое значение
            // передаёт отказ в проверку конечности линейной невязки на CPU и GPU.
            for (unsigned row = 0; row < width; ++row)
                answer[row] = std::numeric_limits<double>::quiet_NaN();
            return;
        }
        solve_factored(lu, swaps, rhs, answer);
    }

    // Решает малую систему по уже разложенному диагональному блоку.
    AERO_HOST_DEVICE void solve_factored(const double* lu, const unsigned char* swaps,
                                         const double* rhs, double* answer) const {
        double x[5];
        for (unsigned row = 0; row < width; ++row)
            x[row] = rhs[row];
        // Применяем к правой части те же перестановки, что и к матрице.
        for (unsigned k = 0; k < width; ++k) {
            const double tmp = x[k];
            x[k] = x[swaps[k]];
            x[swaps[k]] = tmp;
        }
        // Прямой ход L y = P r. Единицы на диагонали L в памяти не храним.
        for (unsigned row = 1; row < width; ++row)
            for (unsigned col = 0; col < row; ++col)
                x[row] -= lu[row * width + col] * x[col];
        // Обратный ход U z = y. Справа от диагонали все компоненты z уже известны.
        for (unsigned end = width; end > 0; --end) {
            const unsigned row = end - 1;
            for (unsigned col = row + 1; col < width; ++col)
                x[row] -= lu[row * width + col] * x[col];
            x[row] /= lu[row * width + row];
            answer[row] = x[row];
        }
    }
};
}
}
#endif
