#pragma once
#include "step.h"

namespace aero {
namespace sponge {
// Стационарный источник в базисе решателя. В обычном steady и Frozen
// Rotor сетка и эталон неизменны. Число компонент задаёт размерность сетки.
struct SteadySource {
    Rows rows; // Локальные строки профиля и эталона на действующем исполнителе.

    // Добавляет к балансу узла i объёма volume выходящий источник газа
    // ширины width по текущей строке u. Для пространственного критерия scale учитывает оба
    // слагаемых разности, в том числе вблизи равновесия.
    AERO_HOST_DEVICE void add_balance(MeshIndex i,double volume,unsigned width,const double* u,
                                     double* balance,double* scale) const {
        const auto j=rows.index(i);
        if (j==rows.count) return;
        const auto& field=rows.stage.field;
        const auto* ref=field.row(j,i,width);
        const double weight=volume*field.rates[j];
        for (unsigned k=0;k<width;++k) {
            balance[k]+=weight*(u[k]-ref[k]);
            if (scale) scale[k]+=weight*(::fabs(u[k])+::fabs(ref[k]));
        }
    }

    // Вносит производную того же источника в уравнения [first,first+n)
    // узла i. Временная масса добавляется отдельно, поэтому при смене
    // локального шага и на грубой сетке этот вклад остаётся в матрице.
    AERO_HOST_DEVICE void add_diagonal(MeshIndex i,double volume,unsigned width,unsigned first,
                                      unsigned n,double* block) const {
        const auto j=rows.index(i);
        if (j==rows.count) return;
        const double weight=volume*rows.stage.field.rates[j];
        for (unsigned k=0;k<n;++k) block[k*width+first+k]+=weight;
    }
};
}
}
