#pragma once
#include "newton_vectors.h"

namespace aero {
namespace implicit {
// Пробная подстановка на цельной сетке. Балансы выбранных граней
// уже собраны по одному исходному полю. Вязкие строки относятся к принятому слою.
struct LocalGasPrediction {
    NewtonUpdate gas;       // Поля Ньютона, связность граней и временная диагональ.
    double threshold;       // Минимальная исходная невязка узла для дополнительной подстановки.
    const residual_detail::Index* bad; // Номер недопустимой грани в формате ядра потоков.

    // По интегральному балансу начала шага выбирает узлы для уточнения.
    AERO_HOST_DEVICE static bool active(const double* rhs,MeshIndex node,unsigned width,double limit) {
        for (unsigned c=0; c<width; ++c) if (::fabs(rhs[width*node+c])>limit) return true;
        return false;
    }
    // Обновляет узел по проверенным конвективным потокам пробы и прежним
    // вязким напряжениям. Полную нелинейную невязку измеряет вызывающий решатель.
    AERO_HOST_DEVICE void operator()(MeshIndex node) const {
        const unsigned width = gas.grid.components();
        if (*bad!=~residual_detail::Index(0) || !active(gas.rhs,node,width,threshold)) return;
        double balance[5]{};
        if (!residual_detail::assemble_node_residual(gas.grid,node,gas.flux,balance)) return;
        gas.add_absorption(node,balance);
        const auto& options=gas.grid.options;
        if (options.turkel_min_mach) {
            turkel::TimeBlock time;
            if (!time.prepare(gas.grid.dim,gas.start+width*node,options.gamma,options.turkel_min_mach,false)) return;
            time.apply(balance);
        }
        const double factor=gas.local_steps.at(node,gas.dt)/gas.volumes[node];
        for (unsigned c=0; c<width; ++c) gas.state[width*node+c]=gas.start[width*node+c]-factor*balance[c];
        gas.grid.options.wall_state(node,gas.grid.dim).impose(gas.grid.dim,gas.state+width*node);
        residual_detail::decode_nodal_gas(gas.grid.dim,gas.state,gas.grid.options.gamma,node,gas.grid.packed.gas);
    }
};
}
}
