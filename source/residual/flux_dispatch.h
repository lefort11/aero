#pragma once
#include "split_flux.h"

namespace aero {
namespace residual_detail {
// Решение о подготовке газа и физическом режиме принимается один раз на пакет.
// Обходы CPU и специализированные запуски GPU остаются у вызывающего исполнителя.
template<class Gas, class Linear, class Split, class Reconstructed>
inline void dispatch_face_fluxes(const FaceBatch& batch, const Gas& gas, const Linear& linear,
                                 const Split& split, const Reconstructed& reconstructed) {
    if (batch.needs_gas_update()) gas();
    if (batch.geometry.options.background.active()) linear();
    else if (uses_split_flux(batch.geometry)) split();
    else reconstructed();
}

}
}
