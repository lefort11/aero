#pragma once
#include "inlets.h"
#include "../../parallel/kokkos_host.h"
#include "../../parallel/row_loop.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../../parallel/device_api.h"
#endif

namespace aero {
namespace sem {
// Выбирает исполнителя на уровне секции. Внутренний цикл площадок и все формулы общие.
inline void apply(Inlets& inlets, double time, ProfileState* host, void* stream = nullptr) {
    // Для CPU берём таблицу хоста, для GPU — привязанные при раскладке адреса.
    inlets.visit(time,host,[&](const Update& work, MeshIndex count, bool device) {
#ifdef AERO_WITH_KOKKOS_GPU
        if (device) {
            device_work::check(device_work::aero_device_sem(work,count,stream));
            return;
        }
#else
        (void)device;
        (void)stream;
#endif
        host_parallel::ensure_runtime();
        row_loop::for_indices(host_parallel::Execution(),"Aero: synthetic inlet",count,work);
    });
}
}
}
