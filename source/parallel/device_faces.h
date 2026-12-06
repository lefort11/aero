#pragma once
#include "row_loop.h"
#include "../residual/residual_detail.h"

namespace aero {
namespace device_work {
namespace face_kernels {
using namespace residual_detail;
using row_loop::for_indices;

// На цельной сетке границы и внутренние рёбра образуют два непрерывных диапазона.
// Раздел MPI и локальная подстановка передают список выбранных площадок.
template<class Space>
void compute_fluxes(const Space& exec, FaceBatch batch, Index* bad) {
    if (!batch.indices && batch.count == batch.geometry.faces) {
        const Index edges = batch.geometry.edges;
        for_indices(exec, "Aero: interior edges", edges, KOKKOS_LAMBDA(Index face) {
            if (!batch.compute_edge(face)) Kokkos::atomic_fetch_min(bad, face);
        });
        for_indices(exec, "Aero: boundary faces", batch.count - edges, KOKKOS_LAMBDA(Index i) {
            const Index face = edges + i;
            if (!batch.compute_boundary(face)) Kokkos::atomic_fetch_min(bad, face);
        });
        return;
    }
    for_indices(exec, "Aero: selected faces", batch.count, KOKKOS_LAMBDA(Index k) {
        const Index face = batch.face(k);
        if (!batch.compute_face(face)) Kokkos::atomic_fetch_min(bad, face);
    });
}

template<class Space>
void compute_linear_fluxes(const Space& exec, FaceBatch batch, Index* bad) {
    for_indices(exec, "Aero: linear Euler fluxes", batch.count, KOKKOS_LAMBDA(Index k) {
        const Index face = batch.face(k);
        if (!batch.compute_linear(face)) Kokkos::atomic_fetch_min(bad, face);
    });
}
}
}
}
