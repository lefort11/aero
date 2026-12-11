#pragma once
#include "../parallel/device_faces.h"
#include "flux_dispatch.h"

namespace aero {
namespace residual_detail {
using row_loop::for_indices;
namespace face_kernels = device_work::face_kernels;
// Для подготовки газа ядру нужны только адреса узловых данных и параметры среды.
struct DecodeNodalGas {
    unsigned dimension; // Размерность консервативного состояния.
    double gamma;       // Отношение теплоёмкостей газа.
    const double* state;// Входные консервативные переменные текущей стадии.
    EulerState* gas;    // Место для подготовленных физических величин узла.
    // Записывает газ одного узла в уже выделенный массив.
    KOKKOS_INLINE_FUNCTION void operator()(Index node) const {
        decode_nodal_gas(dimension,state,gamma,node,gas);
    }
};
// Выбирает ядро один раз на пакет.
// Номер отказа записывается по адресу исполнителя. MPI-диагностику формирует вызывающая сторона.
template<class Space>
void compute_flux_batch(const Space& exec, const FaceBatch& input, Index* bad) {
    FaceBatch batch = input;
    const auto& packed = batch.geometry.packed;
    dispatch_face_fluxes(batch, [&] {
        // Ядру нужны только поля узлов. Передаём адреса и два параметра газа,
        // чтобы nvcc не включал в параметры ядра всю геометрию рёбер.
        const unsigned gas_dimension = batch.geometry.dim;
        const double gamma = batch.geometry.options.gamma;
        const double* state = batch.state;
        EulerState* gas = packed.gas;
        for_indices(exec,"Aero: nodal gas",packed.state_nodes,DecodeNodalGas{gas_dimension,gamma,state,gas});
    }, [&] {
        face_kernels::compute_linear_fluxes(exec,batch,bad);
    }, [&] {
        for_indices(exec,"Aero: split flux",batch.count,
                    face_kernels::FluxRow<false,face_kernels::FaceVisit::Split>{batch,bad});
    }, [&] {
        face_kernels::compute_fluxes(exec, batch, bad);
    });
}

// За один обход собирает все компоненты узловой невязки из уже вычисленных потоков.
template<class Space>
void gather_flux_batch(const Space& exec, const Geometry& g, const EulerFluxResult* flux, double* residual, Index* bad) {
    for_indices(exec, "Aero: node residuals", g.nodes, KOKKOS_LAMBDA(Index i) {
        if (!assemble_node_residual(g, i, flux, g.node_row(residual, i)))
            Kokkos::atomic_fetch_min(bad, g.faces+i);
    });
}
}
}
