// Kokkos launches the same numerical operators on CUDA and HIP.
#define AERO_BUILD_DEVICE_WORK
#include <Kokkos_Core.hpp>
#include "device_work.h"
#include "../implicit/prediction_execution.h"
#include "device_execution.h"
#include "../residual/face_execution.h"

namespace aero {
namespace device_work {
namespace {
using namespace residual_detail;
}
// Запускает локальную подстановку на выбранной карте с постоянным описанием граней.
const char* aero_device_local_gas_prediction(int device, MeshIndex rows,const implicit::NewtonUpdate& gas,
                                             EulerFluxResult* flux,const FaceBatch* stored,const double* initial,double threshold) {
    return on_device(nullptr,[&](const Execution& exec) {
        implicit::predict_local_gas(exec,rows,gas,flux,stored,initial,threshold);
    },device);
}
// Подготавливает единичные нормали площадок в базисе решателя.
const char* aero_device_normals(const Geometry& geometry) {
    const Geometry g = geometry;
    return on_device(nullptr, [&](const Execution& exec) {
        for_indices(exec, "Aero: face normals", g.edges, KOKKOS_LAMBDA(Index i) {
            euler_unit_direction(g.dim, g.surfaces[i].area, g.packed.normals[i].axis);
        });
    });
}
// Запускает общий пакет потоков в потоке устройства вызывающей стороны.
const char* aero_device_faces(const FaceBatch& batch, Index* bad, void* stream, const FaceBatch* stored) {
    return on_device(stream, [&](const Execution& exec) { compute_flux_batch(exec,batch,bad,stored); });
}
// Собирает узловые невязки в том же потоке, что и потоки площадок.
const char* aero_device_gather(const Geometry& g, const EulerFluxResult* flux, double* residual,
                               Index* bad, void* stream) {
    return on_device(stream, [&](const Execution& exec) { gather_flux_batch(exec,g,flux,residual,bad); });
}
}
}
