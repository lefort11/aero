// Kokkos launches the same numerical operators on CUDA and HIP.
#define AERO_BUILD_DEVICE_WORK
#include <Kokkos_Core.hpp>
#include "device_work.h"
#include "device_execution.h"
#ifdef AERO_HAS_TURBULENCE
#include "../turbulence/step_execution.h"
#endif
#ifdef AERO_HAS_VISCOSITY
#include "../viscosity/jacobian.h"
#include "../viscosity/row_execution.h"
#endif

namespace aero {
namespace device_work {
#ifdef AERO_HAS_VISCOSITY
// Передаёт вязкие столбцы общему сборщику в потоке активного устройства.
const char* aero_device_viscous_matrix(int device, const viscosity::Jacobian& matrix, const double* state) {
    return on_device(nullptr, [&](const Execution& exec) {
        viscosity::assemble_jacobian(matrix,state,viscosity::execution::MatrixAssembly<Execution>{exec});
    }, device);
}
#endif
#ifdef AERO_HAS_VISCOSITY
#ifdef AERO_HAS_TURBULENCE
// Вызывает общий оператор конвекции с адресами активной карты.
const char* aero_device_sa_convection(const turbulence::SaEdgeConvection& edges,MeshIndex count,
                                      const void* tiles,unsigned order) {
    return on_device(nullptr,[&](const Execution& exec){ turbulence::execution::convection(exec,edges,count,tiles,order); });
}
// Запускает те же строки скалярной матрицы, что и на CPU.
const char* aero_device_scalar_rows(const turbulence::ScalarOperation& row,MeshIndex count) {
    return on_device(nullptr,[&](const Execution& exec){for_indices(exec,"Aero: implicit SA rows",count,row);});
}
// Ставит общий шаг SA в очередь устройства.
const char* aero_device_sa_step(const turbulence::Step& step,turbulence::Operation op) {
    return on_device(nullptr,[&](const Execution& exec){ turbulence::execution::apply_step(exec,step,op); });
}
// Возвращает на хост скаляр общей редукции SA.
const char* aero_device_sa_norm(const turbulence::Step& step,turbulence::Norm mode,bool refresh,double* result) {
    return on_device(nullptr,[&](const Execution& exec){ *result=turbulence::execution::measure_norm(exec,step,mode,refresh); });
}
#endif
// Подготавливает объёмные множители тетраэдрального разбиения на GPU.
const char* aero_device_prepare_tetra_volumes(const viscosity::Operator& input) {
    return on_device(nullptr,[&](const Execution& exec){coordinate_aes::prepare_volumes(exec,input.tetra);});
}
// Запускает требуемые фазы вязкого оператора AES на GPU.
const char* aero_device_viscosity(const viscosity::Operator& input, const double* state, const EulerState* cached,viscosity::Evaluation phase) {
    return on_device(nullptr,[&](const Execution& exec) {
        viscosity::execution::evaluate(exec,input,state,cached,phase,input.needs_gas(phase));
    });
}
#endif
}
}
