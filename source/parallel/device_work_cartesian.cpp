#define AERO_BUILD_DEVICE_WORK
#define AERO_INSTANTIATE_CARTESIAN
#include "device_execution.h"
#include "device_faces.h"
namespace aero { namespace device_work { namespace face_kernels {
template void cartesian_fluxes<true, Execution>(const Execution&, const FaceBatch&, Index*, const FaceBatch*);
template void cartesian_fluxes<false, Execution>(const Execution&, const FaceBatch&, Index*, const FaceBatch*);
} } }
