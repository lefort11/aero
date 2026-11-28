#define AERO_BUILD_DEVICE_WORK
#define AERO_INSTANTIATE_UNPACKED
#include "device_execution.h"
#include "device_faces.h"
namespace aero { namespace device_work { namespace face_kernels {
template void compute_unpacked_fluxes<Execution>(const Execution&, FaceBatch, Index*);
} } }
