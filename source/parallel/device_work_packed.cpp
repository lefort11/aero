#define AERO_BUILD_DEVICE_WORK
#define AERO_INSTANTIATE_PACKED
#include "device_execution.h"
#include "device_faces.h"
namespace aero { namespace device_work { namespace face_kernels {
template void compute_packed_fluxes<Execution>(const Execution&, FaceBatch, Index*, const FaceBatch*);
} } }
