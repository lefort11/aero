#define AERO_BUILD_DEVICE_WORK
#define AERO_INSTANTIATE_OTHER_FACES
#include "device_execution.h"
#include "device_faces.h"
namespace aero { namespace device_work { namespace face_kernels {
template void other_faces<true,false,4,0,true,0,Execution>(const Execution&, FaceBatch, Index*);
template void other_faces<true,false,4,0,false,0,Execution>(const Execution&, FaceBatch, Index*);
template void other_faces<false,false,5,0,true,0,Execution>(const Execution&, FaceBatch, Index*);
template void other_faces<false,false,5,0,false,0,Execution>(const Execution&, FaceBatch, Index*);
} } }
