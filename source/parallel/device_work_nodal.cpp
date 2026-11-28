#define AERO_BUILD_DEVICE_WORK
#define AERO_INSTANTIATE_OTHER_FACES
#include "device_execution.h"
#include "device_faces.h"
namespace aero { namespace device_work { namespace face_kernels {
template void other_faces<false,true,0,1,false,0,Execution>(const Execution&, FaceBatch, Index*);
template void other_faces<false,true,0,2,false,0,Execution>(const Execution&, FaceBatch, Index*);
template void other_faces<false,true,0,3,false,0,Execution>(const Execution&, FaceBatch, Index*);
template void other_faces<true,true,0,0,false,0,Execution>(const Execution&, FaceBatch, Index*);
template void other_faces<false,true,0,0,false,0,Execution>(const Execution&, FaceBatch, Index*);
} } }
