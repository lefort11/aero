#ifndef AERO_PARALLEL_BACKEND_H
#define AERO_PARALLEL_BACKEND_H
namespace aero {
// Имя исполнителя в параметрах запуска и его отображаемая метка в журнале и ошибках драйвера.
#ifdef AERO_WITH_HIP
constexpr const char* gpu_backend_name = "hip";
constexpr const char* gpu_backend_label = "HIP";
#else
constexpr const char* gpu_backend_name = "cuda";
constexpr const char* gpu_backend_label = "CUDA";
#endif
}
#endif
