#pragma once

namespace aero {
// Метка принадлежит текущему потоку ОС. Фоновая запись использует собственную
// команду OpenMP, пока основной поток запускает ядра Kokkos или CUDA.
inline bool& in_output_worker() {
    static thread_local bool worker = false;
    return worker;
}
}
