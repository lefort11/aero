# Настройки сборки Aero. Для локальных изменений скопируйте этот файл
# в cmake/Machine.local.cmake. Значения из -D и пресетов имеют приоритет.
# Флаги и архитектуры в списках разделяйте точкой с запятой.

aero_default(AERO_BACKEND CPU)               # CPU, CUDA, HIP
aero_default(AERO_BUILD_TYPE Release)        # Release, Debug
aero_default(AERO_MPI AUTO)                  # AUTO, ON, OFF, MSMPI, OPENMPI, INTELMPI
aero_default(AERO_MPI_ROOT "")               # Каталог MPI, содержащий bin и include
aero_default(AERO_MPI_COMPILER "")           # Полный путь к mpicxx или mpiicpx
aero_default(AERO_MPIEXEC "")                # Полный путь к mpiexec или mpirun
aero_default(AERO_OPENMP ON)
if(CMAKE_HOST_APPLE)
    aero_default(AERO_STATIC OFF)
else()
    aero_default(AERO_STATIC ON)
endif()
aero_default(AERO_MIXED_LINEAR ON)
aero_default(AERO_CGNS ON)                   # OFF отключает поддержку CGNS в конвертере
aero_default(AERO_CGNS_PREFIX "")            # Пусто — собрать CGNS и HDF5 из third_party
aero_default(AERO_KOKKOS_PREFIX "")          # Готовая установка Kokkos для CPU
aero_default(AERO_DEVICE_LIBRARY "")         # Готовая библиотека Kokkos для GPU
aero_default(BUILD_TESTING ON)
aero_default(AERO_TEST_GPU_DEVICES "")       # Две карты для расширенных проверок, например "0,1"

# Изменение компиляторов требует новой конфигурации с cmake --fresh.
if(DEFINED ENV{MSYS2_ROOT})
    file(TO_CMAKE_PATH "$ENV{MSYS2_ROOT}" msys_default)
else()
    set(msys_default "C:/msys64")
endif()
aero_default(AERO_MSYS_ROOT "${msys_default}")
aero_default(AERO_CC "")                     # Пустое значение использует CC или системный C
aero_default(AERO_CXX "")                    # CXX или системный C++
aero_default(AERO_GPU_COMPILER "")           # clang++, nvcc или hipcc
aero_default(AERO_CUDA_HOST_COMPILER "")     # Linux, только для nvcc. Пусто — автоматический выбор
aero_default(AERO_CUDA_ROOT "")              # CUDA Toolkit, в Windows по умолчанию CUDA 12
aero_default(AERO_CUDA_ARCHITECTURES AUTO)  # AUTO, "86" или список, например "86;89"
aero_default(AERO_HIP_ARCH AUTO)            # AUTO, "gfx90a" или список, например "gfx906;gfx90a"

# Оптимизация CPU в Release. С AERO_NATIVE=OFF сборку можно перенести на другой CPU.
aero_default(AERO_NATIVE ON)
aero_default(AERO_LTO AUTO)                  # AUTO, ON, OFF
aero_default(AERO_MINGW_LTO_FLAGS "-flto-partition=none")
aero_default(AERO_RELEASE_FLAGS "-O3")
if(CMAKE_HOST_APPLE)
    aero_default(AERO_NATIVE_FLAGS "-mcpu=native;-ffp-contract=on")
else()
    aero_default(AERO_NATIVE_FLAGS "-march=native;-ffp-contract=on")
endif()
aero_default(AERO_DEBUG_FLAGS "-O0;-g")
aero_default(AERO_DEBUG_CXX_FLAGS "-D_GLIBCXX_DEBUG;-D_GLIBCXX_ASSERTIONS")
aero_default(AERO_WARNINGS "-pedantic-errors;-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow")
aero_default(AERO_RESIDUAL_FLAGS "-fno-math-errno")
aero_default(AERO_CXX_FLAGS "")              # Дополнительные флаги C++ во всех сборках
aero_default(AERO_LINK_FLAGS "")

# Оптимизация ядер устройства. У GPU свой набор флагов, независимый от GCC.
aero_default(AERO_GPU_FLAGS "-O3")
aero_default(AERO_GPU_DEBUG_FLAGS "-O0;-g")
aero_default(AERO_NVCC_DEBUG_FLAGS "-G")
aero_default(AERO_CLANG_CUDA_FLAGS "-ffp-contract=fast")
aero_default(AERO_NVCC_FLAGS "--fmad=true;--extended-lambda;--expt-relaxed-constexpr")
aero_default(AERO_NVCC_FACES_FLAGS "--split-compile=0") # Для самого тяжёлого файла device_work_faces.cpp
aero_default(AERO_HIP_FLAGS "")
