# Сборка Aero с CMake

При одновременных сборках можно выбрать собственный каталог копий программ через `-DAERO_PROGRAM_DIRECTORY=build/local-bin`. По умолчанию программы копируются в `bin` проекта. CTest по-прежнему запускает программы из папки выбранной сборки. При сборке вне дерева проекта создайте каталог `build` в корне исходников для временных файлов тестов.

Цель `aero_solver` включает [multigrid](../source/multigrid/README.md) и заголовки [turkel](../source/turkel/README.md). Цель `aero_runtime` включает [viscosity](../source/viscosity/README.md), [turbulence](../source/turbulence/README.md) и [sponge](../source/sponge/README.md). Все пять каталогов обязательны и при `BUILD_TESTING=OFF`. Для расчёта выберите режимы в [main.txt](../templates/main.txt) и [implicit.txt](../templates/implicit.txt).

При `BUILD_TESTING=ON` для этих модулей доступны цели `implicit-test`, `steady-multigrid-qa`, `turkel-test`, `turkel-qa`, `viscosity-test`, `viscosity-qa`, `turbulence-test`, `turbulence-qa` и `sponge-test`.

Опция `AERO_ENABLE_ROTATION` по умолчанию включена. При наличии `source/rotation/settings.h` сборка добавляет геометрию движения, общий признак `AERO_HAS_ROTATION` для CPU и GPU и тест `rotation`. Сборка с `-DAERO_ENABLE_ROTATION=OFF` или без каталога модуля сохраняет обычный решатель. [Пример запуска](../source/rotation/README.md). В эту сборку с вращением входит и [вывод по блокам](../source/rotation/sliding_output.cpp). Цель `sliding-flow-qa` собирает `visfield` для сравнения со встроенным экспортом.

Если через `AERO_DEVICE_LIBRARY` подключаете ранее собранную библиотеку GPU, её набор модулей должен совпадать с набором модулей хоста. Вращение добавляет точку входа для потоков ALE и параметры движения в данные стадии.

Для пресетов нужны CMake 3.30 или новее, Git и компиляторы C и C++. [Формат пресетов версии 9](https://cmake.org/cmake/help/latest/manual/cmake-presets.7.html#includes) позволяет выбрать генератор по операционной системе. С CMake 3.25–3.29 доступна [сборка без пресетов](#gnu-make-в-linux).

В Linux все пресеты используют GNU Make и `nproc`. Для CUDA нужен nvcc, для HIP — hipcc и ROCm. В Windows используются MinGW64 из MSYS2 и Ninja из PATH или Visual Studio. Для CUDA в Windows нужны CUDA Toolkit 12 и инструменты Visual C++ x64. CMake распаковывает Clang и LLD из `third_party/mingw-llvm` в `deps/llvm` каталога сборки. Исходники Kokkos 3.2.01 и патчи уже входят в проект.

### CUDA и MinGW в Windows

При конфигурации [CudaMinGW.cmake](CudaMinGW.cmake) берёт инструменты MSVC из `VCToolsInstallDir`. Если переменная пуста, CMake вызывает `vswhere.exe` из установщика Visual Studio и читает версию по умолчанию из `VC/Auxiliary/Build/Microsoft.VCToolsVersion.default.txt`. После смены `VCToolsInstallDir` повторите `cmake --preset windows-cuda-release`.

Для статической линковки CMake копирует три библиотеки x64 в `device` под именами `libLIBCMT.a`, `libOLDNAMES.a` и `libvcruntime.a`. В `device/objects/cuda-headers.json` он задаёт подмену заголовка для Clang, только если `crt/math_functions.hpp` содержит несовместимую с MinGW ветку. Файлы установленных CUDA Toolkit и MSVC остаются без изменений. Для проверки подготовки файлов без компиляции ядер выполните `cmake --build --preset windows-cuda-release --target aero_cuda_headers`.

### Патчи зависимостей

Исходники Kokkos в архиве используют LF. Если в рабочей копии Git заменил окончания строк патча на CRLF, при конфигурации старой версии проекта возможна серия ошибок `patch does not apply`, начиная с `Kokkos_Atomic.hpp:73`. После обновления проекта повторите конфигурацию тем же пресетом, например `cmake --preset windows-cpu-release`. Удалять каталог сборки или менять глобальную настройку `core.autocrlf` не требуется.

Правило в [`.gitattributes`](../.gitattributes) задаёт LF для `third_party/*.patch`. Для уже существующих рабочих копий [CMake](Patches.cmake) подготавливает патчи Kokkos, а в Linux также HDF5 и CGNS, в `deps/patches` внутри каталога сборки. Хеш и команда `git apply` используют одну и ту же копию с LF. Проверку можно запустить из корня проекта командой `cmake -P tests/patches.cmake`.

Тест проверяет хеши после преобразования LF и CRLF, затем применяет патчи к файлам из архивов Kokkos и HDF5. Для HDF5 он также проверяет копирование строк, чтение поля контрольной суммы и сохранение сравнения с вычисленной суммой.

## Сборка для ARM64

Три пресета Release рассчитаны на сборку на целевой платформе. CMake проверяет, что компиляторы C и C++ создают 64-битный код AArch64. На Linux x86-64 можно использовать контейнер `linux/arm64` с эмуляцией. Сам пресет кросс-компилятор не устанавливает.

Во всех трёх пресетах задано `AERO_NATIVE=OFF`. Код CPU собирается с `-O3 -ffp-contract=off`, без привязки к модели процессора. Компилятор сохраняет раздельное округление при умножении и сложении. Явные вызовы `fma` и настройки ядер CUDA сохраняются.

Для CPU в Linux с GCC и OpenMP выполните

```sh
cmake --workflow --preset linux-arm64-cpu-release
ctest --preset linux-arm64-cpu-release
```

Для Linux ARM64 с GPU NVIDIA нужен CUDA Toolkit для вашей платформы. Архитектуру GPU CMake определяет отдельно через `nvidia-smi`. Для запуска тестов GPU нужна доступная карта.

```sh
cmake --workflow --preset linux-arm64-cuda-release
ctest --preset linux-arm64-cuda-release -L GPU
```

Если карта недоступна при сборке, проверьте резервное значение `86` в журнале CMake. Например, для Jetson Orin перед запуском workflow задайте [архитектуру 8.7](https://developer.nvidia.com/cuda/gpus) командой `cmake --preset linux-arm64-cuda-release -DAERO_CUDA_ARCHITECTURES=87`. Настройка сохраняется в каталоге пресета.

На Mac с Apple Silicon нужны инструменты командной строки Xcode, CMake и Python 3 для тестов. Пресет использует Unix Makefiles, задаёт `CMAKE_OSX_ARCHITECTURES=arm64` для программ, HDF5 и CGNS и отключает статическую линковку системных библиотек. Для Apple Clang с OpenMP установите `libomp`. Пример с Homebrew

```sh
brew install cmake libomp
CMAKE_BUILD_PARALLEL_LEVEL="$(sysctl -n hw.logicalcpu)" cmake --workflow --preset macos-arm64-cpu-release
ctest --preset macos-arm64-cpu-release
```

Если `libomp` установлена вне стандартного каталога Homebrew, перед workflow выполните `cmake --preset macos-arm64-cpu-release -DOpenMP_ROOT=/путь/к/libomp`. Для последовательной сборки без OpenMP используйте `cmake --preset macos-arm64-cpu-release -DAERO_OPENMP=OFF`. MPI на обеих системах определяется автоматически. Пресет macOS выполняет расчёты на CPU.

## Настройки конкретной машины

Скопируйте [Machine.cmake](Machine.cmake) в `cmake/Machine.local.cmake`. Git игнорирует локальный файл. Достаточно оставить в нём только изменённые строки. Например, для сборки с CUDA можно задать

```cmake
aero_default(AERO_BACKEND CUDA)
aero_default(AERO_CUDA_ARCHITECTURES AUTO)
aero_default(AERO_MPI AUTO)
aero_default(AERO_OPENMP ON)
aero_default(AERO_NATIVE ON)
aero_default(AERO_LTO AUTO)
```

Из корня проекта выполните

```sh
cmake --workflow --preset machine
ctest --preset machine
```

Пресет `machine` читает из файла и тип сборки, и исполнитель. Компиляторы выбираются по переменным `CC` и `CXX` или по `AERO_CC` и `AERO_CXX`. Для смены компилятора или установки CUDA сначала выполните `cmake --preset machine --fresh`. Обычные изменения опций применятся при следующем запуске workflow. Для отдельного файла вне репозитория используйте `cmake --preset machine -DAERO_MACHINE_FILE=/absolute/path/to/host.cmake`.

Значения `-D` и параметры именованных пресетов имеют приоритет над файлом. Параметр из `-D` сохраняется в каталоге сборки. Например, чтобы вернуть выбор MPI файлу, выполните `cmake --preset machine -UAERO_MPI`.

## Компилятор для CUDA в Linux

При сборке через nvcc CMake сначала проверяет основной компилятор C++ на небольшом CUDA-файле. Если проверка не проходит, CMake ищет другие установленные версии G++ рядом с основным компилятором и в `PATH`. Выбранный путь виден в строке `Aero nvcc host compiler`. Он используется в проверках Kokkos и при компиляции CUDA-файлов. Компиляторы обычного кода C и C++ остаются прежними.

Например, CUDA 12.4 отклоняет GCC 15. Если в системе установлен G++ 13, достаточно повторить `cmake --workflow --preset linux-cuda-release`. Для явного выбора выполните

```sh
cmake --preset linux-cuda-release -DAERO_CUDA_HOST_COMPILER=/usr/bin/g++-13
cmake --workflow --preset linux-cuda-release
```

Для постоянной настройки в `cmake/Machine.local.cmake` используйте `aero_default(AERO_CUDA_HOST_COMPILER "/usr/bin/g++-13")`. Чтобы снять переопределение из командной строки, выполните `cmake --preset linux-cuda-release -UAERO_CUDA_HOST_COMPILER`. При пустом значении также учитываются `CMAKE_CUDA_HOST_COMPILER` и переменная окружения `CUDAHOSTCXX`. Если явно заданный компилятор несовместим, настройка прерывается.

Журнал проверок находится в `CMakeFiles/AeroNvccHost.log` внутри каталога сборки. Если nvcc обнаружил конфликт объявлений `sinpi`, `cospi` или `rsqrt` с glibc, CMake повторяет проверку с исправленными копиями заголовков в `device/cuda-compat`. Системные файлы CUDA остаются без изменений.

### Ubuntu 26.04 с GCC 15

Если установлен только GCC 15, можно использовать [CUDA Toolkit 13.1 из репозитория Ubuntu multiverse](https://packages.ubuntu.com/resolute/amd64/libs/cuda-toolkit-13-1). [CUDA 13.1 поддерживает GCC 15](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-installation-guide-linux/index.html). Проверьте драйвер командой `nvidia-smi` и сверьтесь с [требованиями NVIDIA](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-toolkit-release-notes/index.html).

```sh
sudo apt update
sudo apt install cuda-toolkit-13-1
export PATH="/usr/local/cuda-13.1/bin:$PATH"
nvcc --version
```

Для переключения существующей сборки на новый Toolkit выполните из корня проекта

```sh
cmake --fresh --preset linux-cuda-release -DAERO_CUDA_ROOT=/usr/local/cuda-13.1
cmake --build --preset linux-cuda-release
```

При нескольких версиях CUDA путь можно сохранить в `cmake/Machine.local.cmake` через `aero_default(AERO_CUDA_ROOT "/usr/local/cuda-13.1")`. Для сборки только под GeForce RTX 3080 Ti подходит `aero_default(AERO_CUDA_ARCHITECTURES "86")`.

В Linux строка `Aero CUDA … runtime` при конфигурации показывает библиотеку, выбранную для линковки. Для статической сборки это `libcudart_static.a`, для динамической — `libcudart.so`. Aero сначала ищет её в выбранном Toolkit, даже если в кэше CMake остался путь к системной библиотеке. При ошибке `CUDA version mismatch` проверьте этот путь и повторите конфигурацию с `--fresh` и явным `AERO_CUDA_ROOT`. Для динамической сборки проверьте также `LD_LIBRARY_PATH`.

### Выбор архитектуры и время сборки CUDA

По умолчанию `AERO_CUDA_ARCHITECTURES=AUTO`. При каждой конфигурации CMake запрашивает у `nvidia-smi` вычислительные возможности установленных карт. Для одной RTX 3080 Ti результат равен `86`. Для нескольких GPU каждая архитектура компилируется один раз. В Linux nvcc также сохраняет PTX для старшей архитектуры из списка.

Если сборка выполняется без доступного GPU или без `nvidia-smi`, CMake сообщает о резервном выборе `86` в Linux и `86;89` в Windows. При сборке для другой машины задайте нужный список явно, например `"-DAERO_CUDA_ARCHITECTURES=86;89"`.

Если ранее задавали архитектуру в командной строке или в `Machine.local.cmake`, вернитесь к автоопределению без очистки сборки

```sh
cmake --preset linux-cuda-release -DAERO_CUDA_ARCHITECTURES=AUTO
cmake --workflow --preset linux-cuda-release
```

При сборке CUDA в Linux GNU Make может компилировать статические библиотеки CPU одновременно с ядрами GPU. В Release для `device_work_faces.cpp` в CUDA 12.4 и новее CMake проверяет `--split-compile=0` на небольшом ядре. Этот флаг разрешает оптимизатору nvcc использовать все ядра процессора внутри одного задания Make. Если не хватает памяти, ограничьте число потоков, например `aero_default(AERO_NVCC_FACES_FLAGS "--split-compile=4")`. Пустая строка отключает этот флаг.

Если `llc` отвергает `-split-compile=0`, CMake повторяет проверку без этого параметра. При успехе остальные флаги сохраняются. Результаты проверок записываются в `CMakeFiles/AeroNvccFaces.log` каталога сборки. После обновления проекта достаточно повторить `cmake --workflow --preset linux-cuda-release-programs`.

### Архитектуры AMD для HIP

В Linux `AERO_HIP_ARCH=AUTO` включает опрос ROCm при каждой конфигурации. CMake по очереди проверяет `rocm_agent_enumerator`, `amdgpu-arch` и `rocminfo` до первого списка GPU. Он исключает `gfx000` и повторы, затем передаёт `hipcc` по одному `--offload-arch` на архитектуру. Выбранные значения выводятся в строке `Aero HIP architectures`. При их изменении Make пересобирает объекты устройства.

Входящая в проект версия Kokkos с патчем HIP поддерживает `gfx900`, `gfx906`, `gfx908`, `gfx90a` и `gfx942`. Без доступных карт и при кросс-компиляции используется прежнее значение `gfx906`. Если обнаружена неподдерживаемая архитектура, CMake сообщает об этом.

```sh
cmake --workflow --preset linux-hip-release
```

Для сборки на другой машине можно выбрать одну архитектуру или список явно. Например, для двух типов карт выполните

```sh
cmake --preset linux-hip-release "-DAERO_HIP_ARCH=gfx906;gfx90a"
cmake --build --preset linux-hip-release
```

Для возврата к автоопределению выполните `cmake --preset linux-hip-release -DAERO_HIP_ARCH=AUTO`. При использовании старой копии `Machine.local.cmake` замените в ней `aero_default(AERO_HIP_ARCH gfx906)` на `aero_default(AERO_HIP_ARCH AUTO)`.

## Выбор MPI

Для CUDA [MPI.cmake](MPI.cmake) проверяет компиляцию и линковку вызова `MPIX_Query_cuda_support()` с выбранной MPI. При отсутствии функции сохраняется сборка с закреплёнными буферами. При наличии функции [решатель](../source/aero/README.md#обмен-полями-на-gpu) дополнительно запрашивает поддержку после инициализации MPI на каждом ранге.

| AERO_MPI | Поведение |
|---|---|
| `AUTO` | Ищет рабочий MPI. При отсутствии SDK предупреждает и собирает программы без MPI. |
| `ON` | Требует рабочий MPI. |
| `MSMPI`, `OPENMPI`, `INTELMPI` | Требует именно указанную реализацию. |
| `OFF` | Отключает поиск и использование MPI. |

CMake проверяет возможность компиляции и линковки через [FindMPI](https://cmake.org/cmake/help/latest/module/FindMPI.html), затем определяет реализацию по заголовку `mpi.h`. В выводе конфигурации смотрите строку `Aero MPI`. MPI подключают `aero`, `fwh` и `meshdec`.

* Для MS-MPI установите SDK и Runtime. CMake может найти заголовки и `msmpi.lib` без компилятора-обёртки. Для SDK в нестандартном каталоге задайте `AERO_MPI_ROOT` с подкаталогами `Include` и `Lib/x64`.
* Для Open MPI загрузите модуль нужной версии или добавьте каталог с `mpicxx` в PATH. На системах с альтернативами можно указать `AERO_MPI_COMPILER` равным `/usr/bin/mpicxx.openmpi`.
* Для Intel MPI активируйте окружение oneAPI. CMake учитывает `I_MPI_ROOT` и обёртки `mpicxx`, `mpiicpx`, `mpiicpc`. Для активной установки с GCC подходит обёртка `mpicxx`.

В автоматическом режиме для поиска обёртки сначала используется заданный корень, затем активный `I_MPI_ROOT` или `MPI_HOME`, затем системный поиск. При нескольких установках можно указать в локальном файле конкретные пути

```cmake
aero_default(AERO_MPI OPENMPI)
aero_default(AERO_MPI_COMPILER "/opt/openmpi/bin/mpicxx")
aero_default(AERO_MPIEXEC "/opt/openmpi/bin/mpiexec")
```

Если задан явный путь к MPI, ошибка обнаружения прерывает конфигурацию. При наличии Python 3.8+ и программы запуска MPI тест `mpi_timing` проверяет запуск нескольких процессов.

## Сборка и результаты

Именованные пресеты задают платформу, исполнитель и конфигурацию. Остальные настройки берутся из файла машины. Для Linux с OpenMP и MPI можно собрать все программы и тесты одной командой

```sh
cmake --workflow --preset linux-cpu-release
```

В Linux все пресеты по умолчанию используют все доступные процессу логические ядра. GNU Make делит задания между программами, HDF5 и CGNS. Переменные `OMP_NUM_THREADS` и `OMP_THREAD_LIMIT` для расчётов на сборку не влияют.

Если каталог сборки уже использовался с Ninja, перед переходом на Make переименуйте его. Например, для CPU можно выполнить `mv build/cmake/linux-cpu-release build/cmake/linux-cpu-release-ninja`, если имя назначения свободно.

Чтобы ограничить число одновременных заданий, передайте [CMAKE_BUILD_PARALLEL_LEVEL](https://cmake.org/cmake/help/latest/envvar/CMAKE_BUILD_PARALLEL_LEVEL.html) в окружении команды

```sh
CMAKE_BUILD_PARALLEL_LEVEL=8 cmake --workflow --preset linux-cpu-release
```

Чтобы собрать только семь программ и их зависимости, добавьте `-programs` к имени любого обычного workflow. Например, для Linux с CUDA выполните

```sh
cmake --workflow --preset linux-cuda-release-programs
```

Так же работают `machine-programs`, `linux-cpu-release-programs`, `linux-hip-release-programs` и отладочные варианты. Используется тот же каталог сборки и то же значение `BUILD_TESTING`. Тестовые программы не собираются. Чтобы достроить их при включённом `BUILD_TESTING`, запустите обычный workflow без суффикса.

Цель `programs` включает `aero`, `mesh_converter`, `meshdec`, `mesh_slice`, `visfield`, `fwh` и `fwh_combine`. Для одного решателя укажите `--target aero`. Для ограничения числа заданий добавьте `-j8` к `cmake --build`. У каждого пресета свой каталог сборки.

После `--workflow`, сборки `all` или `programs` все семь программ доступны в `./bin` корня проекта. Например, в Linux запускайте `./bin/aero`. При переключении пресета CMake обновляет файлы в `./bin`, даже если линковка уже не требуется. При сборке отдельной программы она копируется туда после линковки. CTest использует собственные программы и тесты каждого пресета.

| Пресет | Каталог для CTest |
|---|---|
| `machine` | `build/cmake/machine/bin` |
| `machine-debug` | `build/cmake/machine-debug/bin` |
| `linux-cpu-release` | `build/cmake/linux-cpu-release/bin` |
| `linux-cuda-release` | `build/cmake/linux-cuda-release/bin` |
| `linux-hip-release` | `build/cmake/linux-hip-release/bin` |
| `linux-arm64-cpu-release` | `build/cmake/linux-arm64-cpu-release/bin` |
| `linux-arm64-cuda-release` | `build/cmake/linux-arm64-cuda-release/bin` |
| `macos-arm64-cpu-release` | `build/cmake/macos-arm64-cpu-release/bin` |
| `windows-cpu-release` | `build/cmake/cpu/bin` |
| `windows-cuda-release` | `build/cmake/cuda/bin` |
| `windows-cpu-debug` | `build/cmake/windows-cpu-debug/bin` |
| `windows-cuda-debug` | `build/cmake/windows-cuda-debug/bin` |
| `linux-cpu-debug` | `build/cmake/linux-cpu-debug/bin` |
| `linux-cuda-debug` | `build/cmake/linux-cuda-debug/bin` |
| `linux-hip-debug` | `build/cmake/linux-hip-debug/bin` |

## Очистка сборки

Для полной пересборки только семи программ и их зависимостей добавьте `-programs-rebuild` к имени основного пресета. Например, для Linux с CUDA выполните

```sh
cmake --workflow --preset linux-cuda-release-programs-rebuild
```

Все варианты используют каталог исходного пресета и сохраняют кэш CMake, включая `BUILD_TESTING`.

| Суффикс workflow | Действие после конфигурации |
|---|---|
| `-programs` | Собрать только программы и их зависимости без очистки |
| `-clean` | Очистить результаты сборки, сохранив копии программ в `./bin` |
| `-programs-rebuild` | Выполнить `clean`, затем собрать цель `programs` и обновить `./bin` |
| `-rebuild` | Выполнить `clean`, затем собрать все цели по умолчанию, включая тесты при `BUILD_TESTING=ON` |

После `-programs-rebuild` ранее собранные тестовые программы удалены. Чтобы снова собрать их при включённом `BUILD_TESTING`, запустите обычный workflow без суффикса.

В уже настроенном каталоге те же операции доступны через `--build`

```sh
cmake --build --preset linux-hip-release --target clean
cmake --build --preset linux-cuda-release --clean-first --target programs
cmake --build --preset linux-cuda-release --clean-first
```

## Отладочные сборки

Пресет `machine-debug` берёт настройки компилятора, MPI и исполнителя из того же файла машины, что и `machine`. Он выбирает `CMAKE_BUILD_TYPE=Debug` и пишет результаты в отдельный каталог. Сборка и запуск модульных тестов из корня проекта

```sh
cmake --workflow --preset machine-debug
ctest --preset machine-debug -L unit
```

Для отдельного теста или группы можно собрать соответствующую цель. Например, в Windows

```sh
cmake --preset windows-cpu-debug
cmake --build --preset windows-cpu-debug --target debug-test
cmake --build --preset windows-cpu-debug --target reconstruction-debug-test
```

Цель `debug-test` запускает 15 проверок модулей с отладочными флагами. Для всего набора, включая QA и MPI, сначала соберите `all`, затем запустите `ctest` с тем же пресетом. Каждый пресет из таблицы доступен для конфигурации, сборки, CTest и `--workflow`.

У CPU в Debug по умолчанию включены `-O0 -g` и проверки libstdc++ (`_GLIBCXX_DEBUG`, `_GLIBCXX_ASSERTIONS`). Параметры `AERO_DEBUG_FLAGS` и `AERO_DEBUG_CXX_FLAGS` можно изменить в файле машины. Для GPU заданы `AERO_GPU_DEBUG_FLAGS` (`-O0 -g`), у nvcc дополнительно включён `AERO_NVCC_DEBUG_FLAGS` (`-G`). При подключении готовых библиотек C++ проверьте совместимость режима libstdc++.

## Дополнительные цели

Укажите цель после `cmake --build --preset machine --target`. Для целей с суффиксом `-cuda-test` или `-hip-test` выберите соответствующую GPU-сборку. Тестовые цели собирают нужные программы и запускают CTest. Список целей текущего генератора показывает `cmake --build --preset machine --target help`.

| Цель | Действие |
|---|---|
| `programs`, `all` | Семь программ или полная сборка с тестами |
| `publish-programs` | Установка в подкаталог `publish` текущей сборки. Другой путь можно выбрать через `cmake --install build/cmake/machine --prefix ПУТЬ` |
| `mesh`, `io`, `output`, `riemannsolver`, `reconstruction` | Сборка библиотек соответствующих модулей |
| `initial`, `bc`, `cv`, `explicit`, `timestep`, `residual`, `implicit` | Сборка общей библиотеки `aero_solver` |
| `converter`, `tecplot` | Сборка `mesh_converter` и `visfield` соответственно |
| `generate-tecplot-examples` | Сборка `generate_tecplot_examples`. При запуске передайте программе путь к существующему каталогу |
| `sponge-benchmark` | Сборка и замер времени шага поглощающего слоя |
| `device-check`, `cuda-check`, `hip-check` | Сборка библиотеки выбранного GPU без запуска расчёта |
| `bin-runtime`, `kokkos-runtime` | Подготовка каталога программ и зависимостей времени выполнения выбранного исполнителя |
| `aero-test`, `mesh-test`, `fwh-test`, `mpi-wall-test` | Примеры запуска отдельных групп проверок |
| `riemannsolver-test`, `riemannsolver-cuda-test`, `riemannsolver-hip-test` | Проверка [решателей задачи Римана](../source/riemannsolver/README.md). Имя теста в CTest — `riemannsolver` |
| `bc-cuda-test`, `bc-hip-test` | Проверка граничных условий с обязательным использованием GPU |
| `mpi-gpu-test` | Проверки `mpi_gpu` и `mpi_timing_gpu` при включённых MPI, GPU и `AERO_TEST_GPU_DEVICES` |
| `clean` | Очистка результатов выбранной сборки |


## GNU Make в Linux

Пресет `linux-cpu-release` создаёт `build/cmake/linux-cpu-release/Makefile`. При прямом запуске Make задайте число заданий самостоятельно, например `make -C build/cmake/linux-cpu-release -j"$(nproc)" programs`.

Чтобы получить Makefile без пресетов для сборки на CPU с обязательными Open MPI и CGNS, выполните из корня проекта

```sh
cmake -S . -B build/cmake/linux-make -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release -DAERO_BACKEND=CPU -DAERO_MPI=OPENMPI -DAERO_CGNS=ON
make -C build/cmake/linux-make -j8 programs
```

CMake создаст `build/cmake/linux-make/Makefile`, программы появятся в `./bin` корня проекта. При повторной сборке достаточно команды `make -C build/cmake/linux-make -j8 programs`. Выполняйте `make` в каталоге сборки или укажите его через `-C`. Используйте отдельные каталоги сборки для GNU Make и Ninja.

Чтобы дополнительно собрать и запустить тесты, выполните

```sh
make -C build/cmake/linux-make -j8
ctest --test-dir build/cmake/linux-make --output-on-failure
```

## Конвертер и CGNS

При сборке `programs`, `mesh_converter` или `converter_tests` CMake автоматически собирает статические HDF5 1.14.6 и CGNS 4.4.0 из архивов в `third_party`. Интернет и отдельная установка библиотек не нужны. CMake проверяет SHA-256, в Linux применяет патчи проекта и устанавливает обе библиотеки в `deps/converter/install` внутри каталога сборки. Повторная сборка использует готовые библиотеки. Цель `aero` от них не зависит.

[Патч HDF5 для Linux](../third_party/hdf5-1.14.6-linux.patch) устраняет предупреждения GCC 16 в распакованных исходниках. При чтении метаданных HDF5 по-прежнему декодирует поле уже проверенной контрольной суммы и сдвигает указатель. Патч явно отмечает, что это значение и глубина поиска при отключённой статистике дальше не используются. Драйвер splitter копирует массивы путей целиком, а внешняя ссылка сохраняет обе строки по их длинам вместе с завершающими нулями. Архив и флаги диагностики остаются прежними.

Чтобы собрать и проверить только конвертер, выполните

```sh
cmake --preset machine
cmake --build --preset machine --target mesh_converter converter_tests
ctest --preset machine -R '^converter$' -V
```

В [шаблоне настроек](Machine.cmake) по умолчанию задано `aero_default(AERO_CGNS ON)`. Для отключения CGNS в `Machine.local.cmake` задайте `aero_default(AERO_CGNS OFF)`. Для готовой установки укажите `aero_default(AERO_CGNS_PREFIX "/opt/cgns")` с заголовками в `include` и библиотеками CGNS и HDF5 в `lib` или `lib64`. Пустой префикс выбирает архивы проекта. Встроенная HDF5 собирается без фильтров zlib и SZIP.

## Оптимизация

В Release режим `AERO_LTO AUTO` проверяет поддержку межмодульной оптимизации. В Windows при сборке CPU с MinGW параметр `AERO_MINGW_LTO_FLAGS` по умолчанию задаёт `-flto-partition=none`. Это сохраняет LTO и позволяет Ninja параллельно линковать разные программы без последовательной обработки частей каждой программы. В Windows CUDA использует LLD, поэтому LTO для объектов GCC отключается.

Для переноса на другой процессор задайте `AERO_NATIVE OFF`. Параметр `AERO_MIXED_LINEAR` должен совпадать у решателя и библиотеки GPU. Если задаёте готовую `AERO_DEVICE_LIBRARY`, проверьте совместимость её параметров с текущей конфигурацией.

## Проверки CTest

По умолчанию `cmake --workflow --preset machine` собирает все программы и тесты. Запуск тестов выполняется отдельно, через CTest. Это относится и к именованным пресетам, например `linux-cuda-release`. Для сборки с тестами нужен Python 3.8 или новее.

Чтобы один раз собрать только программы, выполните `cmake --workflow --preset machine-programs`. Чтобы исключить тесты из последующих сборок, отключите `BUILD_TESTING` в каталоге выбранного пресета.

```sh
cmake --preset machine -DBUILD_TESTING=OFF
cmake --workflow --preset machine
```

Для возврата к сборке с тестами и запуска только модульных тестов выполните

```sh
cmake --preset machine -DBUILD_TESTING=ON
cmake --workflow --preset machine
ctest --preset machine -L '^unit$'
```

Из корня проекта можно запустить весь набор, отдельную группу или один сценарий

```sh
ctest --preset machine
ctest --preset machine -L unit
ctest --preset machine -L QA
ctest --preset machine -L MPI
ctest --preset machine -R '^mpi_wall$' -V
ctest --preset machine --rerun-failed --output-on-failure
```

Для другого пресета подставьте его имя вместо `machine`. Параметр `-N` показывает список без запуска. Параметр `-j4` разрешает CTest выполнять несколько проверок одновременно. Для параллельных запусков Open MPI в Docker выделите достаточно разделяемой памяти, например `--shm-size=1g`.

Состав тестов зависит от модулей и исполнителя. Проверьте его командой `ctest --preset machine -N`. В полной сборке тесты `history` и `output_averages` проверяют таблицы и восстановление окон. Без MPI выполняются последовательные варианты сквозных сценариев. Для проверок MPI нужен `mpiexec` с возможностью запуска четырёх процессов. CTest автоматически создаёт эталон для `mpi_wall`, даже при запуске этой проверки отдельно.

В GPU-сборках модульные тесты включают проверки устройства. На одной карте доступны также `output_averages_gpu`, выборка на поверхности и блочное интегрирование FW-H. Сценарии с явно заданным GPU проверяют фактический исполнитель в журнале. Команда `ctest --preset machine -L GPU` выбирает проверки GPU. Для дополнительных сценариев на двух картах задайте `aero_default(AERO_TEST_GPU_DEVICES "0,1")` в `Machine.local.cmake`. После изменения параметра повторите конфигурацию. Например, в PowerShell можно выполнить `cmake --preset windows-cuda-release "-DAERO_TEST_GPU_DEVICES=0,1"` и `cmake --build --preset windows-cuda-release --target mpi-gpu-test`. При включённом MPI появятся `mpi_gpu` и `mpi_timing_gpu`. Для проверки только этих сценариев используйте `ctest --preset machine -R '^mpi_(gpu|timing_gpu)$'`. Описание сценариев приведено в [руководстве QA](../qa/README.md).
