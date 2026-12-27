// Вся память численных модулей проходит через пространства памяти Kokkos.
// Нативный runtime обслуживает выбор физической карты и внешних потоков исполнения:
// в публичном интерфейсе Kokkos 3.2 отсутствуют PCI-адрес, остаток памяти
// карты и создание совместимой очереди для вызывающей программы.
#define AERO_BUILD_DEVICE_WORK
#include "device_execution.h"
#include "device_memory.h"
#include "device_platform.h"
#include <new>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(_WIN32) && defined(KOKKOS_ENABLE_CUDA) && !defined(__CUDA_ARCH__)
// DXGI опрашивается только хостовой частью исполнителя CUDA.
#define AERO_QUERY_WDDM_MEMORY
#include <dxgi1_4.h>
#endif

namespace aero {
namespace gpu {
namespace {
using device_work::Execution;
using Device = Execution::memory_space;
using Host = Kokkos::HostSpace;
using Pinned = native::Pinned;
using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
thread_local std::string last_error;

// У MinGW и CUDA могут быть разные библиотеки C++. Ошибки возвращаем на хост
// как небольшой код и текст, исключение остаётся на стороне исполнителя.
template <class Work> Status run(const Work& work) {
    try {
        work();
        return Status::Success;
    } catch (const std::bad_alloc& error) {
        last_error = error.what();
        return Status::OutOfMemory;
    } catch (const std::exception& error) {
        last_error = error.what();
        return Status::Failed;
    }
}
// Переводит код ошибки runtime в статус GPU-интерфейса и сохраняет текст причины.
Status platform(native::Error result) {
    if (result == native::success)
        return Status::Success;
    last_error = native::error_string(result);
    native::clear_error();
    switch (result) {
    case native::no_device: return Status::NoDevice;
    case native::no_driver: return Status::Unavailable;
    case native::out_of_memory: return Status::OutOfMemory;
    case native::invalid: return Status::Invalid;
    case native::unsupported: return Status::Unsupported;
    default: return Status::Failed;
    }
}
// Выделяет буфер Kokkos в заданном пространстве памяти; нулевой размер не требует выделения.
template <class Space> Status acquire(void** out, std::size_t bytes) {
    *out = nullptr;
    if (!bytes)
        return Status::Success;
    return run([&] {
        device_work::current_execution(nullptr); // Инициализируем Kokkos на выбранной карте.
        *out = Kokkos::kokkos_malloc<Space>("Aero buffer", bytes);
    });
}
// Освобождает непустой буфер в соответствующем пространстве памяти Kokkos.
template <class Space> Status discard(void* ptr) {
    return ptr ? run([&] { Kokkos::kokkos_free<Space>(ptr); }) : Status::Success;
}
// Переносит указанный диапазон байтов между источником и приёмником.
template <class To, class From>
void copy_bytes(const Execution& exec, void* dst, const void* src, std::size_t bytes) {
    Kokkos::View<unsigned char*, To, Unmanaged> target(static_cast<unsigned char*>(dst), bytes);
    Kokkos::View<const unsigned char*, From, Unmanaged> source(static_cast<const unsigned char*>(src), bytes);
    Kokkos::deep_copy(exec, target, source);
}
}

// Возвращает текст последней ошибки GPU либо сообщение об успехе.
const char* message(Status status) { return status == Status::Success ? "Success" : last_error.c_str(); }
// Запрашивает число доступных физических GPU.
Status count(int* devices) { return platform(native::device_count(devices)); }
// Копирует имя выбранной карты в буфер указанной вместимости.
Status selected_device_name(char* name, std::size_t capacity) {
    const auto initialized = run([] { device_work::current_execution(nullptr); });
    if (initialized != Status::Success) return initialized;
    int device;
    auto status = current(&device);
    if (status != Status::Success) return status;
    native::Properties properties;
    status = platform(native::properties(&properties, device));
    if (status == Status::Success) std::snprintf(name, capacity, "%s", properties.name);
    return status;
}
// Запрашивает номер текущего устройства.
Status current(int* device) { return platform(native::get_device(device)); }
// Выбирает GPU для последующих операций текущего потока.
Status select(int device) { return platform(native::set_device(device)); }
// Возвращает PCI-адрес карты для сопоставления физических устройств.
Status bus_id(char* text, int capacity, int device) {
    return platform(native::pci_bus_id(text, capacity, device));
}
#ifdef AERO_QUERY_WDDM_MEMORY
// Уточняет объём именно локальной видеопамяти для текущего процесса WDDM.
// LUID и маска узлов принадлежат выбранной карте CUDA, порядок адаптеров DXGI
// может отличаться. При отсутствии DXGI или в режиме TCC действует оценка CUDA.
static std::size_t local_video_memory(const native::Properties& card, std::size_t available) {
    if (card.tccDriver || !card.luidDeviceNodeMask) return available;
    IDXGIFactory4* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return available;
    LUID id{};
    static_assert(sizeof(id) == sizeof(card.luid), "CUDA and DXGI LUID sizes differ");
    std::memcpy(&id, card.luid, sizeof(id));
    IDXGIAdapter3* adapter = nullptr;
    const HRESULT found = factory->EnumAdapterByLuid(id, IID_PPV_ARGS(&adapter));
    factory->Release();
    if (FAILED(found)) return available;
    // На связке адаптеров учитываем остаток бюджета каждого указанного узла.
    unsigned mask = card.luidDeviceNodeMask;
    for (UINT node = 0; mask; mask >>= 1, ++node) {
        DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
        if ((mask & 1u) && SUCCEEDED(adapter->QueryVideoMemoryInfo(node, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory))) {
            const auto remaining = memory.Budget > memory.CurrentUsage ? memory.Budget - memory.CurrentUsage : 0;
            if (remaining < available) available = static_cast<std::size_t>(remaining);
        }
    }
    adapter->Release();
    return available;
}
#endif

// Запрашивает свободный и полный объём памяти активного устройства напрямую у CUDA или HIP.
Status driver_memory_info(std::size_t* available, std::size_t* total) {
    return platform(native::memory_info(available, total));
}

// Для планирования разделов учитываем также ограничение локальной видеопамяти WDDM.
Status memory_info(std::size_t* available, std::size_t* total) {
    const Status status = driver_memory_info(available, total);
#ifdef AERO_QUERY_WDDM_MEMORY
    if (status == Status::Success && available) {
        int device = 0;
        native::Properties card{};
        const auto selected = platform(native::get_device(&device));
        if (selected != Status::Success) return selected;
        const auto properties = platform(native::properties(&card, device));
        if (properties != Status::Success) return properties;
        *available = local_video_memory(card, *available);
    }
#endif
    return status;
}
// Создаёт поток устройства с заданным режимом синхронизации.
Status create_stream(Stream* stream, bool nonblocking) {
    native::Stream queue = nullptr;
    const auto result = platform(native::create_stream(&queue, nonblocking ? native::nonblocking : native::blocking));
    *stream = queue;
    return result;
}
// Удаляет ранее созданный поток устройства.
Status destroy_stream(Stream stream) { return platform(native::destroy_stream(static_cast<native::Stream>(stream))); }
// Ожидает завершения операций указанного потока.
Status wait(Stream stream) { return run([&] { device_work::current_execution(stream).fence(); }); }
// Ожидает завершения всех операций текущего устройства.
Status wait_all() { return run([] { Execution::impl_static_fence(); }); }
// Все размеры указаны в байтах. Между стадиями выделенный Kokkos буфер остаётся на карте.
Status allocate(void** out, std::size_t bytes) {
    // Необязательная диагностика включает поздние выделения матрицы и multigrid,
    // которые не входят в строку Placing с постоянными массивами подобласти.
    if (std::getenv("AERO_GPU_MEMORY_TRACE")) {
        std::size_t available=0,total=0;
        if (native::memory_info(&available,&total)==native::success)
            std::fprintf(stderr,"GPU allocation: request %zu bytes, free %zu bytes, total %zu bytes\n",bytes,available,total);
    }
    return acquire<Device>(out, bytes);
}
// Освобождает ранее выделенную память GPU.
Status release(void* ptr) { return discard<Device>(ptr); }
// Выделяет закреплённую память CPU для обменов с GPU.
Status allocate_pinned(void** out, std::size_t bytes) { return acquire<Pinned>(out, bytes); }
// Освобождает закреплённый буфер CPU.
Status release_pinned(void* ptr) { return discard<Pinned>(ptr); }
// Получает адрес закреплённого буфера, доступный из кода GPU.
Status mapped_pointer(void** alias, void* host) { return platform(native::mapped_pointer(alias, host, 0)); }
// Ставит копирование байтов в очередь указанного потока.
Status enqueue_copy(void* dst, const void* src, std::size_t bytes, Copy direction, Stream stream) {
    if (!bytes)
        return Status::Success;
    return run([&] {
        const auto exec = device_work::current_execution(stream);
        switch (direction) {
        case Copy::ToDevice: copy_bytes<Device, Host>(exec, dst, src, bytes); break;
        case Copy::ToHost: copy_bytes<Host, Device>(exec, dst, src, bytes); break;
        case Copy::OnDevice: copy_bytes<Device, Device>(exec, dst, src, bytes); break;
        }
    });
}
// Ставит заполнение буфера байтовым значением в очередь указанного потока.
Status fill_async(void* dst, int value, std::size_t bytes, Stream stream) {
    return run([&] {
        Kokkos::View<unsigned char*, Device, Unmanaged> target(static_cast<unsigned char*>(dst), bytes);
        Kokkos::deep_copy(device_work::current_execution(stream), target, static_cast<unsigned char>(value));
    });
}
}
}
