#pragma once
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include "macos_memory.h"
#include <sys/sysctl.h>
#endif

namespace aero {
namespace host_memory {
using Count = std::uint64_t;
constexpr Count missing = (std::numeric_limits<Count>::max)();
// Полная и доступная оперативная память вычислительного узла.
struct Bytes {
    // Общая и доступная физическая память узла в байтах. Неизвестные значения помечены missing.
    Count total = missing, available = missing;
};

#ifdef __linux__
// В procfs величины в КиБ подписаны «kB». В старых ядрах поле MemAvailable может отсутствовать.
inline void read_kib(const char* path, const char* key1, Count& value1, const char* key2, Count& value2) {
    std::ifstream in(path);
    std::string key, unit;
    while (in >> key) {
        if (key == key1 || key == key2) {
            Count value;
            if (in >> value >> unit && unit == "kB")
                (key == key1 ? value1 : value2) = value;
        }
        in.ignore((std::numeric_limits<std::streamsize>::max)(), '\n');
    }
}
#endif
// Переводит размер из КиБ в байты, сохраняя признак отсутствующих данных.
inline Count bytes(Count kib) {
    return kib > missing / 1024 ? missing : kib * 1024;
}
// Возвращает объём в КиБ для отчёта, включая признак недоступного показателя.
inline Count kib(Count value) {
    return value == missing ? missing : value / 1024;
}
// Запрашивает у ОС полную и доступную физическую память.
inline Bytes query() {
    Bytes memory;
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        memory.total = status.ullTotalPhys;
        memory.available = status.ullAvailPhys;
    }
#elif defined(__linux__)
    read_kib("/proc/meminfo", "MemTotal:", memory.total, "MemAvailable:", memory.available);
    memory.total = bytes(memory.total);
    memory.available = bytes(memory.available);
#elif defined(__APPLE__)
    Count bytes = 0;
    std::size_t length = sizeof(bytes);
    if (sysctlbyname("hw.memsize", &bytes, &length, nullptr, 0) == 0)
        memory.total = bytes;
    if (macos_available_ram(bytes))
        memory.available = bytes;
#endif
    return memory;
}
} // namespace host_memory
} // namespace aero
