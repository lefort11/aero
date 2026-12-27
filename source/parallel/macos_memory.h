#pragma once
#include <cstdint>
#include <mach/mach.h>

namespace aero {
// Оценка для планировщика MPI и буферов FW-H. Размер страницы задаёт ОС.
inline bool macos_available_ram(std::uint64_t& bytes) {
    const auto host = mach_host_self();
    vm_statistics64_data_t stats{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_size_t page_size = 0;
    const bool ok = host_page_size(host, &page_size) == KERN_SUCCESS &&
        host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&stats), &count) == KERN_SUCCESS;
    mach_port_deallocate(mach_task_self(), host);
    if (ok)
        bytes = (static_cast<std::uint64_t>(stats.free_count) + stats.inactive_count) * page_size;
    return ok;
}
}
