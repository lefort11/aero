#pragma once
#include "partition_report.h"
#include "../parallel/backend.h"
#include "../parallel/device_check.h"
#include "../parallel/processes.h"
#include <iostream>
#include <set>

namespace aero {
// Назначает процессу физическую карту с учётом рангов на одном узле.
inline int select_rank_gpu(const Processes& world, const std::vector<int>& devices) {
    const auto node = partition_node_resources(world);
    std::string physical, description;
    int device=0;
    world.local([&] {
        int count = 0;
        gpu::checked(aero::gpu::count(&count));
        // Планировщик может выдать каждому процессу отдельную карту с одним и тем же локальным номером 0.
        const int slot = count == 1 && devices.size() <= 1 ? 0 : node.local_rank;
        if (!devices.empty() && static_cast<std::size_t>(slot) >= devices.size())
            throw std::invalid_argument("need one GPU per node-local MPI rank");
        device = devices.empty() ? slot : devices[slot];
        if (device >= count)
            throw std::invalid_argument(std::string("Unavailable ") + gpu_backend_label + " device " + std::to_string(device));
        gpu::checked(aero::gpu::select(device));
        char bus[32]{};
        gpu::checked(aero::gpu::bus_id(bus, sizeof(bus), device));
        physical = std::to_string(node.leader) + "/" + bus;
        description = "rank " + std::to_string(world.rank) + " local_rank " +
                      std::to_string(node.local_rank) + " device " + std::to_string(device) + " node/PCI " +
                      physical;
    });
    const auto keys = world.gather_text(physical);
    const auto lines = world.gather_text(description);
    world.local([&] {
        if (world.rank)
            return;
        std::set<std::string> assigned;
        for (const auto& key : keys)
            if (!assigned.insert(key).second)
                throw std::invalid_argument("MPI ranks on one node selected the same GPU: " + key);
        for (const auto& line : lines)
            std::cout << "MPI " << gpu_backend_label << " placement: " << line << '\n';
    });
    const bool direct=world.configure_gpu_exchange();
    if (!world.rank && world.size>1)
        std::cout << "MPI GPU fields = " << (direct?"direct":"pinned") << '\n';
    return device;
}
}
