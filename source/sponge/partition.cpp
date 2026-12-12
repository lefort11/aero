#include "../aero/partition_operator.h"
#include "../initial/initial.h"
#include "../io/fields.h"
#include "../io/settings.h"
#include "../parallel/parallel_for.h"
#include "../parallel/row_loop.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../aero/partition_gpu.h"
#include "../parallel/device_check.h"
#include "../parallel/device_work.h"
#endif

namespace aero {
// Сохраняем одного владельца на степень свободы. Исходный порядок сетки даёт
// возрастающие глобальные номера для выборочного чтения, включая периодический шов.
MeshIndex PartitionOperator::prepare_sponge(const MeshPartition& part, const PeriodicPartition* seam,
                                             const RunSettings& run) {
    sponge_.reset(new sponge::Storage);
    auto& storage = *sponge_;
    const auto mesh = part.mesh.view();
    visit_owned_representatives(part, seam, world_.rank, [&](Id i, Id slot) {
        const double rate = run.sponge.rate(mesh.coordinate(i));
        if (rate > 0.) storage.nodes.push_back({slot, rate});
    });
    storage.count = storage.nodes.size();
    return storage.count;
}

// Восстановление уже вернуло исходное поле, а условие прилипания уже применено.
// На CPU при reference=initial читаем его напрямую, без дополнительной копии.
void PartitionOperator::bind_sponge(const RunSettings& run, const FieldNodeSelection& selection,
                                     const std::string& hash, const std::vector<double>& initial) {
    if (!sponge_ || !sponge_->count) return;
    auto& storage = *sponge_;
    auto& reference = storage.reference;
    if (!run.sponge.path.empty()) {
        std::vector<Id> ids;
        ids.reserve(storage.count);
        for (const auto& node : storage.nodes) ids.push_back(global_node(node.slot));
        const FieldNodeSelection selected{ids, hash, selection.dimension, selection.counts};
        reference = read_selected_state(selected, run.sponge.path, run.sponge.field, run.gamma, run.background);
#ifdef AERO_HAS_VISCOSITY
        if (aes_) {
            for (Id i = 0; i < storage.count; ++i)
                apply_wall_row(storage.nodes[i].slot, reference.data() + width_ * i);
        }
#endif
    }
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        // На устройстве исходное поле хранится только на гранях. Копируем
        // в зарезервированный буфер ровно те узлы, которые принадлежат слою.
        if (reference.empty()) {
            reference.resize(storage.count * width_);
            parallel_for(storage.count, [&](Id i) {
                std::copy_n(initial.data() + width_ * storage.nodes[i].slot, width_, reference.data() + width_ * i);
            });
        }
        gpu::checked(gpu::copy(storage.device_reference, reference.data(), reference.size() * sizeof(double),
                               gpu::Copy::ToDevice), "sponge reference");
        std::vector<double>().swap(reference);
        std::vector<sponge::Node>().swap(storage.nodes);
    }
#else
    (void)initial;
#endif
}

// Выбор памяти выполняется один раз на шаг. Формула обновления и работа с кэшем
// собраны в sponge::Update, одинаковом для обоих исполнителей Kokkos.
void PartitionOperator::apply_sponge(std::vector<double>& state, const std::vector<double>& initial, double dt) {
    const auto& storage = *sponge_;
    if (!storage.count) return;
    sponge::Update update{};
    update.dt = dt;
    update.width = width_;
    update.gamma = grid_.options.gamma;
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        const auto& grid = gpu_->active_grid();
        update.nodes = storage.device_nodes;
        update.reference = storage.device_reference;
        update.compact = true;
        update.state = grid.state;
        update.gas = gpu_->current_gas();
#ifdef AERO_HAS_TURBULENCE
        if (update.gas) update.material = grid.filtered_gas;
#endif
        device_work::check(device_work::aero_device_sponge(update, storage.count));
        return;
    }
#endif
    update.nodes = storage.nodes.data();
    update.compact = !storage.reference.empty();
    update.reference = update.compact ? storage.reference.data() : initial.data();
    update.state = state.data();
    if (gas_current_) {
        update.gas = grid_.packed.gas;
#ifdef AERO_HAS_VISCOSITY
        if (update.gas && aes_) update.material = &aes_->view();
#endif
    }
    host_parallel::ensure_runtime();
    row_loop::for_indices(host_parallel::Execution(), "Aero: sponge layer", storage.count, update);
}
}
