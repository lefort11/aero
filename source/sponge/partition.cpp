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
        if (rate > 0.) {
            storage.slots.push_back(slot);
            storage.rates.push_back(rate);
        }
    });
    storage.index_rows(grid_.nodes,!run.uses_implicit_time() && !run.stabilization.active());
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
        for (const auto slot : storage.slots) ids.push_back(global_node(slot));
        const FieldNodeSelection selected{ids, hash, selection.dimension, selection.counts};
        reference = read_selected_state(selected, run.sponge.path, run.sponge.field, run.gamma, run.background);
#ifdef AERO_HAS_VISCOSITY
        if (aes_) {
            for (Id i = 0; i < storage.count; ++i)
                apply_wall_row(storage.slots[i], reference.data() + width_ * i);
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
                std::copy_n(initial.data() + width_ * storage.slots[i], width_, reference.data() + width_ * i);
            });
        }
        gpu::checked(gpu::copy(storage.device_reference, reference.data(), reference.size() * sizeof(double),
                               gpu::Copy::ToDevice), "sponge reference");
        std::vector<double>().swap(reference);
        std::vector<Id>().swap(storage.slots);
        std::vector<sponge::Block>().swap(storage.blocks);
        std::vector<double>().swap(storage.rates);
        return;
    }
#endif
    // Для CPU начальное поле живёт до конца интегрирования. После упаковки
    // эталона совмещённому ядру уже не нужен список исходных номеров.
    storage.stage.field={storage.rates.data(),reference.empty() ? initial.data() : reference.data(),!reference.empty()};
    if (!storage.blocks.empty()) {
        storage.stage.blocks=storage.blocks.data();
        std::vector<Id>().swap(storage.slots);
    }
}

// Выбор памяти выполняется один раз на шаг. Формула обновления и работа с кэшем
// собраны в sponge::Update, одинаковом для обоих исполнителей Kokkos.
void PartitionOperator::apply_sponge(std::vector<double>& state, double dt) {
    const auto& storage = *sponge_;
    sponge::Update update{};
    update.field=storage.stage.field;
    update.dt = dt;
    update.width = width_;
    update.gamma = grid_.options.gamma;
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        const auto& grid = gpu_->active_grid();
        update.slots = storage.device_slots;
        update.state = grid.state;
        update.gas = gpu_->current_gas();
#ifdef AERO_HAS_TURBULENCE
        if (update.gas) update.material = grid.filtered_gas;
#endif
        device_work::check(device_work::aero_device_sponge(update, storage.count));
        return;
    }
#endif
    update.slots = storage.slots.data();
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
