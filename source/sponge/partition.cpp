#include "../aero/partition_operator.h"
#include "../initial/initial.h"
#include "../io/fields.h"
#include "../io/settings.h"
#include "../reconstruction/scheme.h"
#include "../parallel/parallel_for.h"
#include "../parallel/row_loop.h"
#include <iostream>
#ifdef AERO_WITH_KOKKOS_GPU
#include "../aero/partition_gpu.h"
#include "../parallel/device_check.h"
#include "../parallel/device_work.h"
#endif

namespace aero {
// Возвращает общий признак наличия слоя. Ранги без собственных строк
// участвуют в обменах после гашения на соседях. Для движущихся сеток
// учитываем и узлы, которые войдут в профиль на последующих шагах.
bool sponge::report(const Processes& world,const RunSettings& run,MeshIndex local) {
    const auto total=world.sum(local);
    if (!world.rank) {
        bool variable=false;
#ifdef AERO_HAS_ROTATION
        if (!run.steady()) for (const auto& block:run.rotation_blocks)
            if (run.sponge.includes(block.name))
                variable|=moving_profile(run.sponge,block.center,block.axis,block.omega);
#endif
        std::cout<<"Sponge: "<<run.sponge.profiles.size()<<" layer(s), "<<total
                 <<(variable?" candidate":" active")<<" nodes, reference = "
                 <<(run.sponge.path.empty()?"initial":run.sponge.path)<<'\n';
    }
    return total!=0;
}

// Сохраняем одного владельца на степень свободы. Исходный порядок сетки даёт
// возрастающие глобальные номера для выборочного чтения, включая периодический шов.
MeshIndex PartitionOperator::prepare_sponge(const MeshPartition& part, const PeriodicPartition* seam,
                                             const RunSettings& run) {
    sponge_.reset(new sponge::Storage);
    auto& storage = *sponge_;
    const auto mesh = part.mesh.view();
    bool fused=!run.uses_implicit_time() && !run.stabilization.active();
#ifdef AERO_HAS_ROTATION
    if (motion_ && motion_->moving() && !run.steady()) {
        storage.begin(run.sponge,motion_->spin,motion_->block.center,motion_->block.axis);
        fused=false;
    }
#endif
    visit_owned_representatives(part, seam, world_.rank, [&](Id i, Id slot) {
        storage.append(run.sponge,slot,mesh.coordinate(i));
    });
    // В PG средние гасятся отдельным проходом после модальной стадии.
    // Для слоя с пропусками этому проходу нужны номера активных узлов,
    // маска совмещённой стадии заменять их не может.
    const bool separate_pg=is_sparse_pg(run.reconstruction.scheme);
    storage.index_rows(grid_.nodes,!separate_pg && (run.steady() || fused));
    return storage.count;
}

// Восстановление уже вернуло исходное поле со связями выбранной схемы.
// На CPU при reference=initial читаем его напрямую, без дополнительной копии.
void PartitionOperator::bind_sponge(const RunSettings& run, const FieldNodeSelection& selection,
                                     const std::string& hash, const std::vector<double>& initial) {
    auto& storage=*sponge_;
    const bool external=!run.sponge.path.empty();
    if (external) world_.local([&] {
#ifdef AERO_HAS_ROTATION
        const auto path=run.rotation_blocks.empty()?run.sponge.path:
                        run.sponge.block_path(run.rotation_blocks.front().name);
#else
        const auto& path=run.sponge.path;
#endif
        storage.read(run,path,0,hash,selection.dimension,selection.counts,
                     [&](Id i){return global_node(i);});
#ifdef AERO_HAS_PETROVGALERKIN
        // В Д2 пользователь задаёт опорные средние, как при reference=initial.
        // След на стенке учитывает Нитше в невязке самого поля газа.
        if (run.pg_sipg) return;
#endif
        if (aes_) for (Id i=0;i<storage.count;++i)
            apply_wall_row(storage.slots[i],storage.reference.data()+width_*i);
    });
    check_sector_sponge(external);
    world_.local([&] {storage.bind(initial,width_);});
}

// Считывает только собственные строки ids из path по исходной нумерации
// сетки hash размерности dim с размерами counts. Настройки газа берёт из run.
void sponge::Storage::load(const RunSettings& run,const std::string& path,const std::vector<MeshIndex>& ids,
                           const std::string& hash,unsigned dim,const std::array<std::uint64_t,4>& counts) {
    const FieldNodeSelection selected{ids,hash,dim,counts};
    auto values=read_selected_state(selected,path,run.sponge.field,run.gamma,run.background);
    if (reference.empty()) reference.swap(values);
    else reference.insert(reference.end(),values.begin(),values.end());
}

// На CPU оставляем ссылку на неизменяемый initial. На GPU храним
// только width компонент каждой выбранной строки в порядке slots.
void sponge::Storage::bind(const std::vector<double>& initial,unsigned width) {
    if (!count) return;
#ifndef AERO_WITH_KOKKOS_GPU
    (void)width;
#else
    if (device_reference) {
        bind_device(initial,width);
        return;
    }
#endif
    bind_host(initial);
}

// Применяет задание update к активным строкам своего процесса.
// Адреса индекса и эталона соответствуют памяти расчётного поля.
void sponge::Storage::apply(Update update,double time) const {
    if (!count) return;
    // Передаёт исполнителю length строк, начиная с позиции first в слое.
    const auto launch=[&](MeshIndex first,MeshIndex length) {
        select_rows(update,first);
#ifdef AERO_WITH_KOKKOS_GPU
        if (device_reference) {
            device_work::check(device_work::aero_device_sponge(update,length));
            return;
        }
#endif
        host_parallel::ensure_runtime();
        update.launch(host_parallel::Execution(),length);
    };
    update.field=stage.field;
#ifdef AERO_HAS_ROTATION
    // Время конца физического шага задаёт поворот от исходной фазы,
    // поэтому после восстановления не нужна история поворотов.
    if (!ranges.empty()) {
        for (size_t j=0;j<ranges.size();++j) {
            const auto& range=ranges[j];
            const auto last=j+1<ranges.size()?ranges[j+1].first:count;
            if (range.first==last) continue;
            auto& m=update.motion;
            m.projection=range.spin.project(time);
            m.center=range.center;
            m.axis=range.axis;
            m.profiles=active_profiles;
            m.layers=profiles->size();
            m.points=range.dynamic?active_points+range.offset:nullptr;
            if (!range.dynamic) update.field.rates=stage.field.rates+range.offset;
            launch(range.first,last-range.first);
        }
        return;
    }
#else
    (void)time;
#endif
    launch(0,count);
}

// Выбор памяти выполняется один раз на шаг. Формула обновления и работа с кэшем
// собраны в sponge::Update, одинаковом для обоих исполнителей Kokkos.
void PartitionOperator::apply_sponge(std::vector<double>& state, double dt,double time) {
    const auto& storage = *sponge_;
    sponge::Update update{};
    update.dt = dt;
    update.width = width_;
    update.gamma = grid_.options.gamma;
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        const auto& grid = gpu_->active_grid();
        update.state = grid.state;
#ifdef AERO_HAS_ROTATION
        update.motion.wall=grid.geometry.options.wall;
#endif
        update.gas = gpu_->current_gas();
        if (update.gas) update.material = grid.filtered_gas;
        storage.apply(update,time);
        return;
    }
#endif
    update.state = state.data();
#ifdef AERO_HAS_ROTATION
    update.motion.wall=grid_.options.wall;
#endif
    if (gas_current_) {
        update.gas = grid_.packed.gas;
        if (update.gas && aes_) update.material = &aes_->view();
    }
    storage.apply(update,time);
}
}
