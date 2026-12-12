// Kokkos launches the same numerical operators on CUDA and HIP.
#define AERO_BUILD_DEVICE_WORK
#include <Kokkos_Core.hpp>
#include "device_work.h"
#include "device_execution.h"
#include "../bc/sem/update.h"
#include "../aero/partition_execution.h"
#include "../explicit/stage_execution.h"
#include "../residual/step_execution.h"

namespace aero {
namespace device_work {
namespace {
using namespace residual_detail;
using Range = DeviceRange<>;
}
// Ставим общий оператор SEM в очередь перед чтением профилей граничным ядром.
const char* aero_device_sem(const sem::Update& update, MeshIndex count, void* stream) {
    // Выбор очереди сохраняет порядок и при асинхронном вызове SpatialResidual.
    return on_device(stream, [&](const Execution& exec) {
        for_indices(exec, "Aero: synthetic inlet", count, update);
    });
}
#ifdef AERO_HAS_SPONGE
// Запускает общий поузловой оператор поглощения в потоке решателя.
const char* aero_device_sponge(const sponge::Update& update, Index count) {
    return run_rows(-1, "Aero: sponge layer", count, update);
}
#endif
// Вычисляет диагностическую производную давления по времени на GPU.
const char* aero_device_pressure_rate(const partition_detail::PressureRate& rate, Index count) {
    return run_rows(-1, "Aero: pressure time derivative", count, rate);
}
// Добавляет вклад текущего поля во временные моменты на GPU.
const char* aero_device_sample(const diagnostic::Sample& input,Index count) {
    const auto sample=input;
    return on_device(nullptr,[&](const Execution& exec){
        for_indices(exec,"Aero: accepted time sample",count,KOKKOS_LAMBDA(Index i){sample(i);});
    });
}
// Собирает ограничения скорости изменения по опорам реконструкции на GPU.
const char* aero_device_stencil_rates(const StencilRates& work, Index count) {
    return on_device(nullptr, [&](const Execution& exec) {
        Kokkos::parallel_for("Aero: stencil residual maxima", Range(exec,0,count), work);
    });
}
// Вычисляет локальные стационарные шаги и их диапазон на GPU.
const char* aero_device_local_steps(const LocalSteadySteps& steps, StepRange* range) {
    return on_device(nullptr, [&](const Execution& exec) {
        residual_detail::collect_local_steps(Range(exec, 0, steps.gas.count), steps, *range);
    });
}
// Применяет верхние ограничения локальных шагов на GPU.
const char* aero_device_limit_local_steps(const LimitLocalSteps& limit, Index count) {
    return on_device(nullptr, [&](const Execution& exec) {
        residual_detail::cap_local_steps(Range(exec, 0, count), limit);
    });
}
// Выполняет проход ограничения отношений шагов соседних узлов на GPU.
const char* aero_device_neighbour_steps(const NeighbourStepSweep& sweep, Index count, NeighbourStepRange* result) {
    return on_device(nullptr, [&](const Execution& exec) {
        residual_detail::sweep_neighbour_steps(Range(exec, 0, count), sweep, *result);
    });
}
// Выбирает шаг CFL по спектральным скоростям потоков на GPU.
const char* aero_device_flux_step(const FluxCfl& input, double courant, CflStep* answer, void* stream) {
    const FluxCfl grid = input;
    return on_device(stream, [&](const Execution& exec) {
        cfl_detail::minimum_step(exec, grid.count, KOKKOS_LAMBDA(Index k) { return grid.local(k, courant); }, *answer);
    });
}
// Выбирает шаг CFL по узловым скоростям волн на GPU.
const char* aero_device_wave_step(cfl_detail::Grid grid, WaveSpeeds speeds, double courant, CflStep* answer,
                                  void* stream) {
    return on_device(stream, [&](const Execution& exec) {
        cfl_detail::minimum_step(exec, grid.nodes, KOKKOS_LAMBDA(Index k) {
            return cfl_detail::local(grid, speeds, courant, k);
        }, *answer);
    });
}
// Обновляет узловое поле одной явной стадией на GPU.
const char* aero_device_stage(explicit_detail::FieldStageUpdate update, size_t count, int* bad, void* stream) {
    return on_device(stream, [&](const Execution& exec) {
        explicit_detail::update_field(exec,update,count,bad);
    });
}
// На итерации Ньютона новое состояние формирует другое ядро. Проверяем его после обмена.
const char* aero_device_failed_nodes(const partition_detail::Grid& input) {
    const auto g = input;
    auto* cache = partition_detail::validation_cache(g.geometry, !g.owned, g.owned_count);
    return on_device(nullptr, [&](const Execution& exec) {
        for_indices(exec, "Aero: validate Newton state", g.owned_count, KOKKOS_LAMBDA(Index k) {
            const Index node = g.owned ? g.owned[k] : k;
            if (!partition_detail::admissible_node(g.geometry, g.state, node, cache)) partition_detail::record_failed_node(g,node);
        });
    });
}
// Обновляет собственные узлы подобласти одной явной стадией на GPU.
const char* aero_device_owned_stage(const partition_detail::Grid& input, explicit_detail::Stage stage,
                                    double dt, partition_detail::StageSave save) {
    const auto g = input;
    return on_device(nullptr, [&](const Execution& exec) {
        const viscosity::Operator* material = nullptr;
#ifdef AERO_HAS_TURBULENCE
        material = g.filtered_gas;
#endif
        partition_detail::advance_rows<true>(exec,g,stage,dt,save,material,nullptr);
    });
}
// Упаковывает или распаковывает выбранные узловые записи на GPU.
const char* aero_device_records(const partition_detail::RecordField& data, const MeshIndex* ids, Index count,
                                const double* input, double* output) {
    return on_device(nullptr,[&](const Execution& exec) {
        partition_detail::transfer_records(exec,data,ids,count,input,output);
    });
}
}
}
