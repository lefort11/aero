#include "storage.h"
#include "../parallel/kokkos_host.h"
#include "../aero/partition_execution.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../parallel/device_arrays.h"
#include "../parallel/device_work.h"
#endif
#include <algorithm>
#include <chrono>
#include <iostream>

namespace {
using namespace aero;
using Clock=std::chrono::steady_clock; // Монотонные часы для полного пакета запусков.

// Четыре режима отделяют стоимость слоя от времени обычного шага газа.
enum class Mode { Layer, Gas, Separate, Combined };
// Замер возвращает микросекунды на запуск и контрольную сумму итогового состояния.
struct Result {
    double us;          // Медиана длительности одного шага.
    std::uint64_t hash; // Свёртка всех битов решения в порядке узлов.
};

// Меняем dt на каждом шаге. Для обоих способов задаём один и тот же граф
// с шестью площадками на узел и одни и те же ненулевые потоки.
Result measure(bool device,bool cached,bool repeated,MeshIndex count,Mode mode,unsigned fraction=1) {
    using namespace partition_detail;
    sponge::Storage layer;
    const bool stage=mode!=Mode::Layer;
    std::vector<double> volume(stage ? count : 0,1.);
    std::vector<Index> offsets(stage ? count+1 : 0);
    std::vector<residual_detail::OrientedFace> sides(stage ? count*6 : 0);
    std::vector<EulerFluxResult> flux(stage ? count*3 : 0);
    for (MeshIndex node=0;stage && node<count;++node) {
        offsets[node+1]=6*(node+1);
        for (unsigned j=0;j<3;++j) {
            const MeshIndex stride=MeshIndex(1)<<(6*j);
            const auto face=3*node+j;
            sides[6*node+2*j]=residual_detail::OrientedFace::outward(face);
            sides[6*node+2*j+1]=residual_detail::OrientedFace::inward(3*((node+count-stride)%count)+j);
            for (unsigned c=0;c<5;++c) flux[face].flux[c]=.001*double((face+c)%7);
        }
    }
    std::vector<double> state(5*count),reference(5*count);
    std::vector<EulerState> gas(cached && !device ? count : 0);
    for (MeshIndex i=0;i<count;++i) {
        const double x=double((repeated ? i%64 : i)+1)/double(repeated ? 64 : count);
        if (i>=count-count/fraction) {
            layer.slots.push_back(i);
            layer.rates.push_back(8.*x*x*x);
        }
        for (unsigned j=0;j<5;++j) {
            reference[5*i+j]=j==4 ? 3. : j==0 ? 1. : .05*j;
            state[5*i+j]=reference[5*i+j]+.001*double(1+i%17);
        }
    }
    sponge::Update op{};
    op.width=5;
    op.gamma=1.4;
    layer.index_rows(count,mode==Mode::Combined);
    op.slots=layer.slots.data();
    op.field={layer.rates.data(),reference.data(),device};
    op.state=state.data();
    op.gas=cached ? gas.data() : nullptr;
    Grid grid{};
    Index bad=~Index(0);
    grid.bad=&bad;
    grid.geometry.dim=3;
    grid.geometry.options.gamma=op.gamma;
    grid.owned_count=count;
    grid.geometry.offsets=offsets.data();
    grid.geometry.incidence=sides.data();
    grid.volumes=volume.data();
    grid.flux=flux.data();
    if (!layer.blocks.empty()) grid.absorption.blocks=layer.blocks.data();
#ifdef AERO_WITH_KOKKOS_GPU
    gpu::DeviceArrays memory;
    if (device) {
        memory.device=0;
        op.slots=memory.upload(layer.slots);
        op.field.rates=memory.upload(layer.rates);
        op.state=memory.upload(state);
        op.field.reference=memory.upload(reference)+5*(count-layer.count);
        if (cached) op.gas=memory.allocate<EulerState>(count);
        grid.geometry.offsets=memory.upload(offsets);
        grid.geometry.incidence=memory.upload(sides);
        grid.volumes=memory.upload(volume);
        grid.flux=memory.upload(flux);
        grid.bad=memory.allocate<Index>(1,&bad);
        grid.absorption.blocks=memory.upload(layer.blocks);
    }
#endif
    grid.absorption.field=op.field;
    grid.state=op.state;
    grid.geometry.packed.gas=op.gas;
    const auto formula=explicit_detail::first_euler_stage();
    const bool separate=mode==Mode::Layer || mode==Mode::Separate;
    // Время ожидания очереди учитываем один раз за пакет, без синхронизации каждого ядра.
    const auto batch=[&](unsigned steps) {
        for (unsigned k=0;k<steps;++k) {
            op.dt=.0001*(1.+.01*k);
#ifdef AERO_WITH_KOKKOS_GPU
            if (device) {
                if (stage) device_work::check(device_work::aero_device_owned_stage(grid,formula,op.dt,StageSave::None));
                if (separate) device_work::check(device_work::aero_device_sponge(op,layer.count));
                continue;
            }
#endif
            if (stage) advance_rows<false>(host_parallel::Execution(),grid,formula,op.dt,StageSave::None,nullptr,nullptr);
            if (separate) row_loop::for_indices(host_parallel::Execution(),"Aero: sponge layer",layer.count,op);
        }
#ifdef AERO_WITH_KOKKOS_GPU
        if (device) gpu::checked(gpu::wait(nullptr));
#endif
    };
    batch(4);
    const unsigned steps=device ? 128 : 24;
    double samples[7];
    for (double& sample:samples) {
        const auto start=Clock::now();
        batch(steps);
        sample=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/steps;
    }
    std::sort(samples,samples+7);
#ifdef AERO_WITH_KOKKOS_GPU
    if (device) {
        gpu::checked(gpu::copy(state.data(),op.state,state.size()*sizeof(double),gpu::Copy::ToHost));
        gpu::checked(gpu::copy(&bad,grid.bad,sizeof(bad),gpu::Copy::ToHost));
    }
#endif
    if (bad!=~Index(0)) throw std::runtime_error("invalid benchmark state");
    // Контрольная сумма всех битов позволяет сравнить разные сборки на одном исполнителе.
    std::uint64_t hash=0;
    for (double x:state) hash=hash*31+double_bits(x);
    return {samples[3],hash};
}
}

// Запускает одни и те же сценарии на хосте и первой доступной карте.
int main() {
    aero::host_parallel::ensure_runtime();
    int devices=0;
#ifdef AERO_WITH_KOKKOS_GPU
    aero::gpu::checked(aero::gpu::count(&devices));
    if (devices) aero::gpu::checked(aero::gpu::select(0));
#endif
    const aero::MeshIndex count=262144;
    for (bool device:{false,true}) if (!device || devices) {
        const char* name=device ? "GPU" : "CPU";
        for (bool cached:{false,true}) for (bool repeated:{true,false}) {
            const auto r=measure(device,cached,repeated,count,Mode::Layer);
            std::cout << name << (cached ? " gas" : " state") << (repeated ? " repeated " : " unique ")
                      << count << " " << r.us << " us  hash=" << r.hash << std::endl;
        }
        const auto plain=measure(device,true,false,count,Mode::Gas);
        for (unsigned fraction:{1u,4u}) {
            const auto separate=measure(device,true,false,count,Mode::Separate,fraction);
            const auto combined=measure(device,true,false,count,Mode::Combined,fraction);
            std::cout << name << " active=" << count/fraction << " gas=" << plain.us << " separate=" << separate.us
                      << " combined=" << combined.us << " us  hashes=" << separate.hash << " " << combined.hash << std::endl;
            if (separate.hash!=combined.hash) throw std::runtime_error("different sponge results");
        }
    }
}
