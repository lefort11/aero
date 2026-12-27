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
    // Для контрольной газовой стадии без слоя нужны только начальные
    // значения. Хранение маски, эталона и скоростей ей не требуется.
    const bool absorb=mode!=Mode::Gas;
    std::vector<double> state(5*count),reference(absorb?5*count:0);
    for (MeshIndex i=0;i<count;++i) {
        const double x=double((repeated ? i%64 : i)+1)/double(repeated ? 64 : count);
        if (absorb && i>=count-count/fraction) {
            layer.slots.push_back(i);
            layer.rates.push_back(8.*x*x*x);
        }
        for (unsigned j=0;j<5;++j) {
            const double value=j==4 ? 3. : j==0 ? 1. : .05*j;
            if (absorb) reference[5*i+j]=value;
            state[5*i+j]=value+.001*double(1+i%17);
        }
    }
    sponge::Update op{};
    op.width=5;
    op.gamma=1.4;
    layer.index_rows(count,mode==Mode::Combined);
    // Как в решателе, завершаем привязку эталона до выделения рабочих
    // массивов. В течение измерения слой владеет ровно одним индексом.
#ifdef AERO_WITH_KOKKOS_GPU
    gpu::DeviceArrays memory;
    if (device) {
        memory.device=0;
        if (absorb) {
            layer.layout(memory,op.width);
            layer.bind_device(reference,op.width);
            std::vector<double>().swap(reference);
        }
    } else
#endif
    if (absorb) layer.bind_host(reference);
    if (absorb) {
        op.field=layer.stage.field;
        layer.select_rows(op,0);
    }
    std::vector<EulerState> gas(cached && !device ? count : 0);
    op.state=state.data();
    op.gas=cached ? gas.data() : nullptr;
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
    grid.absorption=layer.stage;
#ifdef AERO_WITH_KOKKOS_GPU
    if (device) {
        op.state=memory.upload(state);
        if (cached) op.gas=memory.allocate<EulerState>(count);
        grid.geometry.offsets=memory.upload(offsets);
        grid.geometry.incidence=memory.upload(sides);
        grid.volumes=memory.upload(volume);
        grid.flux=memory.upload(flux);
        grid.bad=memory.allocate<Index>(1,&bad);
    }
#endif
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
            if (separate) op.launch(host_parallel::Execution(),layer.count);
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
    const aero::MeshIndex count=262144;
    for (bool device:{false,true}) {
        // Контекст карты нужен только для второй серии. Не держим его
        // рабочий набор одновременно с полным стендом CPU.
        if (device) {
#ifdef AERO_WITH_KOKKOS_GPU
            int devices=0;
            aero::gpu::checked(aero::gpu::count(&devices));
            if (!devices) continue;
            aero::gpu::checked(aero::gpu::select(0));
#else
            continue;
#endif
        }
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
