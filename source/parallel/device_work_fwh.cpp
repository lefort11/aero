#define AERO_BUILD_DEVICE_WORK
#include "device_execution.h"
#include "device_platform.h"
#include "../../utils/fwh/kernel.h"

namespace aero {
namespace fwh {
namespace {
// Возвращает очередь Kokkos для постановки первого ядра перед параллельным обходом строк.
gpu::native::Stream packet_stream(const device_work::Execution& exec) {
#ifdef KOKKOS_ENABLE_HIP
    return exec.hip_stream();
#else
    return exec.cuda_stream();
#endif
}

// Передаёт значение от соседа с большим на delta номером в пределах 32 потоков.
// Ширина задана явно и для HIP, где аппаратная группа может состоять из 64 потоков.
__device__ inline double neighbor(double value,unsigned delta) {
#ifdef KOKKOS_ENABLE_HIP
    return __shfl_down(value,delta,32);
#else
    return __shfl_down_sync(0xffffffffu,value,delta,32);
#endif
}

// Обрабатывает один блок на пару (группа площадок, микрофон). Собственная
// редукция исключает даже служебный atomicCAS для временных буферов TeamPolicy.
// Каждый поток ведёт своё окно по кадрам. Потоки последней неполной группы
// участвуют в обменах и барьерах с нулевым вкладом. base — номер первой пары.
template<bool Moving>
__global__ void arrival(Integral data,size_t base,size_t width,double* partial) {
    static_assert(group_size==64,"FW-H reduction requires two subgroups of 32");
    const unsigned lane=threadIdx.x;
    const size_t groups=group_count(data.count),task=base+blockIdx.x;
    const size_t m=task/groups,i=(task%groups)*group_size+lane;
    const Span range=data.ranges[m];
    Cursor<Moving> cursor;
    if (i<data.count) cursor.start(data,i,m);
    // Вторая половина блока передаёт первой только четыре суммы. Два барьера
    // отделяют публикацию от чтения и от перезаписи в следующей итерации.
    __shared__ double upper[4];
    for (size_t row=range.first;row<range.end;row+=4) {
        double values[4]={};
        if (i<data.count) {
            for (size_t k=0;k<4 && row+k<range.end;++k)
                values[k]=cursor.value(data,data.times[row+k]);
        }
        for (unsigned delta=16;delta;delta/=2)
            for (unsigned k=0;k<4;++k) values[k]+=neighbor(values[k],delta);
        if (lane==32) for (unsigned k=0;k<4;++k) upper[k]=values[k];
        __syncthreads();
        if (!lane) for (size_t k=0;k<4 && row+k<range.end;++k)
            partial[task*width+row+k-range.first]=values[k]+upper[k];
        __syncthreads();
    }
}

// Обрабатывает пакет data в очереди exec. width задаёт шаг временных сумм partial
// между группами. При сбое запуска исключение передаётся хосту через on_device.
template<bool Moving>
void integrate_packet(const device_work::Execution& exec,Integral data,size_t width,
                      double* partial,double* pressure) {
    const size_t groups=group_count(data.count);
    const size_t teams=groups*data.microphones;
    const size_t limit=65535;
    for (size_t base=0;base<teams;base+=limit) {
        const unsigned league=static_cast<unsigned>(std::min(limit,teams-base));
        arrival<Moving><<<league,group_size,0,packet_stream(exec)>>>(data,base,width,partial);
        const auto status=gpu::native::clear_error();
        if (status!=gpu::native::success) throw std::runtime_error(gpu::native::error_string(status));
    }
    // Каждый поток единолично обновляет один элемент таблицы. Запуски пакетов
    // упорядочены одной очередью, в том числе при перекрытии их интервалов прихода.
    using Range=Kokkos::RangePolicy<device_work::Execution,Kokkos::IndexType<size_t>>;
    Kokkos::parallel_for("FW-H: groups",Range(exec,0,width*data.microphones),
        KOKKOS_LAMBDA(size_t row) {
            const size_t m=row/width,j=row%width;
            const auto range=data.ranges[m];
            if (j>=range.end-range.first) return;
            collect_groups(data,width,partial,pressure,m,range.first+j);
        });
}
}

// Выбирает специализацию по заголовку истории и завершает обе стадии до
// повторного использования буферов вызывающим кодом. Ошибки передаёт на хост.
const char* aero_fwh_integrate(int device,Integral data,size_t width,double* partial,double* pressure) {
    return device_work::on_device(nullptr,[&](const device_work::Execution& exec) {
        if (data.motion.attached()) integrate_packet<true>(exec,data,width,partial,pressure);
        else integrate_packet<false>(exec,data,width,partial,pressure);
        exec.fence();
    },device);
}
}
}
