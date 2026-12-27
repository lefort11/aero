#pragma once
#include "../mesh/mesh_index.h"
#include <cstddef>
#ifdef AERO_WITH_KOKKOS_GPU
#include "device_arrays.h"
#endif

namespace aero {
// Свободный на время нумерации участок памяти карты. Каждая операция берёт
// копию описателя и продвигает только свой курсор. Владение не передаётся.
struct IndexScratch {
    MeshIndex* data=nullptr; // Начало свободной области GPU.
    std::size_t size=0; // Оставшаяся длина в числах MeshIndex.
#ifdef AERO_WITH_KOKKOS_GPU
    // Отводит count записей T, при наличии input копирует их с хоста.
    // Массив, который не уместился, живёт до освобождения fallback.
    template<class T> T* reserve(gpu::DeviceArrays& fallback,MeshIndex count,const T* input=nullptr) {
        static_assert(alignof(T)<=alignof(MeshIndex) && sizeof(T)%sizeof(MeshIndex)==0,
                      "Unaligned index buffer");
        if (!count) return nullptr;
        const auto width=sizeof(T)/sizeof(MeshIndex);
        if (count>size/width) return fallback.allocate<T>(count,input);
        auto* p=reinterpret_cast<T*>(data);
        data+=count*width;
        size-=count*width;
        if (input) gpu::checked(gpu::copy(p,input,count*sizeof(T),gpu::Copy::ToDevice));
        return p;
    }
#endif
};
}
