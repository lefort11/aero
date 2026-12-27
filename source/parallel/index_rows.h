#pragma once
#include "kernel_math.h"
#include "row_loop.h"

namespace aero {
namespace row_loop {
// Строит начала записей по их длинам. Последняя позиция хранит общую длину.
// Вход и выход различны, поскольку Kokkos может читать длины повторно.
template<class Space,class Length> void prefix(const Space& exec,MeshIndex n,Length count,MeshIndex* start) {
    Kokkos::parallel_scan("Aero: index prefix",Range<Space>(exec,0,n+1),
        KOKKOS_LAMBDA(MeshIndex j,MeshIndex& sum,bool final) {
            if (final) start[j]=sum;
            if (j<n) sum+=count(j);
        });
}

// Вариант префикса для таблицы с предварительно подсчитанными длинами строк.
template<class Space> void scan(const Space& exec,MeshIndex n,const MeshIndex* count,MeshIndex* start) {
    prefix(exec,n,KOKKOS_LAMBDA(MeshIndex j){return count[j];},start);
}

// В открытой хеш-таблице занимает ячейку с первым в исходном порядке
// представителем ключа. equal сравнивает текущий элемент с уже записанным.
// Длина capacity строго больше числа вставок, пустая ячейка равна ~0.
template<class Equal>
AERO_HOST_DEVICE inline MeshIndex claim(MeshIndex* table,MeshIndex capacity,MeshIndex hash,
                                       MeshIndex item,Equal equal) {
    constexpr MeshIndex empty=~MeshIndex(0);
    auto slot=hash%capacity;
    for (;;) {
        const auto old=Kokkos::atomic_compare_exchange(table+slot,empty,item);
        if (old==empty || equal(old)) {
            Kokkos::atomic_fetch_min(table+slot,item);
            return slot;
        }
        if (++slot==capacity) slot=0;
    }
}

// Сортирует короткую строку по less, устраняя влияние порядка атомарных вставок.
// Для длинных строк у оси предварительно переставляет записи с большим шагом.
template<class T,class Less> AERO_HOST_DEVICE inline void order(T* data,MeshIndex n,Less less) {
    for (auto gap=n/2;gap;gap/=2) for (auto i=gap;i<n;++i) {
        const auto v=data[i];
        auto j=i;
        while (j>=gap && less(v,data[j-gap])) {data[j]=data[j-gap]; j-=gap;}
        data[j]=v;
    }
}

// Естественный порядок целочисленных индексов в строке.
struct Earlier {
    // Сравнивает два номера без преобразования к знаковому типу.
    AERO_HOST_DEVICE bool operator()(MeshIndex a,MeshIndex b) const {return a<b;}
};


}
}
