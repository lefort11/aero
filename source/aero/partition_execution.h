#pragma once
#include "../parallel/row_loop.h"
#include "partition_kernels.h"

namespace aero {
namespace partition_detail {
using row_loop::for_indices;
// Резервирует место в списке отказавших узлов на активном исполнителе.
KOKKOS_INLINE_FUNCTION void record_failed_node(const partition_detail::Grid& g, Index node) {
    // Место в списке резервирует только отказавший узел. Ёмкость равна числу владельцев.
    const Index slot = Kokkos::atomic_fetch_add(g.failed_count, Index(1));
    g.failed_nodes[slot] = node;
}

// Обычные стадии и GPU сохраняют штатную раскладку потока Kokkos.
template<class Space,class Work>
void schedule_stage(const Space& exec,Index count,const Work& work,std::false_type) {
    for_indices(exec,"Aero: owned nodes",count,work);
}

// На CPU слой часто попадает целиком в диапазон одного потока. Делим
// длинные диапазоны на блоки и отдаём следующий освободившемуся потоку.
template<class Space,class Work>
void schedule_stage(const Space& exec,Index count,const Work& work,std::true_type) {
    constexpr int chunk=512;
    if (count<Index(chunk)*2*Index(exec.concurrency()))
        return schedule_stage(exec,count,work,std::false_type{});
    using Range=Kokkos::RangePolicy<Space,Kokkos::IndexType<Index>,Kokkos::Schedule<Kokkos::Dynamic>>;
    Kokkos::parallel_for("Aero: owned nodes with sponge",Range(exec,0,count).set_chunk_size(chunk),work);
}

// Запускает поузловое обновление поля на выбранном контексте Kokkos.
template <bool fused, unsigned dimension, bool dense, class Space>
void advance_stage_rows(const Space& exec, partition_detail::Grid g, explicit_detail::Stage stage,
                  double dt, StageSave save, const viscosity::Operator* material, const turbulence::View* sa) {
    using Balance=std::integral_constant<bool,dimension!=0 && std::is_same<Space,Kokkos::DefaultHostExecutionSpace>::value>;
    schedule_stage(exec,g.owned_count,KOKKOS_LAMBDA(Index k) {
        if (!advance_owned_node<fused,dimension,dense>(g,k,stage,dt,save,material,sa)) {
            Kokkos::atomic_fetch_min(g.bad, Index(g.owned ? g.owned[k] : k));
            return;
        }
        if (!dimension && g.failed_count) {
            const Index node = g.owned ? g.owned[k] : k;
            // На цельной сетке update_node уже получил давление и пометил недопустимый газ.
            const bool ok = !g.owned && g.geometry.packed.gas ? g.geometry.packed.gas[node].density > 0.
                : partition_detail::admissible_node(g.geometry, g.state, node);
            if (!ok) record_failed_node(g, node);
        }
    },Balance{});
}

#ifdef AERO_HAS_SPONGE
// Доступ к газу известен на весь запуск. На разных процессах MPI нумерация
// собственных строк может различаться, поэтому выбор делаем локально.
template<bool fused,unsigned dimension,class Space>
void advance_sponge_rows(const Space& exec,const Grid& g,explicit_detail::Stage stage,double dt,
                         StageSave save,const viscosity::Operator* material,const turbulence::View* sa) {
    if (!g.owned && g.geometry.packed.gas)
        return advance_stage_rows<fused,dimension,true>(exec,g,stage,dt,save,material,sa);
    advance_stage_rows<fused,dimension,false>(exec,g,stage,dt,save,material,sa);
}
#endif

// Выбор выполняется на хосте перед запуском. Нулевая шаблонная размерность
// оставляет прежнее ядро без чтения маски и без вычисления весов поглощения.
template<bool fused,class Space>
void advance_rows(const Space& exec,const Grid& g,explicit_detail::Stage stage,double dt,
                  StageSave save,const viscosity::Operator* material,const turbulence::View* sa) {
#ifdef AERO_HAS_SPONGE
    if (g.absorption.blocks) {
        if (g.geometry.dim==3) return advance_sponge_rows<fused,3>(exec,g,stage,dt,save,material,sa);
        if (g.geometry.dim==2) return advance_sponge_rows<fused,2>(exec,g,stage,dt,save,material,sa);
        return advance_sponge_rows<fused,1>(exec,g,stage,dt,save,material,sa);
    }
#endif
    advance_stage_rows<fused,0,false>(exec,g,stage,dt,save,material,sa);
}

// Обменивает последовательность типизированных записей. Один индекс передаёт одну полную запись.
template<class Space>
void transfer_records(const Space& exec, const RecordField& field, const MeshIndex* ids, MeshIndex count,
                      const double* input, double* output) {
    const auto copy = KOKKOS_LAMBDA(MeshIndex k) {
        field.copy_record(ids ? ids[k] : k, k, input, output);
    };
    if (std::is_same<Space,Kokkos::DefaultHostExecutionSpace>::value) {
        // На хосте сохраняем исходный порядок записей при совпадении индексов.
        for (MeshIndex k = 0; k < count; ++k) copy(k);
    } else {
        for_indices(exec, "Aero: MPI records", count, copy);
    }
}
}
}
