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

// На CPU слой часто попадает целиком в диапазон одного потока. Раздаём
// блоки по кругу, чтобы у всех потоков была работа и не требовалась общая
// очередь. Короткие диапазоны сохраняют обычную раскладку Kokkos.
template<class Space,class Work>
void schedule_stage(const Space& exec,Index count,const Work& work,std::true_type) {
    constexpr int chunk=1024;
    if (count<Index(chunk)*2*Index(exec.concurrency()))
        return schedule_stage(exec,count,work,std::false_type{});
#ifdef _OPENMP
#pragma omp parallel for schedule(static,chunk)
    for (Index i=0;i<count;++i) work(i);
#else
    schedule_stage(exec,count,work,std::false_type{});
#endif
}

// Запускает поузловое обновление поля на выбранном контексте Kokkos.
template <bool fused, bool absorb, bool dense, bool forward=false, class Space, class Stage>
void advance_stage_rows(const Space& exec, partition_detail::Grid g, Stage stage,
                  double dt, StageSave save, const viscosity::Operator* material, const turbulence::View* sa) {
    // Только для поглощения на хосте распределяем работу по блокам. При вращении
    // сохраняем проверку отказов и обычное разбиение диапазона собственных узлов.
    using Balance=std::integral_constant<bool,absorb && std::is_same<Space,Kokkos::DefaultHostExecutionSpace>::value>;
    schedule_stage(exec,g.owned_count,KOKKOS_LAMBDA(Index k) {
        // У чистой стадии Эйлера нет истории и вязкой проекции стенки.
        const bool valid=forward ?
            update_node<absorb,dense,true>(g,k,explicit_detail::first_euler_stage(),dt,false) :
            advance_owned_node<fused,absorb,dense>(g,k,stage,dt,save,material,sa);
        if (!valid) {
            const Index node=g.owned ? g.owned[k] : k;
            Index code=node;
#ifdef AERO_HAS_ROTATION
            if (std::is_same<Stage,rotation::Stage>::value) {
                code+=g.stage_offset;
                // При переполнении невязки на первом обновлении advance_gas мог
                // ещё не заполнить U_n. Последующие ядра уже стоят в очереди GPU.
                // Они должны читать определённые данные до сообщения об отказе.
                if (fused && save==StageSave::GasAndSa) {
                    const unsigned width=g.geometry.components();
                    for (unsigned c=0;c<width;++c) g.original[k*width+c]=g.state[node*width+c];
                }
            }
#endif
            Kokkos::atomic_fetch_min(g.bad,code);
            return;
        }
        if (!absorb && g.failed_count) {
            const Index node = g.owned ? g.owned[k] : k;
            // На цельной сетке update_node уже получил давление и пометил недопустимый газ.
            const bool ok = !g.owned && g.geometry.packed.gas ? g.geometry.packed.gas[node].density > 0.
                : partition_detail::admissible_node(g.geometry, g.state, node);
            if (!ok) record_failed_node(g, node);
        }
    },Balance{});
}

// Проверяет для всего пакета g, можно ли исключить чтение диффузии и
// подвижной стенки. Направления и ширина газовой строки остаются динамическими.
inline bool inviscid_stage(const Grid& g) {
    if (g.geometry.options.diffusion) return false;
#ifdef AERO_HAS_ROTATION
    if (g.geometry.options.motion.velocity) return false;
#endif
    return true;
}

// Физика стадии и способ нумерации выбираются один раз на пакет g.
// Геометрия задаёт ширину строки независимо от поглощения и движения сетки.
template<bool fused,class Space>
void advance_rows(const Space& exec,const Grid& g,explicit_detail::Stage stage,double dt,
                  StageSave save,const viscosity::Operator* material,const turbulence::View* sa) {
#ifdef AERO_HAS_ROTATION
    // Общий код CPU/GPU. Синус и косинус считаются на хосте до обхода собственных узлов.
    if (g.spin.omega!=0.) {
        const rotation::Stage turn(stage,g.spin,dt);
        return advance_stage_rows<fused,false,false>(exec,g,turn,dt,save,material,sa);
    }
#endif
    if (g.absorption.blocks) {
        // Плотный доступ возможен только на цельной сетке с готовым кэшем газа.
        if (!g.owned && g.geometry.packed.gas) {
            if (!material && !sa && save==StageSave::None && !stage.uses_step_start() && inviscid_stage(g))
                return advance_stage_rows<fused,true,true,true>(exec,g,stage,dt,save,material,sa);
            return advance_stage_rows<fused,true,true>(exec,g,stage,dt,save,material,sa);
        }
        return advance_stage_rows<fused,true,false>(exec,g,stage,dt,save,material,sa);
    }
    advance_stage_rows<fused,false,false>(exec,g,stage,dt,save,material,sa);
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
