#pragma once
#include "../parallel/row_loop.h"
#include "transport.h"
#include "convection.h"

namespace aero {
namespace turbulence {
namespace execution {
using row_loop::for_indices;
using residual_detail::Index;
// Запускает общий для CPU и GPU обход строк с выбранным источником частоты SA.
template<bool same_gas,bool from_node_filter,bool staged=false,class Space>
void assemble_sa_rows(const Space& exec,const turbulence::Step& step) {
    // На первом обходе неявного газа сохраняем ротор. Во внутренних итерациях
    // меняется только nu_tilde, поэтому берём уже сохранённый ротор.
    const bool save_rotation=!same_gas && step.keep_gas;
    const auto& transport=step.transport;
    for_indices(exec,"Aero: SA residual",transport.count,KOKKOS_LAMBDA(Index n) {
        // Плитки SA используют общий с газом граф, частота уже подготовлена.
        // Решение о способе чтения принимается один раз перед запуском.
        if (staged) transport.template assemble_sa_row<false,false,false,true,true,true>(n,false);
        else transport.template residual<same_gas,std::is_same<Space,Kokkos::DefaultHostExecutionSpace>::value,
                                         from_node_filter>(n,save_rotation);
    });
}
// На явной стадии готовая частота заменяет только сборку градиента скорости.
// Массовый поток и диагональ зависят от стадии и вычисляются обычным путём.
template<bool same_gas,class Space>
void sa_residual(const Space& exec,const turbulence::Step& step) {
    if (!same_gas && step.transport.tiled_diffusion) assemble_sa_rows<false,true,true>(exec,step);
    else if (!same_gas && step.transport.node_frequency) assemble_sa_rows<false,true>(exec,step);
    else assemble_sa_rows<same_gas,false>(exec,step);
}
// Каждое ребро восстанавливает рабочую вязкость по строкам газового шаблона.
template<class Space>
void convection(const Space& exec, const SaEdgeConvection& edges, MeshIndex count) {
    for_indices(exec,"Aero: reconstructed SA convection",count,edges);
}
// Обновляет коэффициенты диффузии для нового поля nu_tilde. На CPU тот же
// проход заполняет кэш вкладов элементов для последующей сборки строк.
template<class Space>
void refresh_sa_diffusion(const Space& exec, const Step& step) {
    for_indices(exec,"Aero: SA element diffusivity",step.transport.cell_count,
                KOKKOS_LAMBDA(Index e){step.transport.refresh_diffusivity<std::is_same<Space,Kokkos::DefaultHostExecutionSpace>::value>(e);});
}
// Выполняет операцию шага SA. При наличии кэша вкладов вершин заполняет его до обхода строк.
template<class Space>
void apply_step(const Space& exec, const Step& step, Operation op) {
    if (op==Operation::JoinSector || op==Operation::JoinFrozenSector) {
        for_indices(exec,"Aero: SA sector",step.transport.seam_count,KOKKOS_LAMBDA(Index i) {
            step.transport.finish_sector(i,op==Operation::JoinFrozenSector,step.keep_gas);
        });
        return;
    }
    if (op == Operation::FrozenRows) {
        // Между проходами поле уже обменено. Поток высокого порядка фиксирован,
        // а диффузия и диагональ соответствуют промежуточному полю этой итерации.
        refresh_sa_diffusion(exec,step);
        sa_residual<true>(exec,step);
        return;
    }
    if (op == Operation::Residual) {
        if (std::is_same<Space,Kokkos::DefaultHostExecutionSpace>::value && step.transport.sa.diffusion.vertex_contributions)
            for_indices(exec,"Aero: SA element diffusion",step.transport.cell_count,
                        KOKKOS_LAMBDA(Index e){step.transport.diffuse_element(e);});
        sa_residual<false>(exec,step);
        return;
    }
    for_indices(exec,"Aero: SA transport",step.transport.count,KOKKOS_LAMBDA(Index i){step.apply(op,i);});
}
// Выполняет редукцию максимальной величины SA в выбранном пространстве исполнения.
template<class Space>
double sa_norm(const Space& exec,const turbulence::Step& step,turbulence::Norm mode) {
    double norm=0.;
    if (step.transport.count) {
        using Range=row_loop::Range<Space>;
        Kokkos::parallel_reduce("Aero: SA maximum",Range(exec,0,step.transport.count),
            KOKKOS_LAMBDA(Index i,double& best) {
                step.collect_maximum(mode,i,best);
            },Kokkos::Max<double>(norm));
    }
    return norm;
}
// При обновлении газа последовательно пересчитывает диффузию и строки, затем читает норму.
// Все три операции используют существующие массивы текущего шага.
template<class Space>
double measure_norm(const Space& exec, const Step& step, Norm mode, bool refresh) {
    return step.evaluate_norm(mode,refresh,[&] {
        refresh_sa_diffusion(exec,step);
    }, [&] {
        // Сборка строки читает площадки и пары AES. Её запускаем по всем
        // узлам обычным parallel_for, у которого достаточно блоков и на
        // большой сетке. Максимум использует готовые rate и diagonal.
        sa_residual<true>(exec,step);
        return sa_norm(exec,step,turbulence::Norm::Bdf);
    }, [&](turbulence::Norm which) { return sa_norm(exec,step,which); });
}
}
}
}
