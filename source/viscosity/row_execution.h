#pragma once
#include "../parallel/device_affine_aes.h"
#include "transport.h"
#ifdef AERO_HAS_TURBULENCE
#include "../turbulence/diffusion_geometry.h"
#endif

namespace aero {
namespace viscosity {
namespace execution {
using row_loop::for_indices;
using Index = MeshIndex;
namespace affine_aes = device_work::affine_aes;
namespace coordinate_aes = device_work::coordinate_aes;
// Собирает вязкие производные в блоки пространственной матрицы в памяти выбранного исполнителя.
template<class Space>
struct MatrixAssembly {
    // Хост читает по ссылке, GPU получает описание матрицы по значению.
    template<class T> using Capture = typename std::conditional<std::is_same<Space,Kokkos::DefaultHostExecutionSpace>::value,const T&,T>::type;
    const Space& exec; // Пространство и поток исполнения сборки.
    // Запускает независимые записи матрицы.
    template<class Work>
    void run(const char* name, Index count, const Work& work) const { for_indices(exec,name,count,work); }

    // Каждая пара «узел, переменная» отвечает за собственный столбец.
    void columns(const viscosity::Jacobian& v) const {
        const unsigned width = v.aes.dim + 2;
        for_indices(exec,"Aero: viscous Jacobian columns",v.aes.node_count*width,KOKKOS_LAMBDA(Index k) {
            v.assemble_column(k/width,static_cast<unsigned>(k%width));
        });
    }
    // Собирает столбцы поэлементно для гексаэдров и координатной схемы.
    bool assemble_compact(const viscosity::Jacobian& v) const {
        const auto& aes = v.aes;
        if (!aes.affine && !aes.tetra.cells) return false;
        const unsigned width = aes.dim + 2;
        for_indices(exec,"Aero: Jacobian cell material",aes.cell_count,KOKKOS_LAMBDA(Index e) { aes.average_material(e); });
        if (v.column_nodes && aes.gradient_tile_count) {
            // Разные потоки GPU заполняют разные компоненты столбца. Внутри
            // столбца обходим группы по номеру элемента, как при полной сборке.
            affine_aes::for_tiles(aes,[&](viscosity::GradientTile tile) {
                const auto pairs=coordinate_aes::jacobian_pair_storage(aes,tile);
                if (pairs.pairs) {
                    // В этой же группе площадки тетраэдров идут на напряжения и на производные.
                    coordinate_aes::apply(exec,aes,v.gradients,tile.first_cell,tile.cells,tile.first_vertex,
                                          coordinate_aes::JacobianPairs{pairs,v.column_graph()});
                } else {
                    // При иной геометрии или недостатке свободных строк add_column
                    // по-прежнему получает коэффициенты из представления самой сетки.
                    affine_aes::gradients(exec,aes,v.gradients,tile.first_cell,tile.cells,tile.first_vertex);
                }
                for_indices(exec,"Aero: viscous Jacobian column slices",tile.slices*width,KOKKOS_LAMBDA(Index k) {
                    const auto slice=aes.gradient_slices[tile.first_slice+k/width];
                    v.add_column(slice,static_cast<unsigned>(k%width),tile.first_vertex,pairs);
                });
            });
            return true;
        }
        affine_aes::gradients(exec,aes,v.gradients,0,aes.cell_count,0);
        columns(v);
        return true;
    }
};

#ifdef AERO_HAS_TURBULENCE
// Снимок живёт ровно один обход элементов. Его обновляем и при повторной
// сборке на том же газе, так как предыдущая сборка уже записала невязку.
template<class Space>
void material_in_rows(const Space& exec,const viscosity::Operator& g) {
    for_indices(exec,"Aero: stage material in AES rows",g.node_count,KOKKOS_LAMBDA(Index n){
        g.rows[n].store_material(g.dim,g.gas[n],g.sa.nodal_material[n].eddy_mu);
    });
    // Запуски упорядочены в одном потоке. Сборка строк начнётся только после
    // чтения всех вершин последнего элемента, включая вершины соседних строк.
    for_indices(exec,"Aero: material from AES rows",g.cell_count,KOKKOS_LAMBDA(Index e){
        g.average_material<true>(e);
    });
}

// Для всех элементов группы число вершин хранится в описании оператора.
template<bool with_sa,class Space>
void cell_material(const Space& exec, const viscosity::Operator& g) {
    for_indices(exec,"Aero: turbulent material",g.cell_count,KOKKOS_LAMBDA(Index e){
        g.average_cached_material<with_sa>(e);
    });
}

// Тип замыкания выбираем один раз на стадии, до запуска ядер Kokkos.
template<bool ddes,class Space>
void subgrid(const Space& exec,const viscosity::Operator& g) {
    if (g.node_scale.active) {
        for_indices(exec,"Aero: nodal SGS",g.row_count,KOKKOS_LAMBDA(Index n){g.sample_node<ddes>(n);});
        if (g.uses_node_vtm() && !g.exchange_node_tilt)
            for_indices(exec,"Aero: nodal SLA",g.row_count,KOKKOS_LAMBDA(Index n){g.finish_node_filter(n);});
        return;
    }
    if ((g.affine && g.filter_extents) || g.coordinate_filters)
        for_indices(exec,"Aero: shared AES filter basis",g.cell_count,KOKKOS_LAMBDA(Index e){g.sample_compact_filter<ddes>(e);});
    else if (g.hex_filter.coefficients && std::is_same<Space,Kokkos::DefaultHostExecutionSpace>::value)
        for_indices(exec,"Aero: hexahedral filter",g.cell_count,KOKKOS_LAMBDA(Index e){g.sample_hex<ddes>(e,g.filters);});
    else if (g.hex_filter.coefficients)
        for_indices(exec,"Aero: hexahedral filter",g.cell_count,KOKKOS_LAMBDA(Index e){g.sample_hex<ddes>(e,g.filter_extents);});
    else
        for_indices(exec,"Aero: element filter",g.cell_count,KOKKOS_LAMBDA(Index i){g.sample_les<ddes>(i);});
    // Отдельный короткий обход оставляет регистры большого ядра SA свободными.
    if (!ddes || !std::is_same<Space,Kokkos::DefaultHostExecutionSpace>::value)
        for_indices(exec,"Aero: nodal filter",g.row_count,KOKKOS_LAMBDA(Index i){g.gather_filter<ddes>(i);});
}
#endif
// Собирает компоненты вязкой невязки по размерности газа в операторе.
template<viscosity::Operator::Gradients mode,class Space>
void viscous_rows(const Space& exec, const viscosity::Operator& g) {
    for_indices(exec, "Aero: viscous residual", g.row_count, KOKKOS_LAMBDA(Index node) {
        g.assemble<mode>(node);
    });
}

#ifdef AERO_HAS_TURBULENCE
// После чтения градиентов газом в том же потоке исполнения записываем
// диффузионные вклады SA. Сборка по узлам завершается до новой плитки AES.
template<class Space>
void stage_sa_diffusion(const Space& exec,const Operator& g,const GradientTile& tile) {
    const turbulence::DiffusionTile work{g.gradient_cache,tile.first_cell};
    const double scale=turbulence::diffusion_scale(g.law.gamma,g.law.prandtl);
    for_indices(exec,"Aero: SA vertex diffusion",tile.cells*8,KOKKOS_LAMBDA(Index k) {
        work.prepare(g,k,scale);
    });
    for_indices(exec,"Aero: SA tile rows",tile.slices,KOKKOS_LAMBDA(Index k) {
        work.accumulate(g,g.gradient_slices[tile.first_slice+k]);
    });
}
#endif

// Одним и тем же обходом продолжаем вязкие суммы для всех форм элементов.
template<class Space>
void assemble_tiles(const Space& exec,const Operator& g) {
    affine_aes::for_gradient_tiles(exec,g,[&](viscosity::GradientTile tile) {
        for_indices(exec,"Aero: accumulate AES tile",tile.slices,KOKKOS_LAMBDA(Index k) {
            // Локальное представление ссылается на прежние массивы. Частичную
            // сумму продолжаем с той же границы, включая последнюю неполную плитку.
            g.assemble_slice(g.gradient_slices[tile.first_slice+k],tile.first_vertex);
        });
#ifdef AERO_HAS_TURBULENCE
        if (g.stages_sa_diffusion()) stage_sa_diffusion(exec,g,tile);
#endif
    });
}

// Выполняет фазы AES на имеющихся массивах. Подготовку газа можно пропустить после явной стадии.
template<class Space>
void evaluate(const Space& exec,const Operator& g,const double* state,const EulerState* cached,
              Evaluation phase,bool update_gas) {
#ifdef AERO_HAS_TURBULENCE
    if (phase==Evaluation::FinishNodeFilter) {
        for_indices(exec,"Aero: nodal SLA",g.row_count,KOKKOS_LAMBDA(Index n){g.finish_node_filter(n);});
        return;
    }
#endif
    const viscosity::EvaluationPlan work(phase);
    work.execute(g, update_gas, [&] {
        for_indices(exec,"Aero: viscous gas",g.node_count,KOKKOS_LAMBDA(Index i) { g.prepare_gas(i,state,cached); });
    }, [&] {
#ifdef AERO_HAS_TURBULENCE
        if (g.c_des==0.) subgrid<false>(exec,g);
        else subgrid<true>(exec,g);
#endif
    }, [&] {
#ifdef AERO_HAS_TURBULENCE
        for_indices(exec,"Aero: SA eddy viscosity",g.node_count,KOKKOS_LAMBDA(Index i){g.prepare_sa_material(i);});
#endif
    }, [&] {
#ifdef AERO_HAS_TURBULENCE
        if (g.material_in_rows && work.rows) {
            material_in_rows(exec,g);
        } else if (g.material_nodes) {
            if (g.sa.active) cell_material<true>(exec,g);
            else cell_material<false>(exec,g);
        }
        else
#endif
            for_indices(exec,"Aero: viscous material",g.cell_count,KOKKOS_LAMBDA(Index e){g.average_material(e);});
    }, [&](bool reuse_gradients) {
        using Mode=viscosity::Operator::Gradients;
        if (g.gradient_tile_count) {
            assemble_tiles(exec,g);
        } else if (g.element_order) {
            if (!reuse_gradients)
                affine_aes::gradients(exec,g,g.gradient_cache,0,g.cell_count,0);
            if (g.tetra.cells && !g.tetra.all_hex)
                viscous_rows<Mode::MixedElement>(exec,g);
            else
                viscous_rows<Mode::Element>(exec,g);
        } else if (!g.gradient_cache)
            viscous_rows<Mode::Direct>(exec,g);
        else if (reuse_gradients)
            viscous_rows<Mode::Reuse>(exec,g);
        else
            viscous_rows<Mode::Save>(exec,g);
    });
}
}
}
}
