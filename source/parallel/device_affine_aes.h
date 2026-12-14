#pragma once
#include "row_loop.h"
#include "device_volume_coordinates.h"
#include "../viscosity/transport.h"

namespace aero {
namespace device_work {
namespace affine_aes {
using Geometry = viscosity::AffineHex;
using viscosity::Gradient;
using row_loop::for_indices;
// На каждый элемент назначены 32 исполнителя: восемь вершин для каждой из четырёх компонент.
struct Workspace {
    Geometry metric; // Общая копия коэффициентов одной ячейки для всех её исполнителей.
    // Узловые значения для обработки гексаэдра.
    FixedMatrix<double,4,8> value;
    // Средние компоненты градиента.
    FixedMatrix<double,3,3> mean;
    // Отклонения и соответствующие вклады в вязкую силу.
    FixedMatrix<double,3,4> departure, force;
};
// Командное ядро вязких градиентов аффинного гексаэдра.
template<class Space>
struct Apply {
    // Каждые 32 исполнителя ведут свою ячейку. Соседние ячейки делят одну команду.
    enum : unsigned { lanes = 32, cells_per_team = 8 };
    // Метрики аффинной геометрии.
    const Geometry *geometry;
    // Таблица ячеек в выбранном формате индексов.
    viscosity::CellTable cells;
    // Газовые величины на узлах.
    const viscosity::Gas *gas;
    // Выходной массив градиентов.
    Gradient *gradients;
    const double *pair_heat; // Исходные коэффициенты теплопроводности, общие с диффузией SA.
    // Начальная позиция вершин обрабатываемой плитки.
    MeshIndex first_vertex;
    // Первая ячейка текущей плитки.
    MeshIndex first_cell;
    MeshIndex cell_count; // Число действительных ячеек в текущей плитке.

    // Копируем смежные слова геометрии одним совместным чтением. Копия
    // сохраняет представление каждого double, включая знаки нулевых коэффициентов.
    KOKKOS_INLINE_FUNCTION static void load_metric(const Geometry& source, Geometry& destination, unsigned lane) {
        static_assert(sizeof(Geometry)%sizeof(double)==0,"Affine geometry must contain whole words");
        const auto* from=reinterpret_cast<const unsigned char*>(&source);
        auto* to=reinterpret_cast<unsigned char*>(&destination);
        for (unsigned word=lane; word<sizeof(Geometry)/sizeof(double); word+=lanes)
            ::memcpy(to+word*sizeof(double),from+word*sizeof(double),sizeof(double));
    }

    // При постоянном поле приращения от первого узла точно нулевые.
    KOKKOS_INLINE_FUNCTION static double mean_gradient(const Geometry &g, const double *v, unsigned axis) {
        double sum = 0.;
        for (unsigned i = 1; i < 8; ++i)
            sum += g.basis(axis, i) * (v[i] - v[0]);
        return sum;
    }
    // Вычисляет отклонение значения вершины от аффинного продолжения базового тетраэдра.
    KOKKOS_INLINE_FUNCTION static double departure(const Geometry &g, const double *v, unsigned r) {
        double result = v[4 + r] - v[0];
        for (unsigned k = 1; k < 4; ++k)
            result -= g.interpolation(r, k) * (v[k] - v[0]);
        return result;
    }
    // В маленьком блоке связаны все три компоненты скорости. Для температуры уравнение скалярное.
    KOKKOS_INLINE_FUNCTION static double force(const Geometry &g, const Workspace &w, unsigned component,
                                               unsigned r) {
        double result = 0.;
        for (unsigned s = 0; s < 4; ++s)
            for (unsigned d = 0; d < 3; ++d)
                result += g.stress[Geometry::upper_index(3 * r + component, 3 * s + d, 12)] * w.departure(d, s);
        return result;
    }
    // Распределение по узлам сопряжено интерполяции: четыре веса суммируются в единицу.
    KOKKOS_INLINE_FUNCTION static double scatter(const Geometry &g, const double *f, unsigned i) {
        if (i >= 4)
            return f[i - 4];
        double result = 0.;
        for (unsigned r = 0; r < 4; ++r)
            result -= g.interpolation(r, i) * f[r];
        return result;
    }
    // Вычисляет вклад средних напряжений в поток выбранной вершины.
    KOKKOS_INLINE_FUNCTION double mean_flux(const Geometry &g, const Workspace &w, unsigned m, unsigned i) const {
        double sum = 0.;
        const double dilatation = viscosity::stress_volume_part(w.mean(0,0), w.mean(1,1), w.mean(2,2));
        for (unsigned d = 0; d < 3; ++d) {
            const double stress = w.mean(m, d) + w.mean(d, m) - (d == m ? dilatation : 0.);
            sum += g.basis(d, i) * stress;
        }
        return g.volume * sum;
    }
    // Коэффициенты теплопроводности нужны также уравнению SA. Берём готовые
    // значения из одной общей таблицы и суммируем в исходном порядке вершин.
    // На CPU температуры уже расположены в этом порядке. На GPU все компоненты
    // используют одну перестановку для совместного чтения соседними потоками.
    template<bool original_order=false>
    KOKKOS_INLINE_FUNCTION double heat_flux(const Geometry &g, const viscosity::CellView &cell,
                                            const double *temperature, unsigned i) const {
        const unsigned local = original_order ? i : g.node[i];
        double sum = 0.;
        for (unsigned j = 0; j < 8; ++j)
            if (j != local)
                sum += pair_heat[cell.pair_index(local, j)] *
                       (temperature[original_order ? j : g.ordered[j]] - temperature[i]);
        return sum;
    }
    // Совместно вычисляет градиенты одного гексаэдра потоками команды GPU.
    KOKKOS_INLINE_FUNCTION void operator()(const typename Kokkos::TeamPolicy<Space>::member_type &team) const {
        const unsigned thread = static_cast<unsigned>(team.team_rank());
        const unsigned slot = thread % cells_per_team, tid = thread / cells_per_team, i = tid % 8, m = tid / 8;
        const MeshIndex index = static_cast<MeshIndex>(team.league_rank()) * cells_per_team + slot;
        // Неполная команда участвует во всех барьерах. Лишние исполнители читают
        // последнюю ячейку в свою часть общей памяти и пропускают запись результата.
        const MeshIndex e = first_cell + (index < cell_count ? index : cell_count - 1);
        const auto &cell = cells[e];
        const auto &source = geometry[cell.first_pair / 28];
        const auto local = source.node[i];
        auto *work = static_cast<Workspace *>(team.team_shmem().get_shmem(cells_per_team * sizeof(Workspace)));
        auto &w = work[slot];
        // Для переноса каждая группа из 32 соседних потоков читает одну запись.
        // После барьера соседние исполнители считают одну компоненту разных ячеек.
        const auto read_slot=thread/lanes;
        const auto read_index=static_cast<MeshIndex>(team.league_rank())*cells_per_team+read_slot;
        const auto read_cell=first_cell+(read_index<cell_count ? read_index : cell_count-1);
        load_metric(geometry[cells[read_cell].first_pair / 28],
                    work[read_slot].metric,thread%lanes);
        const auto &g=w.metric;
        const auto &point = gas[cell.node[local]];
        w.value(m, i) = m == 3 ? point.pressure_over_density : point.velocity[m];
        team.team_barrier();
        if (m < 3 && i < 3)
            w.mean(m, i) = mean_gradient(g, w.value.row(m), i);
        if (m < 3 && i >= 4)
            w.departure(m, i - 4) = departure(g, w.value.row(m), i - 4);
        team.team_barrier();
        if (m < 3 && i < 4)
            w.force(m, i) = force(g, w, m, i);
        team.team_barrier();
        if (index >= cell_count) return;
        auto &out = gradients[cell.first_vertex - first_vertex + local];
        if (m == 3)
            out.heat = heat_flux(g, cell, w.value.row(3), i);
        else
            out.stress[m] = mean_flux(g, w, m, i) + scatter(g, w.force.row(m), i);
    }
};
// На CPU один исполнитель обрабатывает ячейку целиком. Последовательные
// фазы используют те же функции, что и отдельные исполнители группы GPU.
template<class Space>
struct CellGradient {
    const Apply<Space> work; // Адреса таблиц, полей и рабочей плитки.

    // Вычисляет средние, отклонения и результат в порядке локальных вершин.
    KOKKOS_INLINE_FUNCTION void operator()(MeshIndex k) const {
        const auto cell = work.cells[work.first_cell+k];
        const auto& g = work.geometry[cell.first_pair / 28];
        Workspace w;
        for (unsigned i = 0; i < 8; ++i) {
            const auto& point = work.gas[cell.node[g.node[i]]];
            for (unsigned m = 0; m < 3; ++m) w.value(m,i) = point.velocity[m];
            w.value(3,g.node[i]) = point.pressure_over_density;
        }
        for (unsigned m = 0; m < 3; ++m) {
            for (unsigned i = 0; i < 3; ++i) w.mean(m,i) = work.mean_gradient(g,w.value.row(m),i);
            for (unsigned r = 0; r < 4; ++r) w.departure(m,r) = work.departure(g,w.value.row(m),r);
        }
        // На CPU заранее известные номера строк позволяют компилятору
        // вычислить индексы верхнего треугольника до входа в цикл по сетке.
#if defined(__GNUC__) && __GNUC__ >= 8 && !defined(__CUDACC__)
#pragma GCC unroll 3
#endif
        for (unsigned m = 0; m < 3; ++m)
#if defined(__GNUC__) && __GNUC__ >= 8 && !defined(__CUDACC__)
#pragma GCC unroll 4
#endif
            for (unsigned r = 0; r < 4; ++r) w.force(m,r) = work.force(g,w,m,r);
        auto* output = work.gradients + (cell.first_vertex - work.first_vertex);
        // Адреса пар температур не зависят от перестановки опорного тетраэдра.
        // Нумерацию скоростей возвращаем к исходной при записи напряжений.
#if defined(__GNUC__) && __GNUC__ >= 8 && !defined(__CUDACC__)
#pragma GCC unroll 8
#endif
        for (unsigned i = 0; i < 8; ++i) {
            output[i].heat = work.template heat_flux<true>(g,cell,w.value.row(3),i);
            auto& out = output[g.node[i]];
            for (unsigned m = 0; m < 3; ++m)
                out.stress[m] = work.mean_flux(g,w,m,i) + work.scatter(g,w.force.row(m),i);
        }
    }
};

// Запускает последовательную по вершинам специализацию на CPU.
template<class Space>
inline void launch(const Space& exec, const Apply<Space>& kernel, std::true_type) {
    for_indices(exec, "Aero: affine cell gradients", kernel.cell_count, CellGradient<Space>{kernel});
}

// На ускорителе соседние исполнители совместно читают один гексаэдр.
template<class Space>
inline void launch(const Space& exec, const Apply<Space>& kernel, std::false_type) {
    using Kernel = Apply<Space>;
    const auto teams = (kernel.cell_count - 1) / Kernel::cells_per_team + 1;
    const auto policy = Kokkos::TeamPolicy<Space>(exec, static_cast<int>(teams), Kernel::lanes * Kernel::cells_per_team)
        .set_scratch_size(0, Kokkos::PerTeam(Kernel::cells_per_team * sizeof(Workspace)));
    Kokkos::parallel_for("Aero: affine AES", policy, kernel);
}

// Kokkos выделяет рабочие числа только на время обработки одного элемента.
template<class Space>
inline void gradients(const Space &exec, const viscosity::Operator &g, Gradient *output, MeshIndex first_cell,
                      MeshIndex cells, MeshIndex first_vertex) {
    if (g.tetra.cells && first_cell>=g.affine_cells) {
        coordinate_aes::gradients(exec,g,output,first_cell,cells,first_vertex);
        return;
    }
    if (!cells) return;
    const Apply<Space> kernel{g.affine, g.cells, g.gas, output, g.stencil.pair_heat, first_vertex, first_cell, cells};
    launch(exec, kernel, std::is_same<Space,Kokkos::DefaultHostExecutionSpace>{});
}
// Одни и те же границы плиток нужны при сборке невязки и матрицы. Потребитель
// ставит все операции текущей плитки в очередь Kokkos до повторной записи её буферов.
template<class Calculate>
inline void for_tiles(const viscosity::Operator& g,Calculate calculate) {
    for (MeshIndex t=0;t<g.gradient_tile_count;++t) calculate(g.host_gradient_tiles[t]);
}
// Рабочий массив вмещает одну группу гексаэдров. Сначала все её градиенты
// вычисляются на карте, затем потребитель добавляет вклады в невязку или матрицу.
// Последовательность запусков в одном исполнителе Kokkos защищает от перезаписи.
template<class Accumulate,class Space>
inline void for_gradient_tiles(const Space& exec, const viscosity::Operator& g, Accumulate accumulate) {
    for_tiles(g,[&](viscosity::GradientTile tile) {
        gradients(exec, g, g.gradient_cache, tile.first_cell, tile.cells, tile.first_vertex);
        accumulate(tile);
    });
}
}
}
}
