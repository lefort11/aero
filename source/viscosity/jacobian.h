#ifndef AERO_VISCOUS_JACOBIAN_H
#define AERO_VISCOUS_JACOBIAN_H
#include "transport.h"
#include "../implicit/edge_jacobian.h"
#include "../implicit/block_layout.h"

namespace aero {
namespace viscosity {
// Узел столбца может входить в несколько элементов и встречаться в одном элементе
// несколькими периодическими копиями. Адреса блоков определяются один раз при старте.
struct ColumnElement {
    MeshIndex code; // Номер ячейки и вершины источника в кодировке AES 8*cell+source.
    MeshIndex block[8]; // Слот CSR либо смещение внутри своего блока, включая метки MPI и compact.
};
constexpr MeshIndex missing_block = static_cast<MeshIndex>(-1);
// Для отброшенной связи пропускаем также её вклад в диагональ. Для чужой
// строки MPI (missing_block) компенсация в собственной диагонали сохраняется.
constexpr MeshIndex omitted_pair = missing_block-1;

// Производная по одной компоненте U=(rho,rho*u,E). thermal обозначает p/rho.
// Сначала дифференцируем переход к примитивным переменным, затем оба коэффициента
// элемента: среднюю вязкость и среднее произведение вязкости на скорость.
struct GasDerivative {
    // Производные примитивных переменных по консервативной компоненте.
    Difference primitive;
    // Производные транспортных коэффициентов.
    Material transport;
    // Временное место группы столбцов, заполняемое перед обходом элементов.
    // Для конструктора с = default CUDA сама определяет доступность на CPU и GPU.
    GasDerivative() = default;
    // Вычисляет производные примитивных и транспортных величин по компоненте состояния.
    AERO_HOST_DEVICE GasDerivative(unsigned dim, const Law& law, const Gas& gas, unsigned variable)
        : primitive{}, transport{} {
        const double thermal = gas.pressure_over_density;
        const double kinetic = variable == 0 ? .5*euler_detail::dot(dim,gas.velocity,gas.velocity) : 0.;
        const double dp = implicit::edge_detail::pressure_column(variable,dim+1,law.gamma,kinetic,gas);
        primitive.thermal = (dp - (variable == 0 ? thermal : 0.)) / gas.density;
        for (unsigned m = 0; m < dim; ++m)
            primitive.velocity[m] = implicit::edge_detail::velocity_column(variable,m,gas);
        // d ln(mu)/d ln(T) для normal равно 1/2; поправка Сазерленда равна S/(T+S).
        const double theta = law.temperature_scale * thermal;
        const double exponent = .5 + law.sutherland_ratio/(theta+law.sutherland_ratio);
        transport.mu = exponent * gas.mu * (primitive.thermal/thermal);
        for (unsigned m = 0; m < dim; ++m)
            transport.mu_velocity[m] = transport.mu*gas.velocity[m] + gas.mu*primitive.velocity[m];
    }
};

// Диагональ стоит первой, остальные столбцы отсортированы. Одинаковый поиск
// используется при подготовке тензора пары и при записи коэффициентов в матрицу.
struct ColumnGraph {
    // Границы списков столбцов по строкам.
    const MeshIndex* offsets;
    // Номера столбцов в выбранной разрядности.
    implicit::IndexList columns;
    // Находит требуемого соседа в строке разреженной матрицы.
    AERO_HOST_DEVICE MeshIndex find_neighbour(MeshIndex row,MeshIndex column) const {
        MeshIndex first=offsets[row]+1;
        const MeshIndex end=offsets[row+1];
        MeshIndex last=end;
        while (first<last) {
            const MeshIndex middle=first+(last-first)/2;
            if (columns[middle]<column) first=middle+1;
            else last=middle;
        }
        return first!=end && columns[first]==column ? first : omitted_pair;
    }
    // После периодической склейки две вершины могут обозначать одну неизвестную.
    // Для остальных проверяем обе строки, чтобы учитывать и одностороннюю связь.
    AERO_HOST_DEVICE bool contains_pair(MeshIndex a,MeshIndex b) const {
        return a!=b && (find_neighbour(a,b)!=omitted_pair || find_neighbour(b,a)!=omitted_pair);
    }
};

// Собирает производные вязкого оператора по столбцам газового состояния.
struct Jacobian {
    // Вязкий оператор в точке линеаризации.
    Operator aes;
    const MeshIndex* offsets;       // Все вхождения каждой неизвестной в элементы.
    const MeshIndex* row_offsets;    // При размещении всей сетки номера узлов равны номерам строк CSR.
    implicit::IndexList column_nodes; // В компактном режиме находим блок по двум узлам в готовом графе.
    // Элементы, участвующие в заполнении столбцов.
    const ColumnElement* elements;
    // Для подвижного графа содержит начало столбцов своего блока по номеру узла.
    // Диагонали адресуются по номеру собственной строки через row_offsets.
    const MeshIndex* local_first;
    Gradient* gradients;            // Геометрическая часть напряжений и теплопереноса по вершинам элемента.
    double* values;                 // Та же CSR-матрица, в которую добавляется конвективный вклад.
    // Количество обрабатываемых значений матрицы.
    MeshIndex value_count;
    implicit::BlockLayout layout;   // Общая с конвекцией адресация коэффициентов Якобиана.
    MeshIndex single_count;         // Длина отдельной области для соседних блоков в mixed-сборке.

    // Градиенты и коэффициенты нужны всем столбцам элемента. Готовим их один раз
    // при фактической сборке матрицы на том состоянии, которое передал Ньютон.
    AERO_HOST_DEVICE void prepare_cell(MeshIndex index) const {
        aes.average_material(index);
        const auto& cell = aes.cells[index];
        aes.stencil.cell_gradients(aes.dim, cell, aes.gas, gradients);
    }
    // Формирует адреса матричных блоков для производных одного элемента.
    AERO_HOST_DEVICE ColumnGraph column_graph() const { return {row_offsets,column_nodes}; }
    // Возвращает производную по компоненте variable узла node с текущим замыканием.
    AERO_HOST_DEVICE GasDerivative derivative_at(MeshIndex node,unsigned variable) const {
        const unsigned dim=aes.dim;
        GasDerivative derivative(dim,aes.law,aes.gas[node],variable);
        if (aes.eddy_nu) {
            // В матрице Ньютона фиксируем ν_t. Производные ρν_t и работы напряжений
            // остаются в блоке газа; в полной невязке Sigma обновляется при каждой пробе.
            const double nu=aes.eddy_nu[node];
            const double dmu=variable==0 ? nu : 0.;
            derivative.transport.mu+=dmu;
            derivative.transport.extra_heat=dmu*(aes.les_pr_ratio-1.);
            for (unsigned m=0;m<dim;++m)
                derivative.transport.mu_velocity[m]+=dmu*aes.gas[node].velocity[m]+
                    nu*aes.gas[node].density*derivative.primitive.velocity[m];
        }
        if(aes.sa.active) {
            // Газовый блок дифференцируем при фиксированной рабочей вязкости.
            // Изменение nu_tilde учитывается повторным решением уравнения SA на итерации.
            const auto& gas=aes.gas[node];
            const double w=aes.sa.w[node], rho_w=gas.density*w, chi=rho_w/gas.mu;
            const double f=turbulence::fv1(chi), slope=3.*f*(1.-f);
            const double dmut=(variable==0 ? w*(f+slope) : 0.)-chi*slope*derivative.transport.mu;
            derivative.transport.mu+=dmut;
            derivative.transport.extra_heat=dmut*(aes.sa.pr_ratio-1.);
            for(unsigned m=0;m<dim;++m) derivative.transport.mu_velocity[m]+=
                dmut*gas.velocity[m]+rho_w*f*derivative.primitive.velocity[m];
        }
        return derivative;
    }

    // Добавляет столбцы начиная с variable по элементам slice. На CPU одна
    // геометрия пары обслуживает весь узловой блок, на GPU компоненты
    // распределены по потокам. Порядок вкладов в каждое число остаётся общим.
    // first_vertex и coordinate_pairs задают начало и геометрию текущей группы.
    template<unsigned capacity=1>
    AERO_HOST_DEVICE void add_column(const GradientSlice& slice, unsigned variable,
                                     MeshIndex first_vertex,CoordinatePairTile coordinate_pairs = {}) const {
        if (slice.first == slice.end) return;
        const MeshIndex node = slice.node;
        const unsigned dim = aes.dim, width = dim+2;
        const unsigned count=capacity==1 ? 1u : width;
        GasDerivative derivatives[capacity];
        for (unsigned c=0;c<count;++c) derivatives[c]=derivative_at(node,variable+c);
        for (MeshIndex k=slice.first; k<slice.end; ++k) {
            // При работе на одной карте связь узел–элемент уже есть в AES.
            // Для MPI храним подготовленные адреса, включая строки соседнего процесса.
            const MeshIndex code=column_nodes ? aes.incidence[k] : elements[k].code;
            const MeshIndex element=code/8;
            const unsigned j=static_cast<unsigned>(code%8);
            const auto& cell=aes.cells[element];
            auto diagonal=column_nodes ? row_offsets[node] : elements[k].block[j];
            if (local_first && diagonal!=missing_block) diagonal=row_offsets[diagonal];
            double balance[capacity][5]{};
            for (unsigned i = 0; i < cell.count; ++i) {
                // После периодической склейки поток между копиями одного узла внутренний.
                if (cell.node[i] == node) continue;
                auto slot=column_nodes ? column_graph().find_neighbour(cell.node[i],node) : elements[k].block[i];
                if (slot == omitted_pair || (slot == missing_block && diagonal == missing_block)) continue;
                if (local_first && slot!=missing_block) slot+=local_first[cell.node[i]];

                // Правило произведения. Меняются разности u и p/rho на паре i,j,
                // а также усреднённые по ВСЕМ вершинам коэффициенты перед градиентами.
                const auto pair=aes.tetra.cells
                    ? PairMetric{coordinate_pairs.get(aes.tetra,element,i,j),aes.stencil.heat(cell,i,j)}
                    : aes.pair_metric(cell,i,j);
                for (unsigned c=0;c<count;++c) {
                    Gradient direct{};
                    add_gradient(dim,pair,aes.tetra.cells && i>j,derivatives[c].primitive,direct);
                    double field[5]{}, coefficient[5]{};
                    aes.material[element].add_flux(dim,direct,field);
                    derivatives[c].transport.add_flux(dim,gradients[cell.first_vertex-first_vertex+i],coefficient);
                    for (unsigned r = 1; r < width; ++r) {
                        const double value = field[r] + coefficient[r]*cell.inverse_count;
                        if (slot != missing_block) layout.view(values,slot,width,false).add(r*width+variable+c,value);
                        balance[c][r] -= value;
                    }
                }
            }
            // Сумма производных внутренней невязки всех строк по U_j равна нулю.
            // В диагонали учитываем также соседние строки, принадлежащие другому рангу.
            if (diagonal != missing_block)
                for (unsigned c=0;c<count;++c) for (unsigned r = 1; r < width; ++r)
                    layout.view(values,diagonal,width,true).add(r*width+variable+c,balance[c][r]);
        }
    }
    // Добавляет производные вязких вкладов в выбранный столбец матрицы.
    template<unsigned capacity=1>
    AERO_HOST_DEVICE void assemble_column(MeshIndex node, unsigned variable) const {
        // Весь столбец сразу. На одной карте список смежных элементов уже есть в AES.
        const IndexArray<MeshIndex> starts = column_nodes ? aes.offsets : IndexArray<MeshIndex>(offsets);
        const GradientSlice slice{node,starts[node],starts[node+1]};
        add_column<capacity>(slice,variable,0);
    }
};

// Подготовка состояния газа для сборки вязкого якобиана на CPU и GPU.
template<class Grid>
struct PrepareJacobianGas {
    // Представление сетки и выходных узловых данных.
    Grid grid;
    // Консервативные переменные текущего состояния в порядке узлов.
    const double* state;
    // Записывает производные величины газа для узла node в буферы сетки.
    AERO_HOST_DEVICE void operator()(MeshIndex node) const { grid.prepare_gas(node,state,nullptr); }
};

// Подготовка ячеечных данных для сборки столбцов матрицы.
template<class Matrix>
struct PrepareJacobianCell {
    // Представление матрицы с рабочими массивами ячеек.
    Matrix matrix;
    // Заполняет промежуточные данные матрицы для ячейки cell.
    AERO_HOST_DEVICE void operator()(MeshIndex cell) const { matrix.prepare_cell(cell); }
};

// Очищает и собирает matrix по состоянию state. Политика assembly выбирает место выполнения и формат хранения.
template<class Assembly>
void assemble_jacobian(const Jacobian& matrix, const double* state, const Assembly& assembly) {
    double* values = matrix.values;
    auto* neighbours = matrix.layout.neighbours;
    assembly.run("Aero: clear viscous matrix", matrix.value_count, KOKKOS_LAMBDA(MeshIndex i) { values[i] = 0.; });
    if (matrix.single_count)
        assembly.run("Aero: clear mixed off-diagonal", matrix.single_count, KOKKOS_LAMBDA(MeshIndex i) { neighbours[i] = 0.f; });
    // На CPU объёмные представления читаются по ссылке. На GPU ядро получает
    // представление по значению вместе с адресами памяти устройства.
    using Grid = typename Assembly::template Capture<Operator>;
    using Matrix = typename Assembly::template Capture<Jacobian>;
    assembly.run("Aero: viscous Jacobian states", matrix.aes.node_count, PrepareJacobianGas<Grid>{matrix.aes,state});
    if (assembly.assemble_compact(matrix)) return;
    assembly.run("Aero: viscous Jacobian gradients", matrix.aes.cell_count, PrepareJacobianCell<Matrix>{matrix});
    assembly.columns(matrix);
}
}
}
#endif
