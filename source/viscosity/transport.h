#ifndef AERO_VISCOUS_TRANSPORT_H
#define AERO_VISCOUS_TRANSPORT_H
#include "affine_hex.h"
#include "volume_coordinates.h"
#include "mean_area.h"
#include "../parallel/modules.h"
#ifdef AERO_HAS_TURBULENCE
#include "../turbulence/sa.h"
#include "../turbulence/nodal_filter.h"
#include "../turbulence/hex_filter.h"
#include "../turbulence/subgrid/node_scale.h"
#endif

namespace aero {
namespace viscosity {
// Внутри шага BDF скаляр SA уточняется при фиксированном газе. Этап указывает,
// какие данные устарели и нужно ли уже собирать газовую невязку.
enum class Evaluation { Full, CurrentMaterial, LesClosure, DdesGasOnly, FilterOnly, BeforeSaIterations, AfterSaUpdate, AfterSaFixedGas, RowsOnly, FinishNodeFilter };
// Один план для CPU и GPU. Газ может уже быть подготовлен сборкой конвективного
// потока. Здесь определяем, какие действия выполнить после получения газа.
struct EvaluationPlan {
    bool filter=false;          // Вычислить подсеточный масштаб и завершить фазу.
    bool sa_material=false;     // Обновить узловую вязкость из нового решения SA.
    bool cell_material=false;   // Усреднить свойства газа по вершинам элемента.
    bool rows=false;            // Добавить вязкие потоки в строки невязки.
    bool reuse_gradients=false; // Внутри итераций SA поле газа осталось прежним.

    // Выбирает нужные стадии вязкого вычисления по запрошенному режиму.
    explicit EvaluationPlan(Evaluation phase) {
#ifdef AERO_HAS_TURBULENCE
        if (phase==Evaluation::DdesGasOnly) return;
        if (phase==Evaluation::LesClosure || phase==Evaluation::FilterOnly) {
            filter=true;
            return;
        }
        sa_material=phase==Evaluation::AfterSaUpdate || phase==Evaluation::AfterSaFixedGas;
#endif
        cell_material=phase!=Evaluation::RowsOnly;
        rows=phase!=Evaluation::BeforeSaIterations;
        reuse_gradients=phase==Evaluation::AfterSaFixedGas;
    }
    // Порядок фаз общий; исполнители сохраняют свои обходы, плитки и кэширование.
    template<class Grid, class Gas, class Filter, class Sa, class Material, class Rows>
    void execute(const Grid& grid, bool update_gas, const Gas& gas, const Filter& evaluate_filter,
                 const Sa& update_sa, const Material& material, const Rows& assemble_rows) const {
        if (update_gas) gas();
#ifdef AERO_HAS_TURBULENCE
        if (filter && !grid.skip_ddes_filter) evaluate_filter();
        if (sa_material) update_sa();
#else
        (void)grid; (void)evaluate_filter; (void)update_sa;
#endif
        if (cell_material) material();
        if (rows) assemble_rows(reuse_gradients);
    }
};

// Узловые скорость, плотность, отношение p/rho и динамическая вязкость.
struct Gas {
    // Скорость, отношение давления к плотности, плотность и вязкость.
    double velocity[3], pressure_over_density, density, mu;
};
// Осреднённые коэффициенты переноса и взвешенная вязкостью скорость элемента.
struct Material {
    double mu, mu_velocity[3]; // Средние по вершинам исходного элемента, формула (48).
#ifdef AERO_HAS_TURBULENCE
    double extra_heat; // Разность коэффициентов тепла и импульса при разных Pr и Pr_t.
#endif
    // Напряжения дают поток импульса, а их работа и теплопроводность — поток энергии.
    AERO_HOST_DEVICE void add_flux(unsigned dim, const Gradient& gradient, double* flux) const {
        add_components(dim,gradient,flux+1,flux[dim+1]);
    }
    // Энергия накапливается в отдельной переменной, поэтому её позицию в
    // строке определяем по сетке только на входе и на выходе из обхода.
    AERO_HOST_DEVICE void add_components(unsigned dim,const Gradient& gradient,
                                         double* momentum,double& energy) const {
        double heat = mu;
#ifdef AERO_HAS_TURBULENCE
        heat += extra_heat;
#endif
        energy += heat * gradient.heat;
        // Три места соответствуют вместимости вектора. Число активных
        // компонент всегда читается из сетки, один и тот же цикл для всех задач.
        for (unsigned m=0;m<3;++m) if (m<dim) {
            momentum[m] += mu * gradient.stress[m];
            energy += mu_velocity[m] * gradient.stress[m];
        }
    }
};
// Вязкая невязка одного узла и вклад диффузии в ограничение CFL.
struct Row {
    // Вязкие вклады в уравнения газа и оценка ограничения CFL.
    double residual[5], cfl_rate;

#ifdef AERO_HAS_TURBULENCE
    // До сборки невязки строка свободна. Кладём рядом шесть исходных множителей
    // для осреднения по элементам. Порядок операций с ними остаётся прежним.
    AERO_HOST_DEVICE void store_material(unsigned dim,const Gas& point,double eddy_mu) {
        for (unsigned m=0;m<3;++m) if (m<dim) residual[m]=point.velocity[m];
        residual[3]=point.density;
        residual[4]=point.mu;
        cfl_rate=eddy_mu;
    }
    // Восстанавливает только нужные осреднению поля газа, без пересчёта вязкости.
    AERO_HOST_DEVICE Gas material_gas(unsigned dim) const {
        Gas point{};
        for (unsigned m=0;m<3;++m) if (m<dim) point.velocity[m]=residual[m];
        point.density=residual[3];
        point.mu=residual[4];
        return point;
    }
    // Временное значение до записи оценки шага в эту же строку.
    AERO_HOST_DEVICE double material_eddy_mu() const { return cfl_rate; }
#endif
};
// В компактном неявном расчёте газ и вязкие строки занимают соседние части
// буфера потоков. Между сборками этот же участок используется решателем СЛАУ.
struct FlowScratch {
    // Рабочие узловые параметры газа.
    Gas* gas;
    // Выходные строки вязкого остатка.
    Row* rows;
};
// Безразмерные параметры молекулярной вязкости и теплопроводности.
struct Law {
    // Показатель адиабаты, температурный масштаб, обратное число Рейнольдса, число Прандтля и параметр Сазерленда.
    double gamma, temperature_scale, inverse_reynolds, prandtl, sutherland_ratio;
    // Масштабы: rho_inf = U_inf = 1. При T = T_inf получаем mu = 1/Re для обоих законов.
    AERO_HOST_DEVICE double dynamic_viscosity(double p_over_rho) const {
        const double theta = temperature_scale * p_over_rho;
        const double normal = ::sqrt(theta) * inverse_reynolds;
        return sutherland_ratio == 0. ? normal : normal * (theta / (theta + sutherland_ratio)) * (1. + sutherland_ratio);
    }
};
// Адреса принадлежат одному исполнителю. Те же три операции выполняются на CPU и в Kokkos на GPU.
struct GradientSlice {
    MeshIndex node,first,end; // Какие вхождения текущего узла принадлежат группе элементов.
};
// Срез содержит только номера; общий формат сохраняется при превышении UINT32_MAX.
struct GradientSlice32 {
    // Короткие номер узла и границы диапазона вкладов.
    std::uint32_t node,first,end;
    // Общий тип записи после расширения индексов.
    using View=GradientSlice;
    // Проверяет оба конца диапазона и номер узла независимо.
    static bool fits(GradientSlice s) { return s.node<=UINT32_MAX && s.first<=UINT32_MAX && s.end<=UINT32_MAX; }
    // Копирует проверенный диапазон в короткую запись.
    static GradientSlice32 pack(GradientSlice s) {
        return {static_cast<std::uint32_t>(s.node),static_cast<std::uint32_t>(s.first),static_cast<std::uint32_t>(s.end)};
    }
    // Сохраняет исходные номера больших таблиц.
    AERO_HOST_DEVICE static GradientSlice view(GradientSlice s) { return s; }
    // Восстанавливает широкие номера перед обходом диапазона.
    AERO_HOST_DEVICE static GradientSlice view(GradientSlice32 s) { return {s.node,s.first,s.end}; }
};
// Диапазоны элементов, срезов и вершин группы вычисления градиентов.
struct GradientTile {
    MeshIndex first_cell,cells,first_slice,slices,first_vertex; // Начало градиентов группы в общей нумерации.
};
// Представление геометрии и материалов для вычисления вязких и турбулентных вкладов.
struct Operator {
    bool collect_cfl=true; // Оценка диффузионного шага нужна на принятом слое и в неявных итерациях.
    // Число направлений производной.
    unsigned dim;
    // Параметры молекулярного переноса.
    Law law;
#ifdef AERO_HAS_TURBULENCE
    // Состояние рабочего уравнения SA.
    turbulence::View sa;
    // Параметры подсеточной модели.
    turbulence::LesSettings les;
    turbulence::NodeScale node_scale; // Геометрия подсеточных масштабов узлов газовой сетки.
    bool exchange_node_tilt; // На нескольких рангах перед осреднением VTM требуется обмен.
    bool material_in_rows=false; // На явной стадии можно занять строки до начала сборки AES.
    // Проверяет, требуется ли датчик наклона вихря для выбранного масштаба.
    AERO_HOST_DEVICE bool uses_node_vtm() const {
        return les.scale==turbulence::Scale::Sla && les.switch_on_vtm;
    }
    // Возвращает свободный слой явной схемы для частоты производства SA.
    // Узловой фильтр и полная строка SA используют одну геометрию, скорости и объём.
    // Осевые строки пропускают нулевые компоненты. В MPI потребителями
    // являются только владельцы узлов, у них обе сборки обходят всю строку.
    // Отдельная frequency означает, что предыдущий слой принадлежит неявному шагу.
    AERO_HOST_DEVICE double* explicit_ddes_frequency() const {
        if (!sa.active || !(c_des>0.) || !node_scale.active || skip_ddes_filter
            || sa.axis_faces || sa.frequency) return nullptr;
        return sa.previous;
    }
    // Сразу после чтения вязких градиентов та же плитка может принять вклады SA.
    // Нужны полные строки владельцев, общий граф газа и свободные rate и diagonal.
    // У неявной схемы frequency занята, а у явной без узлового фильтра нет снимка.
    bool stages_sa_diffusion() const {
        return material_in_rows && gradient_tile_count && !sa.face_rows && explicit_ddes_frequency();
    }
    // Предвычисленные метрики элементов для фильтра.
    const turbulence::FilterCell* filters;
    const turbulence::FilterExtent* filter_extents; // Для упакованного GPU-фильтра нужны только размеры и координаты.
    const turbulence::FilterLengths* coordinate_filters; // При общей сетке точки уже доступны в tetra.position.
    MeanAreaTable mean_areas; // Интегралы градиентов фильтра по координатам вершин ячейки.
    // Соответствие элементов записям метрик.
    const MeshIndex* filter_indices;
    // При явном шаге один узел обслуживает все свои элементы. Вес для
    // напряжений, тепла и работы напряжений меняется только вместе с полем узла.
    struct NodalMaterial {
        // Динамическая вязкость, добавка теплопереноса, взвешенная скорость и скалярная диффузия.
        double mu, extra_heat, mu_velocity[3], scalar_diffusion;
    };
    // Кэш коэффициентов материала по узлам.
    NodalMaterial* material_nodes;
    // Номера вершин для чтения кэша.
    const std::uint32_t* material_vertices;
    // Количество вершин в элементе выбранного типа.
    unsigned vertices_per_cell;
    // В этой таблице GPU одинаковые вершины 32 соседних элементов лежат рядом.
    static constexpr unsigned material_lanes = 32;
    // Упакованные данные гексаэдрального фильтра.
    turbulence::HexFilterData hex_filter;
    // Короткие номера вершин прямоугольных ячеек.
    const std::uint32_t* box_nodes;
    // Шаги адресации узлов прямоугольных ячеек.
    MeshIndex box_stride,box_pitch;
    // Объёмы элементов для узлового фильтра.
    const double* les_volumes;
    // Рабочие данные LES по элементам.
    turbulence::LesSample* samples;
    double* eddy_nu; // Значения ν_t в узлах, включая копии с соседних процессов.
    double les_pr_ratio, c_des; // c_des положителен только для гибридной модели SA-DDES.
    // Признаки постоянного масштаба DDES и возможности пропуска фильтра.
    bool fixed_ddes_length, skip_ddes_filter;
    double* cell_gradient_norm; // Объёмно-взвешенная норма градиента скорости для защиты слоя DDES.
    const unsigned char* no_slip; // Маска узлов неподвижной стенки AES.
    // При dim < 3 у градиента скорости есть нулевое сингулярное число.
    // Вязкость Sigma тождественно равна нулю на каждом узле при любом масштабе.
    AERO_HOST_DEVICE bool computes_les() const {
        return (dim==3 || c_des>0.) && les.scale!=turbulence::Scale::Off;
    }
    // Вычитаем скорость первой вершины до умножения на градиент базисной функции.
    // Так постоянная скорость даёт точный ноль даже на сильно искажённом элементе.
    // Максимум модуля компоненты нужен только для фильтра с направлением по ротору.
    template<class Geometry>
    AERO_HOST_DEVICE static void read_basis(const Geometry& geometry,unsigned vertex,unsigned dimension,double* basis) {
        for (unsigned j=0;j<dimension;++j) basis[j]=geometry.basis(vertex,j);
    }
    // Вычитаем скорость первой вершины до умножения на градиент базисной функции.
    // Так постоянная скорость даёт точный ноль даже на сильно искажённом элементе.
    // Максимум модуля компоненты нужен только для фильтра с направлением по ротору.
    AERO_HOST_DEVICE static void read_basis(const MeanAreaBasis& geometry,unsigned vertex,unsigned,double* basis) {
        geometry.read(vertex,basis);
    }
    // Вычисляет средний по элементу градиент скорости.
    template<class Geometry,class Index>
    AERO_HOST_DEVICE double mean_velocity_gradient(const Geometry& geometry,Index nodes,unsigned stride,
                                  unsigned count,turbulence::VelocityGradient& grad) const {
        const unsigned dimension=dim;
        const bool directional=les.directional();
        const auto& origin=gas[nodes[0]];
        double speed=0.;
        if (directional) for (unsigned i=0;i<dimension;++i) speed=::fmax(speed,::fabs(origin.velocity[i]));
        for (unsigned k=1;k<count;++k) {
            const auto& point=gas[nodes[k*stride]];
            double basis[3];
            read_basis(geometry,k,dimension,basis);
            for (unsigned i=0;i<dimension;++i) {
                if (directional) speed=::fmax(speed,::fabs(point.velocity[i]));
                const double jump=point.velocity[i]-origin.velocity[i];
                for (unsigned j=0;j<dimension;++j) grad(i, j)+=jump*basis[j];
            }
        }
        return speed;
    }
    // Вычисляет элементный вклад замыкания LES для последующего узлового осреднения.
    template<bool ddes>
    AERO_HOST_DEVICE void sample_les(MeshIndex e) const {
        const auto& cell=cells[e];
        const auto& geometry=filters[filter_indices[e]];
        turbulence::VelocityGradient grad{};
        const double speed=box_nodes ? geometry.rectangular_gradient(box_nodes+e*box_pitch,box_stride,gas,les.directional(),grad)
                               : mean_velocity_gradient(geometry,cell.node,1,cell.count,grad);
        finish_sample<ddes>(e,geometry,cell.count,dim,grad,speed,
                            geometry.gradient_sum,geometry.volume*cell.inverse_count);
    }
    // Средние производные здесь те же, что использованы для линейной части AES.
    // Возвращаем номер вершины в порядке сетки: порядок суммирования модели сохраняется.
    struct AffineBasis {
        // Метрики активной аффинной ячейки.
        const AffineHex& cell;
        // Возвращает компоненту градиента локальной базисной функции.
        AERO_HOST_DEVICE double basis(unsigned i,unsigned axis) const { return cell.basis(axis,cell.ordered[i]); }
    };
    // Представление постоянных средних градиентов тетраэдрального элемента.
    struct TetraBasis {
        // Средние градиенты для тетраэдрального базиса.
        const MeanGradient& cell;
        // Возвращает компоненту градиента локальной базисной функции.
        AERO_HOST_DEVICE double basis(unsigned i,unsigned axis) const { return cell.basis[i][axis]; }
    };
    // Фильтр получает те же относительные координаты, что при подготовке AES.
    // Геометрические номера берутся до периодической склейки; прикладная
    // модель читает один и тот же диаметр при обеих раскладках памяти.
    struct CoordinateFilter {
        // Размеры элемента, участвующие в оценке фильтра.
        const turbulence::FilterLengths& shape;
        // Исходные координаты узлов.
        const Coordinate* positions;
        // Связность ячейки в координатном представлении.
        VolumeCellView cell;
        // Характерная длина по объёму.
        double vol_length;
        // Возвращает координаты вершины относительно опорной точки элемента.
        AERO_HOST_DEVICE Coordinate relative(unsigned i) const {
            return positions[cell.vertex[i]]-positions[cell.vertex[0]];
        }
        // Возвращает координаты локальной вершины фильтра.
        AERO_HOST_DEVICE Coordinate point(unsigned i) const {
            if (!shape.diagonals) return relative(i);
            const unsigned pair=shape.longest_pairs[i];
            return relative(pair/8)-relative(pair%8);
        }
        // Возвращает диагональ элемента для оценки размера фильтра.
        AERO_HOST_DEVICE Coordinate long_diagonal(unsigned k) const { return shape.diagonal(*this,k); }
        // Возвращает квадрат длины геометрического масштаба.
        AERO_HOST_DEVICE double length_squared(turbulence::Scale scale,unsigned count,const Coordinate& axis) const {
            return shape.squared(*this,scale,count,axis);
        }
    };
    // Вычисляет элементные параметры по компактной геометрии AES.
    template<bool ddes,class Basis,class Extent>
    AERO_HOST_DEVICE void sample_compact_cell(MeshIndex e,const Basis& basis,const Extent& extent,
                                            const turbulence::FilterLengths& sizes) const {
        turbulence::VelocityGradient gradient{};
        const auto cell=cells[e];
        // В плитке номера одинаковых локальных вершин соседних гексаэдров лежат
        // подряд. Модель и порядок обхода узлов общие с обычной связностью AES.
        const auto& table=hex_filter;
        const double speed=table.nodes ?
            mean_velocity_gradient(basis,table.nodes+table.first(e,8),table.lanes,8,gradient) :
            mean_velocity_gradient(basis,cell.node,1,cell.count,gradient);
        finish_sample<ddes>(e,extent,cell.count,dim,gradient,speed,sizes.gradient_sum,sizes.volume*cell.inverse_count);
    }
    // Вычисляет вклад фильтра LES/DDES по компактной геометрии.
    template<bool ddes>
    AERO_HOST_DEVICE void sample_compact_filter(MeshIndex e) const {
        const auto shape=filter_indices[e];
        if (coordinate_filters) {
            const auto& sizes=coordinate_filters[shape];
            // На сетке с общими номерами фильтр и AES читают одну связность.
            // Координатный AES может дополнительно иметь периодические копии.
            const auto vertices=affine ? VolumeCellView{{cells[e].node,nullptr},0} : tetra.cells[e];
            const CoordinateFilter extent{sizes,tetra.position,vertices,sizes.vol_length};
            if (affine)
                sample_compact_cell<ddes>(e,AffineBasis{hex_geometry(cells[e])},extent,sizes);
            else if (mean_areas.forms) {
                const MeanAreaBasis basis(mean_areas,tetra,e,cells[e].count,sizes.volume);
                sample_compact_cell<ddes>(e,basis,extent,sizes);
            } else sample_compact_cell<ddes>(e,TetraBasis{tetra.mean[shape]},extent,sizes);
        } else {
            const auto& extent=filter_extents[shape];
            sample_compact_cell<ddes>(e,AffineBasis{hex_geometry(cells[e])},extent,extent);
        }
    }
    // Для компактной таблицы известны все размеры: восемь вершин и три направления.
    // Градиент и формула модели те же, что на смешанной сетке.
    template<bool ddes,class Shape>
    AERO_HOST_DEVICE void sample_hex(MeshIndex e,const Shape* shapes) const {
        const auto& table=hex_filter;
        const auto* nodes=table.nodes+table.first(e,8);
        const auto* column=table.coefficients+table.first(e,turbulence::HexFilterData::Coefficients);
        const turbulence::PackedHexFilter<Shape> geometry{column,table.lanes,shapes,filter_indices,e,
                column[turbulence::HexFilterData::VolumeLength*table.lanes]};
        turbulence::VelocityGradient grad{};
        const double speed=mean_velocity_gradient(geometry,nodes,table.lanes,8,grad);
        finish_sample<ddes>(e,geometry,8,3,grad,speed,geometry.value(turbulence::HexFilterData::GradientSum),
                            geometry.value(turbulence::HexFilterData::Volume)*.125);
    }
    // Нормирует накопленные элементные вклады турбулентного замыкания.
    template<bool ddes,class Geometry>
    AERO_HOST_DEVICE void finish_sample(MeshIndex e,const Geometry& geometry,unsigned count,unsigned dimension,
                    turbulence::VelocityGradient& grad,double speed,double gradient_sum,double weight) const {
        // До восьми вкладов в производную и две производные в компоненте ротора.
        // Порог масштабируется как скорость/длина и следует за местной точностью данных.
        const double rotation_floor=(16.*DBL_EPSILON*speed)*gradient_sum;
        turbulence::LesSample result;
        if (ddes) {
            // DDES использует только норму первого порядка. Для обычных скоростей
            // сам квадрат нормы уже даёт безопасный масштаб для всех дальнейших операций.
            double sum=turbulence::gradient_square(grad, dimension);
            double magnitude=1.;
            if (!(sum>1.e-160 && sum<1.e160)) {
                magnitude=turbulence::normalize_gradient(grad);
                sum=turbulence::gradient_square(grad, dimension);
            }
            cell_gradient_norm[e]=weight*(magnitude*::sqrt(sum));
            if (fixed_ddes_length) return;
            result=turbulence::filter_scale(grad,geometry,count,les,magnitude>0. ? rotation_floor/magnitude : 0.);
        } else {
            result=turbulence::evaluate_sigma(grad,geometry,count,les,rotation_floor);
        }
        samples[e]={weight*result.value,weight*result.tilt};
    }
    // Вычисляет узловой масштаб и коэффициенты турбулентного фильтра.
    AERO_HOST_DEVICE turbulence::NodalFilter nodal_filter() const {
        return {offsets,incidence,les_volumes,cell_gradient_norm,samples,no_slip,
                eddy_nu,(skip_ddes_filter || node_scale.active) ? nullptr : sa.ddes,les,c_des,fixed_ddes_length};
    }
#endif
    // Размеры узловых, элементных и рабочих таблиц оператора.
    MeshIndex node_count, cell_count, row_count, vertex_count, neighbour_count;
    // Представление геометрии ячеек.
    CellTable cells;
    CompactTable<GradientSlice,GradientSlice32> gradient_slices; // Сумма в узле продолжается со следующей группы элементов.
    const GradientTile* host_gradient_tiles; // Описание запусков Kokkos читает только CPU.
    // Число плиток вычисления градиентов.
    MeshIndex gradient_tile_count;
    const AffineHex* affine; // Компактный оператор по различным формам гексаэдров.
    MeshIndex affine_cells=0; // Число начальных ячеек с готовой аффинной геометрией.
    VolumeCoordinates tetra;    // При дефиците памяти напряжения восстанавливаются по координатам на карте.
    GradientStencil stencil; // Геометрические данные принадлежат тому же исполнителю, что и поле.
    // Границы списков инцидентности и соответствующие индексы.
    IndexArray<MeshIndex> offsets,incidence;
    // Узловое поле газа в представлении вязкого оператора.
    Gas* gas;
    Gradient* gradient_cache; // Производные в порядке элементов или вхождений в собственные строки.
    bool element_order;      // Все вершины каждого элемента размещаются подряд.
    // Средние транспортные коэффициенты по элементам.
    Material* material;
    // Рабочие строки невязки и оценки CFL.
    Row* rows;

#ifdef AERO_HAS_TURBULENCE
    // На вершину приходится несколько элементов. Функцию демпфирования вычисляем
    // один раз по текущему полю SA. Материал всех соседних элементов читает результат.
    AERO_HOST_DEVICE void cache_material(MeshIndex node,double turbulent_mu,double pr_ratio,double scalar) const {
        const auto& point=gas[node];
        auto& result=material_nodes[node];
        result.mu=point.mu+turbulent_mu;
        result.extra_heat=turbulent_mu*(pr_ratio-1.);
        for (unsigned i=0; i<dim; ++i) result.mu_velocity[i]=result.mu*point.velocity[i];
        result.scalar_diffusion=scalar;
    }
    // Собирает элементные вклады фильтра в узловые значения.
    template<bool ddes>
    AERO_HOST_DEVICE void gather_filter(MeshIndex node) const {
        nodal_filter().gather<ddes>(node);
        if (!ddes && material_nodes) cache_material(node,gas[node].density*eddy_nu[node],les_pr_ratio,0.);
    }
    // Вычисляет градиент, основную длину и местный кинематический VTM в одном узле.
    template<bool ddes>
    AERO_HOST_DEVICE void sample_node(MeshIndex n) const {
        // Sigma имеет нулевую частоту в одном и двух измерениях.
        if (!ddes && dim!=3) {
            eddy_nu[n]=0.;
            if (uses_node_vtm()) node_scale.tilt[n]=0.;
            else if (material_nodes) cache_material(n,0.,les_pr_ratio,0.);
            return;
        }
        if (!(node_scale.volume[n]>0.)) return;
        turbulence::VelocityGradient grad{};
        const double floor=node_scale.gradient(n,dim,gas,grad,ddes ? explicit_ddes_frequency() : nullptr);
        const double magnitude=turbulence::normalize_gradient(grad);
        const turbulence::NodeScale::Extent extent{node_scale,n,dim};
        // Вне зоны пропускаем нормировку вихря и поиск проекций. В первом ряду
        // SLA нужен только наклон вихря, а Extent сразу вернёт объёмную длину.
        const auto sample=node_scale.zone && node_scale.zone[n]==turbulence::NodeScale::Zone::Outside
            ? turbulence::LesSample{node_scale.volume_square(n,dim),0.}
            : turbulence::filter_scale(grad,extent,0,les,magnitude>0. ? floor/magnitude : 0.);
        if (ddes) {
            sa.ddes[n]={c_des*::sqrt(sample.value),magnitude*::sqrt(turbulence::gradient_square(grad,dim))};
        } else {
            eddy_nu[n]=no_slip[n] ? 0. : les.c_sigma*les.c_sigma*sample.value*(magnitude*turbulence::sigma_rate(grad));
        }
        if (uses_node_vtm()) {
            // Величины nu_t и nu имеют одинаковую нормировку. Для SA отношение
            // динамических вязкостей совпадает с отношением кинематических.
            const double turbulent=ddes ? sa.nodal_material[n].eddy_mu : 0.;
            const double molecular=gas[n].mu;
            node_scale.tilt[n]=!ddes || sample.tilt==0. ? sample.tilt :
                turbulent>0. ? sample.tilt*::fmax(1.,.2*molecular/turbulent) : max_finite_double;
        } else if (!ddes && material_nodes) cache_material(n,gas[n].density*eddy_nu[n],les_pr_ratio,0.);
    }
    // Применяет F_KH после обмена узловым датчиком, когда известны все соседи.
    AERO_HOST_DEVICE void finish_node_filter(MeshIndex n) const {
        // На внешнюю длину vol не накладываем F_KH. Для Sigma всё равно
        // заполняем кэш материала той же окончательной вязкостью, что и без SLA.
        if (!node_scale.inside(n)) {
            if (!(c_des>0.) && material_nodes) cache_material(n,gas[n].density*eddy_nu[n],les_pr_ratio,0.);
            return;
        }
        const double factor=turbulence::kh_factor(node_scale.mean_tilt(n),les.f_kh_lim);
        if (c_des>0.) {
            auto& point=sa.ddes[n];
            // В варианте Шура (формула 6) порог epsilon относится к 1-f_d.
            // В защищённом слое остаётся геометрическая длина без множителя F_KH.
            if (les.sla_shield_epsilon>0.) {
                const auto properties=sa.nodal_material[n];
                const double nu=properties.nu+sa.w[n]*properties.damping;
                if (point.protected_fraction(sa.inverse_distance[n],nu,turbulence::kappa)>les.sla_shield_epsilon) return;
            }
            point.grid_length*=factor;
        }
        else {
            eddy_nu[n]*=factor*factor;
            if (material_nodes) cache_material(n,gas[n].density*eddy_nu[n],les_pr_ratio,0.);
        }
    }
    // Обновляет молекулярные и вихревые коэффициенты для переноса SA.
    AERO_HOST_DEVICE void prepare_sa_material(MeshIndex node) const {
        const auto& g=gas[node];
        const double rho_w=g.density*sa.w[node];
        const double damping=turbulence::fv1(rho_w/g.mu);
        const turbulence::View::Material properties{g.mu/g.density,rho_w*damping,damping};
        sa.nodal_material[node]=properties;
        if (material_nodes) cache_material(node,properties.eddy_mu,sa.pr_ratio,g.mu+rho_w);
    }
#endif
    // Определяет, требуется ли подготовка узлового газа для выбранной фазы.
    AERO_HOST_DEVICE bool needs_gas(Evaluation phase) const {
#ifdef AERO_HAS_TURBULENCE
        // Перед вязким потоком LES уже декодировала это состояние для расчёта ν_t.
        if (computes_les()) return phase==Evaluation::LesClosure || phase==Evaluation::DdesGasOnly;
#endif
        return phase==Evaluation::Full || phase==Evaluation::BeforeSaIterations;
    }
    // При наличии готового газа используем давление и скорости, уже вычисленные для
    // конвективного потока. В экономичной раскладке на GPU этого буфера может не быть.
    AERO_HOST_DEVICE void prepare_gas(MeshIndex node, const double* state, const EulerState* cached) const {
        EulerState decoded{};
        if (!cached && euler_state(dim,state+node*(dim+2),law.gamma,&decoded) != EulerStatus::Success)
            decoded.density = 0.;
        const EulerState& primitive = cached ? cached[node] : decoded;
        auto& value = gas[node];
        if (!(primitive.density > 0.)) {
            value = Gas{};
            value.mu = HUGE_VAL;
            return;
        }
        value.density = primitive.density;
        value.pressure_over_density = primitive.pressure / primitive.density;
        value.mu = law.dynamic_viscosity(value.pressure_over_density);
        for (unsigned k = 0; k < dim; ++k) value.velocity[k] = primitive.velocity[k];
#ifdef AERO_HAS_TURBULENCE
        if (sa.active) prepare_sa_material(node);
#endif
    }
    // Для работы напряжений в уравнении энергии усредняем именно произведение mu*u.
    // В режиме staged меняются только адреса чтения. Произведения по-прежнему
    // входят в суммы внутри цикла, в том числе при аппаратном совмещении с прибавлением.
    template<bool staged=false>
    AERO_HOST_DEVICE void average_material(MeshIndex index) const {
        const auto& cell = cells[index];
        const unsigned vertices=cell.count;
        Material average{};
#ifdef AERO_HAS_TURBULENCE
        double molecular_sum=0., working_sum=0.;
#endif
        for (unsigned k = 0; k < vertices; ++k) {
            const auto node=cell.node[k];
#ifdef AERO_HAS_TURBULENCE
            // Обе ветви возвращают ссылку. На прямом пути избегаем временной
            // копии Gas и чтения неиспользуемых компонент в 1D и 2D.
            Gas stored;
            if (staged) stored=rows[node].material_gas(dim);
            const auto& point = staged ? stored : gas[node];
#else
            const auto& point = gas[node];
#endif
            double mu = point.mu;
#ifdef AERO_HAS_TURBULENCE
            if (sa.active) {
                const double working=sa.w[node];
                molecular_sum+=point.mu;
                working_sum+=point.density*working;
                const double turbulent_mu=staged ? rows[node].material_eddy_mu() : sa.nodal_material[node].eddy_mu;
                mu += turbulent_mu;
                // На прямом пути CUDA округляет тепловой вклад до прибавления.
                // Для снимка явно сохраняем эту границу округления: иначе при
                // оптимизации ядра два действия могут слиться в одну инструкцию.
                const double term=turbulent_mu*(sa.pr_ratio-1.);
                if (staged) {
                    const volatile double rounded=term;
                    average.extra_heat+=rounded;
                } else average.extra_heat+=term;
            } else if (eddy_nu) {
                const double turbulent_mu=point.density*eddy_nu[node];
                mu+=turbulent_mu;
                average.extra_heat+=turbulent_mu*(les_pr_ratio-1.);
            }
#endif
            average.mu += mu;
            for (unsigned m=0;m<3;++m) if (m<dim) average.mu_velocity[m] += mu * point.velocity[m];
        }
#ifdef AERO_HAS_TURBULENCE
        if (sa.active) {
            // Газ и SA используют одни вершины. Средние для диффузии SA готовим
            // при том же чтении узлов, что и напряжения и тепловой поток газа.
            const double molecular=molecular_sum*cell.inverse_count;
            if (sa.diffusion.molecular_mean) sa.diffusion.molecular_mean[index]=molecular;
            sa.diffusion.element_mean[index]=molecular+working_sum*cell.inverse_count;
        }
        average.extra_heat *= cell.inverse_count;
#endif
        average.mu *= cell.inverse_count;
        for (unsigned m=0;m<3;++m) if (m<dim) average.mu_velocity[m] *= cell.inverse_count;
        material[index] = average;
    }
#ifdef AERO_HAS_TURBULENCE
    // Среднее берём в исходном порядке вершин. Произведения mu*u уже
    // вычислены при подготовке узла и одинаковы у всех прилегающих элементов.
    template<bool scalar>
    AERO_HOST_DEVICE void average_cached_material(MeshIndex e) const {
        const unsigned lanes=material_lanes, count=vertices_per_cell;
        const auto vertices=material_vertices ?
            IndexArray<MeshIndex>(material_vertices+(e/lanes)*count*lanes+e%lanes) : cells[e].node;
        const unsigned stride=material_vertices ? lanes : 1;
        Material mean{};
        double diffusivity=0.;
        for (unsigned k=0; k<count; ++k) {
            const auto& point=material_nodes[vertices[k*stride]];
            mean.mu+=point.mu;
            mean.extra_heat+=point.extra_heat;
            for (unsigned i=0; i<dim; ++i) mean.mu_velocity[i]+=point.mu_velocity[i];
            if (scalar) diffusivity+=point.scalar_diffusion;
        }
        const double weight=1./count;
        mean.mu*=weight;
        mean.extra_heat*=weight;
        for (unsigned i=0; i<dim; ++i) mean.mu_velocity[i]*=weight;
        if (scalar) sa.diffusion.element_mean[e]=weight*diffusivity;
        material[e]=mean;
    }
#endif
    // Каждую строку записывает только владелец узла. Номер вхождения хранит
    // номер элемента и местный номер его вершины (не больше семи).
    enum class Gradients { Direct, Save, Reuse, Element, MixedElement };
    // Повторяющиеся формы используют одно смещение скалярных весов и один блок.
    AERO_HOST_DEVICE const AffineHex& hex_geometry(const CellView& cell) const {
        return affine[cell.first_pair / 28];
    }
    // Для производной по одной паре не требуется собирать остальные блоки.
    AERO_HOST_DEVICE PairMetric pair_metric(const CellView& cell, unsigned i, unsigned j) const {
        if (affine) return hex_geometry(cell).metric(i, j, stencil.heat(cell,i,j));
        return stencil.metric(dim, cell, i, j);
    }
    // Добавляет вязкие вклады заданного диапазона элементных строк.
    template<Gradients mode>
    AERO_HOST_DEVICE void add_row_range(Row& result,MeshIndex first,MeshIndex end,MeshIndex first_vertex) const {
        // Загружаем уже накопленную часть один раз, в том числе при смене плитки.
        // Индексы хранилища идут подряд, без косвенной адресации локального
        // массива. Энергия всегда расположена сразу за последним импульсом.
        double momentum[3]{},energy=0.;
        for (unsigned m=0;m<3;++m) {
            if (m<dim) momentum[m]=result.residual[1+m];
            if (m+1==dim) energy=result.residual[2+m];
        }
        for (MeshIndex k=first;k<end;++k) {
            const auto entry = incidence[k];
            const auto e = entry / 8;
            const auto& average = material[e];
            const unsigned i = static_cast<unsigned>(entry % 8);
            // При изменении только рабочей вязкости BDF сохраняет точно тот же
            // газ. Меняются средние коэффициенты элемента, но не производные поля.
            // В гексаэдре код вхождения 8*e+i уже равен адресу градиента.
            // На смешанной сетке берём начало списка фактических вершин элемента.
            const auto gradient=mode==Gradients::Element ? gradient_cache[entry-first_vertex] :
                mode==Gradients::MixedElement ? gradient_cache[cells[e].first_vertex+i-first_vertex] :
                mode==Gradients::Reuse ? gradient_cache[k] : stencil.vertex_gradient(dim,cells[e],i,gas);
            if (mode==Gradients::Save) gradient_cache[k]=gradient;
            average.add_components(dim,gradient,momentum,energy);
            if (collect_cfl) {
                double diffusion_mu=average.mu;
#ifdef AERO_HAS_TURBULENCE
                diffusion_mu+=::fmax(0.,average.extra_heat);
#endif
                result.cfl_rate+=diffusion_mu*cells[e].diffusion[i];
            }
        }
        for (unsigned m=0;m<3;++m) {
            if (m<dim) result.residual[1+m]=momentum[m];
            if (m+1==dim) result.residual[2+m]=energy;
        }
    }
    // Продолжаем сумму, только когда предыдущая группа уже записала часть строки.
    // Деление на плотность относится ко всей строке и выполняется после последней части.
    template<Gradients mode,bool partial>
    AERO_HOST_DEVICE void finish_row(MeshIndex node,MeshIndex first,MeshIndex end,MeshIndex first_vertex) const {
        Row result{};
        if (partial && first!=offsets[node]) result=rows[node];
        add_row_range<mode>(result,first,end,first_vertex);
        if (collect_cfl && (!partial || end==offsets[node+1])) result.cfl_rate*=2./gas[node].density;
        rows[node]=result;
    }
    // Собирает вязкую невязку и диффузионное ограничение CFL одного узла.
    template<Gradients mode=Gradients::Direct>
    AERO_HOST_DEVICE void assemble(MeshIndex node) const {
        finish_row<mode,false>(node,offsets[node],offsets[node+1],0);
    }
    // Собирает часть вязких вкладов, относящуюся к одному срезу рабочей группы.
    AERO_HOST_DEVICE void assemble_slice(const GradientSlice& slice,MeshIndex first_vertex) const {
        if (tetra.cells && !tetra.all_hex)
            finish_row<Gradients::MixedElement,true>(slice.node,slice.first,slice.end,first_vertex);
        else
            finish_row<Gradients::Element,true>(slice.node,slice.first,slice.end,first_vertex);
    }
};
}
}
#endif
