#pragma once
#include "transport.h"
#include "settings.h"
#include "../aero/mpi_periodic.h"
#include "../residual/residual.h"
#include "../parallel/upload_compact.h"
#include <functional>
#include "../turbulence/storage.h"
#include "../turbulence/subgrid/storage.h"

namespace aero {
namespace viscosity {
// Владеет геометрией и рабочей памятью CPU. Нумерацию неизвестных и обмен значениями
// задаёт общий оператор солвера. Геометрические коэффициенты строятся только при старте.
class Aes {
public:
    // Находит локальный индекс по номеру и идентификатору владельца.
    using Locate = std::function<MeshIndex(MeshIndex,int)>;
    // Строит геометрию и рабочие связи AES для выбранной подобласти и базиса импульса.
    // Для составной сетки first_row задаёт начало очередного блока в общем поле.
    // Если задан ids, сохраняет исходные номера ячеек в порядке их размещения в AES.
    // Пропуски между блоками принадлежат опорам реконструкции и не имеют элементов.
    void prepare(const MeshPartition&, const PeriodicPartition*, const ResidualFrame&, const Processes&,
                 const ViscositySettings&, double gamma, double mach, MeshIndex rows, const Locate&, MeshIndex first_row=~MeshIndex(0),
                 std::vector<MeshIndex>* ids=nullptr);
    // Подключает настройки фильтра и замыкания LES к вязкому оператору.
    void configure_les(const turbulence::Settings& settings, double prandtl, bool gpu=false, bool explicit_whole_mesh=false) {
        // На GPU многократные обращения к одним и тем же вязкостям соседей дороги.
        // На CPU исходный обход элемента использует аппаратный кэш и не пишет промежуточный массив.
        cache_material_=gpu && explicit_whole_mesh && settings.enabled;
        material_from_sa_=settings.uses_sa();
        gpu_filter_=gpu;
        op_.les=settings.les;
        op_.c_des=settings.ddes ? settings.c_des : 0.;
        op_.fixed_ddes_length=settings.ddes && !settings.les.directional();
        op_.les_pr_ratio=prandtl/settings.prandtl;
    }
    // Владеет рабочими полями переноса SA и геометрией диффузии.
    turbulence::Storage turbulence_field;
    // Присоединяет локальный масштаб блока к общей нумерации узлов AES.
    // Объёмы и граф назначаются после добавления последней сетки.
    void append_scale(const turbulence::NodeScale& local,MeshIndex base,MeshIndex count) {
        node_scale_storage_.append(op_.node_scale,local,base,count);
    }
    // Связывает фильтр с графом и объёмами многоблочной задачи.
    void bind_scale(turbulence::GasFaces graph,MeshIndex edges,const double* volumes,bool parallel) {
        op_.node_scale.volume=volumes;
        op_.node_scale.graph=graph;
        op_.node_scale.edges=edges;
        op_.exchange_node_tilt=parallel;
    }
    // Связывает все подсеточные масштабы с контрольными ячейками газового оператора.
    void configure_node_scale(const MeshPartition& part,const PeriodicPartition* seam,const ResidualFrame& frame,
                              const Processes& world,turbulence::GasFaces graph,MeshIndex edges,MeshIndex rows,
                              const double* volume,const std::string& zone,residual_detail::Surface* faces) {
        if (op_.les.scale==turbulence::Scale::Off) return;
        auto& grid=op_.node_scale;
        grid.volume=volume;
        grid.graph=graph;
        grid.edges=edges;
        op_.exchange_node_tilt=world.size>1;
        if (!zone.empty()) {
            node_scale_storage_.prepare_zone(grid,op_.les,zone,part,seam,world,faces);
            // Если зона не содержит ни одного узла, доступен обычный статический путь DDES.
            op_.fixed_ddes_length=op_.c_des>0. && !op_.les.directional();
        }
        node_scale_storage_.prepare(grid,part,seam,frame,world,op_.les.scale,rows,op_.c_des>0.);
    }
    // Готовит граничные и внутренние площадки конвективного переноса SA.
    template<class Grid> void prepare_sa_faces(const Grid& grid,bool host) {
        turbulence_field.prepare_faces(grid,op_.sa,host);
    }
    // Подготавливает геометрию и рабочие поля активной турбулентной модели.
    void prepare_turbulence(const turbulence::Settings& settings, bool host, bool implicit=false,
                            const std::vector<MeshIndex>* steady_nodes=nullptr,bool moving_walls=false) {
        // Внутри шага BDF газ при уточнении nu_tilde фиксирован. Для явного
        // расчёта промежуточная память под производные скоростей не нужна.
        // На GPU с прямоугольными элементами коэффициенты многократно попадают
        // в кэш карты: повторная сборка быстрее записи дополнительного массива.
        store_iteration_gradients_=implicit && (host || box_nodes_.empty());
        if (implicit && host && !op_.element_order) {
            gradient_cache_.resize(incidence_.size());
            op_.gradient_cache=gradient_cache_.data();
        }
        // При движении соседних стенок проверка только по начальной геометрии
        // не гарантирует, что на следующем слое защита DDES останется неизменной.
        if (op_.fixed_ddes_length && !moving_walls) {
            // Без твёрдой стенки d_DDES=C_DES*Δ. Если на всей подобласти длина
            // уже известна из сетки или расстояния до стены, оценка градиента не нужна.
            op_.skip_ddes_filter=true;
            for (MeshIndex n=0;n<op_.row_count;++n) {
                const double inverse_wall=turbulence_field.distance[n];
                if (inverse_wall>0. && ddes_nodes_[n].grid_length<1./inverse_wall) {
                    op_.skip_ddes_filter=false;
                    break;
                }
            }
        }
        turbulence_field.prepare_diffusion(op_,op_.sa,host,implicit,steady_nodes);
        turbulence_field.prepare(op_.sa,settings,1./op_.law.inverse_reynolds,op_.law.prandtl,host,implicit);
    }
    // До оценки бюджета GPU сохраняем исходные координаты для резервной раскладки.
    void prepare_device_geometry() {
        keep_affine_input_=true;
    }
    // Подготавливает плитки GPU для компактного представления гексаэдров.
    bool use_affine_geometry();
    // Исходная нумерация вершин повторяется на многих элементах. Только список из
    // тетраэдров общий для такой нумерации, координаты каждой ячейки индивидуальны.
    bool use_coordinate_geometry(bool implicit=false);
    // Заполняет свободную часть бюджета готовыми аффинными плитками явного DDES.
    bool cache_affine_tiles(MeshIndex available);
    // Сохраняет узловой материал, но берёт номера вершин из основной таблицы ячеек.
    bool try_material_cells() {
        if (packed_material_ && op_.node_scale.active && op_.c_des>0.) {
            material_from_cells_=true;
            return true;
        }
        return false;
    }
    // При тесном бюджете материал явного DDES можно осреднить по общей связности.
    // Возвращаем прежний режим, если выигрыш памяти всё равно не вместил геометрию.
    bool try_direct_material() {
        if (packed_material_ && op_.node_scale.active && op_.c_des>0.) {
            packed_material_=false;
            return true;
        }
        return false;
    }
    // Восстанавливает исходную раскладку материала после неудачной пробы размещения.
    void restore_packed_material() {
        packed_material_=true;
        material_from_cells_=false;
    }
    // Проверяет использование координатной геометрии в неявном вязком операторе.
    bool uses_implicit_coordinates() const { return implicit_coordinates_; }
    // Для поэлементного обхода GPU может собрать неявные столбцы по основной связности.
    bool uses_device_cell_gradients() const { return device_cell_gradients_; }
    // Невязка и якобиан одного процесса по очереди занимают один буфер градиентов.
    bool has_gradient_tiles() const { return !gradient_tiles_.empty(); }
    // После выбора раскладки освобождает исходные координаты, не нужные устройству.
    void finish_device_geometry();
    // Освобождает исходные CPU-данные после подготовки геометрии устройства.
    void release_device_geometry_input() {
        std::vector<AffineInput>().swap(affine_input_);
        if (!coordinate_geometry_) {
            if (!uses_filter_coordinates()) std::vector<Coordinate>().swap(tetra_position_);
            std::vector<VolumeCellNodes>().swap(tetra_cells_);
        }
    }
    // Для неявного шага сохраняет производные между итерациями при фиксированном газе.
    void allocate_host(MeshIndex state_nodes, bool implicit=false);
    // После явной стадии на одном процессе узловая вязкость уже готова.
    // В остальных случаях пересчитываем её по текущему полю, включая узлы соседей.
    void evaluate(const double* state, const EulerState* cached = nullptr, bool gas_is_current = false,
                  Evaluation phase = Evaluation::Full,bool collect_cfl=true);
    // Возвращает невладеющее представление геометрии, материалов и рабочих полей AES.
    const Operator& view() const { return op_; }
    std::vector<unsigned char> wall; // 0 в газе, 1 на адиабатической стенке, от 2 при заданном T.
    std::vector<double> thermal; // Удельные внутренние энергии стенок в единицах задачи.
    // Возвращает указатель на справочник CPU или nullptr для теплоизолированных стенок.
    const double* thermal_data() const { return thermal.empty()?nullptr:thermal.data(); }
    // Определяет, нужно ли готовить поле скоростей стенки на данном процессе.
    bool has_walls() const;
    // Назначает узлу node безразмерную температуру ratio с проверкой стыка меток.
    void set_temperature(MeshIndex node,double ratio);
    // Восстанавливает прилипание и тепловое условие в начальном поле или при рестарте.
    void initialize_wall(MeshIndex node,double* u,const ResidualOptions& options) const {
        if (!wall[node]) return;
        const WallData data{options.motion.velocity,thermal_data()};
        data.at(wall.data(),node,op_.dim).initialize(op_.dim,u);
    }
    // Отмечает узлы прилипания по физическим граням faces в нумерации общего поля.
    template<class Surface,class Patches>
    void mark_walls(const Surface* faces, MeshIndex count, const Patches& patches) {
        for (MeshIndex j=0;j<count;++j) {
            const auto& face=faces[j];
            const auto& bc=patches.by_patch[face.patch];
            if (bc.type()!=BoundaryType::Wall) continue;
            if (bc.isothermal()) set_temperature(face.begin,bc.wall_temperature());
            else if (!wall[face.begin]) wall[face.begin]=1;
        }
    }

    // Система размещения GPU вызывает эту функцию при подсчёте памяти и при загрузке.
    template<class Storage> Operator upload(Storage& storage, MeshIndex state_nodes,
                                            const FlowScratch* scratch=nullptr) const {
        Operator g = op_;
        g.node_count = state_nodes;
        g.cells = upload_records<Cell32>(storage,cells_.size(),cells_.data());
        // Координатная схема может использовать готовые формы для первых плиток.
        g.affine_cells = coordinate_geometry_ ? affine_prefix_ : (op_.affine ? g.cell_count : 0);
        // Одна форма может использоваться несколькими элементами одной плитки.
        const auto shapes = affine_shapes(g.affine_cells);
        g.affine = storage.template allocate<AffineHex>(shapes, affine_.data());
        if (uses_filter_coordinates() && !coordinate_geometry_)
            g.tetra.position=storage.upload(tetra_position_);
        if (coordinate_geometry_) {
            g.element_order=true; // Градиенты упорядочены по вершинам каждого элемента.
            // При полной идентичности номеров точек в каждом элементе используем
            // связность AES. Если найдена хотя бы одна периодическая копия,
            // сохраняем исходные номера, по которым действительно заданы координаты.
            const VolumeCellTable vertices=shared_coordinate_nodes_ ?
                VolumeCellTable{nullptr,g.cells,storage.upload(tetra_pattern_ids_)} :
                VolumeCellTable{storage.upload(tetra_cells_),nullptr,nullptr};
            g.tetra={storage.upload(tetra_position_),vertices,
                     storage.upload(tetra_patterns_),storage.upload(tetra_means_),nullptr,coordinate_all_hex_,0};
            // Освободилось восемь координат на форму фильтра. Только за счёт
            // этих же байтов запоминаем обратные объёмы, не увеличивая раскладку GPU.
            if (!implicit_coordinates_)
                g.tetra.cached_cells=std::min(coordinate_filters_.size(),tetra_cells_.size());
            g.tetra.volume_factors=storage.template allocate<double>(24*g.tetra.cached_cells);
        }
        g.stencil.coefficients = coordinate_geometry_ ? nullptr : storage.upload(coefficients_);
        g.stencil.pair_heat = storage.upload(pair_heat_);
        g.offsets = upload_indices(storage,offsets_.size(),offsets_.data());
        g.incidence = short_incidence_.empty() ? upload_indices(storage,incidence_.size(),incidence_.data())
                                               : IndexArray<MeshIndex>(storage.upload(short_incidence_));
        g.gas = scratch ? scratch->gas : storage.template allocate<Gas>(state_nodes);
        g.material = storage.template allocate<Material>(g.cell_count);
        g.rows = scratch ? scratch->rows : storage.template allocate<Row>(g.row_count);
        if (g.node_scale.active && g.computes_les()) {
            node_scale_storage_.upload(g.node_scale,storage,state_nodes,g.uses_node_vtm());
            if (g.c_des>0.) g.sa.ddes=storage.upload(ddes_nodes_);
            else g.eddy_nu=storage.template allocate<double>(state_nodes);
        } else if (g.computes_les()) {
            g.box_nodes=storage.upload(box_nodes_);
            // Координатный фильтр берёт узлы из основной связности. Плитку номеров
            // оставляем, только если её использует упакованный фильтр или явный перенос SA.
            const bool need_filter_nodes=!device_cell_gradients_ || packed_material_;
            g.hex_filter={need_filter_nodes ? storage.upload(hex_nodes_) : nullptr,device_cell_gradients_ ? nullptr : storage.upload(hex_coefficients_),
                          op_.hex_filter.lanes};
            // Если градиенты уже упакованы, загружаем только геометрию, нужную
            // при уточнении диаметра. На смешанной сетке используется полная запись.
            g.filter_extents=coordinate_filters_.empty() ? storage.upload(filter_extents_) : nullptr;
            g.coordinate_filters=storage.upload(coordinate_filters_);
            g.mean_areas={storage.upload(mean_area_forms_),storage.upload(mean_area_terms_),storage.upload(mean_area_ids_)};
            g.filters=filter_extents_.empty() && coordinate_filters_.empty() ? storage.upload(filters_) : nullptr;
            g.filter_indices=storage.upload(filter_indices_);
            g.les_volumes=storage.upload(les_volumes_);
            // Фильтр пишет временные значения по элементам и суммирует их в узлы.
            // После этого та же память нужна коэффициентам потока. У пробного газа
            // Ньютон сохраняет собранные строки отдельно; после отката коэффициенты
            // вычисляются из восстановленного состояния перед использованием.
            const bool share_filter=(implicit_coordinates_ || cache_material_) && g.c_des>0.;
            static_assert(sizeof(Material)>=sizeof(turbulence::LesSample)+sizeof(double),
                          "AES material workspace is too small for DDES samples");
            g.samples=share_filter ? reinterpret_cast<turbulence::LesSample*>(g.material) :
                      storage.template allocate<turbulence::LesSample>(g.cell_count);
            if (g.c_des>0.) {
                g.sa.ddes=storage.upload(ddes_nodes_);
                // При предварительном подсчёте памяти адреса пусты. Смещение от
                // нулевого указателя вычислять нельзя даже для оценки размещения.
                g.cell_gradient_norm=share_filter ? (g.samples ? reinterpret_cast<double*>(g.samples+g.cell_count) : nullptr) :
                                     storage.template allocate<double>(g.cell_count);
            } else {
                g.eddy_nu=storage.template allocate<double>(state_nodes);
            }
        }
        if (packed_material_) {
            // Фильтр и вязкий поток обходят исходные вершины в одном порядке.
            // Уже загруженную таблицу номеров гексаэдра используем для обоих обходов.
            g.material_vertices=material_from_cells_ ? nullptr :
                                hex_nodes_.empty() ? storage.upload(material_vertices_) : g.hex_filter.nodes;
            g.material_nodes=storage.template allocate<Operator::NodalMaterial>(state_nodes);
        }
        if (g.sa.active) turbulence_field.upload(g.sa,storage,device_cell_gradients_);
        // Только на цельной явной сетке есть по своей свободной строке на каждый
        // узел. Число и типы вершин элементов на возможность переиспользования не влияют.
        g.material_in_rows=cache_material_ && !packed_material_ && !scratch && g.sa.active &&
                           g.c_des>0. && g.row_count==state_nodes && g.node_count==state_nodes;
        if (!gradient_tiles_.empty()) {
            // Одна рабочая область для всех групп. Первый диапазон имеет максимальную длину.
            g.gradient_slices=short_slices_.empty()
                ? upload_records<GradientSlice32>(storage,gradient_slices_.size(),gradient_slices_.data())
                : CompactTable<GradientSlice,GradientSlice32>(storage.upload(short_slices_));
            g.host_gradient_tiles=gradient_tiles_.data();
            g.gradient_tile_count=gradient_tiles_.size();
            g.gradient_cache=storage.template allocate<Gradient>(8*gradient_tiles_.front().cells);
        } else if (g.element_order || store_iteration_gradients_)
            g.gradient_cache=storage.template allocate<Gradient>(g.element_order ? g.vertex_count : incidence_.size());
        return g;
    }
private:
    // У аффинного оператора фильтр может читать координаты непосредственно из сетки.
    bool uses_filter_coordinates() const {
        return !coordinate_filters_.empty();
    }
    // Готовит геометрические индексы раздела и определяет тип ячеек до обмена между рангами.
    void prepare_coordinates(const MeshPartition&, const ResidualFrame&, const Processes&);
    // Строит компактную таблицу вершин прямоугольных ячеек для фильтра LES.
    void prepare_box_nodes();
    // Подготавливает геометрические коэффициенты на целой сетке без фильтра LES.
    void prepare_local_cells(const MeshPartition&, const PeriodicPartition*, const ResidualFrame&, const Locate&);
    // Собирает список вязких вкладов каждого узла в исходном порядке элементов.
    void index_local_vertices();
    // Временные координаты и рёбра элемента для фильтра и расчёта по координатам.
    struct AffineInput {
        Coordinate position[8]; // Исходные координаты до подготовки фильтра DDES.
        std::uint64_t adjacency; // Восемь битовых масок рёбер локальных вершин.
    };
    // Признак подготовки резервного размещения на устройстве.
    bool keep_affine_input_=false;
    // Исходная геометрия до окончательного выбора размещения на GPU.
    std::vector<AffineInput> affine_input_;
    // Метрики аффинных гексаэдров.
    std::vector<AffineHex> affine_;
    MeshIndex affine_prefix_=0; // Число ячеек начальных плиток с готовыми коэффициентами.
    bool device_cell_gradients_=false; // GPU вычисляет градиенты сразу для всего элемента.
    // Готовит общие для аффинной и координатной схем плитки устройства.
    void prepare_device_cell_gradients();
    // Считает число различных форм в начальном отрезке сетки по границам плиток.
    MeshIndex affine_shapes(MeshIndex cells) const;
    // Считает объём скалярных весов и дополнительного адреса смешанной формы.
    MeshIndex heat_words(const Element& e) const { return e.pair_count() + !hex_mesh_; }
    // Записывает одну уникальную геометрию в выделенные заранее диапазоны.
    void build_shape(const Element&, Cell&, MeanGradient&, MeshIndex first, MeshIndex block);
    // Используется координатная геометрия и выполнено ли условие однородной гексаэдральной сетки.
    bool coordinate_geometry_=false, coordinate_all_hex_=false;
    bool implicit_coordinates_=false; // При BDF рабочее место приоритетно отдаём якобиану и предобуславливателю.
    // Координатные ядра используют общую таблицу вершин.
    bool shared_coordinate_nodes_=false;
    // Не предполагаем определённого типа ячеек, порядка узлов или отсутствия
    // периодичности. На каждой ячейке сравниваем столько номеров, сколько у неё вершин.
    void share_coordinate_nodes(); // Проверяем реальные номера всех вершин до загрузки на GPU.
    // Номера схем разбиения элементов на тетраэдры.
    std::vector<std::uint32_t> tetra_pattern_ids_;
    // Узловые координаты для тетраэдрального разбиения.
    std::vector<Coordinate> tetra_position_;
    // Номера вершин ячеек для координатной геометрии.
    std::vector<VolumeCellNodes> tetra_cells_;
    // Повторно используемые схемы тетраэдрального разбиения.
    std::vector<VolumePattern> tetra_patterns_;
    // Средние градиенты элементов координатной схемы.
    std::vector<MeanGradient> tetra_means_;
    std::vector<double> pair_heat_; // Исходные коэффициенты для скалярной диффузии SA и производной теплового потока.
    // Плитки для промежуточного вычисления градиентов.
    std::vector<GradientTile> gradient_tiles_;
    // Участки плиток для накопления узловых вкладов.
    std::vector<GradientSlice> gradient_slices_;
    // Упакованные номера и срезы на CPU замещают исходные массивы после проверки диапазонов.
    std::vector<std::uint32_t> short_incidence_; // Номер ячейки и её локальной вершины.
    std::vector<GradientSlice32> short_slices_; // Участки узловых строк внутри групп.
    // Ограничивает память временных градиентов на явной стадии CPU.
    void prepare_host_tiles();
    // Градиенты газа нужны, пока суммируются вклады в узлы. Обрабатываем одну группу
    // элементов и затем отдаём ту же рабочую память следующей группе. При склейке MPI
    // несколько локальных вершин могут обозначать один узел, поэтому используем готовую incidence_.
    void prepare_gradient_tiles(MeshIndex capacity=65536);
    // Сохраняет исходную аффинную геометрию для последующего фильтра LES/DDES.
    void remember_affine_input(MeshIndex cell,const Element&);
    // Представление геометрии и полей, передаваемое вычислительным ядрам.
    Operator op_{};
    bool store_iteration_gradients_=false; // Для BDF с переносом SA можно повторно использовать неизменное поле газа.
    // Сохранённые элементные градиенты.
    std::vector<Gradient> gradient_cache_;
    // Подключает координаты сетки к фильтру при точном совпадении его локальных вершин.
    turbulence::NodeScaleStorage node_scale_storage_; // Геометрия SGS на контрольных объёмах узлов.
    // Заполняет координаты, необходимые аффинному фильтру на подготовленной сетке.
    void prepare_affine_filter_coordinates();
    // Готовит геометрию гексаэдрального фильтра LES/DDES.
    void prepare_hex_filter();
    // На произвольной сетке ориентацию каждого тетраэдра определяем по фактическим
    // координатам. Только после этого можно разделить одну формулу между ячейками.
    bool prepare_mean_areas(); // Выбираем общие целочисленные формы вместо таблицы градиентов.
    // Формулы средних площадей по типам ячеек.
    std::vector<MeanAreaForm> mean_area_forms_;
    // Члены хранимых формул средних площадей.
    std::vector<MeanAreaTerm> mean_area_terms_;
    // Индексы формул для отдельных элементов.
    std::vector<std::uint32_t> mean_area_ids_;
    // Формирует связи элементов с узлами для осреднения материальных коэффициентов.
    void prepare_material_vertices();
    bool packed_material_ = false; // План GPU предусматривает плитки вершин и кэш узловых коэффициентов.
    bool material_from_cells_=false; // При тесном бюджете общая связность заменяет отдельные плитки вершин.
    // Управляют кэшем материала и использованием вязкости SA.
    bool cache_material_=false, material_from_sa_=false;
    // Номера вершин при кэшировании узловых коэффициентов.
    std::vector<std::uint32_t> material_vertices_;
    // Упакованная связность гексаэдров для фильтра.
    std::vector<std::uint32_t> hex_nodes_;
    // Метрики фильтра гексаэдров.
    std::vector<double> hex_coefficients_;
    // Признак вычисления фильтра на GPU.
    bool gpu_filter_=false;
    std::vector<std::uint32_t> box_nodes_; // Для каждой геометрической вершины — номер неизвестной.
    std::vector<turbulence::FilterCell> filters_; // Общая геометрия элементов одинаковой формы.
    std::vector<turbulence::FilterExtent> filter_extents_; // Запасные данные для упакованного фильтра GPU.
    std::vector<turbulence::FilterLengths> coordinate_filters_; // Размеры и пары узлов для фильтра по координатам AES.
    // Соответствие элементов записям фильтра.
    std::vector<MeshIndex> filter_indices_;
    std::vector<double> les_volumes_; // Суммарный вес элементов вокруг каждого узла.
    // Элементные данные модели LES.
    std::vector<turbulence::LesSample> samples_;
    // Узловая вихревая вязкость и элементные нормы градиентов.
    std::vector<double> eddy_nu_, cell_gradient_norm_;
    // Узловые параметры масштаба DDES.
    std::vector<turbulence::DdesPoint> ddes_nodes_;
    // Метрики и связность ячеек на CPU.
    std::vector<Cell> cells_;
    bool hex_mesh_=false; // Все ячейки раздела являются трёхмерными гексаэдрами.
    std::vector<double> coefficients_; // Активные части аффинных форм остальных сеток.
    std::vector<MeshIndex> offsets_, incidence_; // Строка узла содержит номера элементов и местные номера вершин.
    // Узловые примитивные величины для вязкого оператора.
    std::vector<Gas> gas_;
    // Средние транспортные коэффициенты ячеек.
    std::vector<Material> material_;
    // Узловые строки вязкой невязки.
    std::vector<Row> rows_;
};
}
}
