#ifndef AERO_PARTITION_OPERATOR_H
#define AERO_PARTITION_OPERATOR_H
#include "partition_transfers.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "partition_gpu.h"
#endif
#include "../timestep/local_step_mode.h"
#include "../timestep/steady_step_spread.h"
#include "mpi_stencil.h"
#include "sector_rows.h"
#include "../io/diagnostic_fields.h"
#include "solver_timings.h"
#ifdef AERO_HAS_ROTATION
#include "../rotation/geometry.h"
#endif
#include "../residual/residual_detail.h"
#include "../bc/sem/inlets.h"
#include "../explicit/explicit_stage.h"
#include "../sponge/storage.h"
#include "../turbulence/transport.h"
#include "../implicit/bdf1_step.h"
#include "../multigrid/schedule.h"

#include "../viscosity/aes.h"

namespace aero {
// В CPU-сборке device() также объявлен и возвращает пустой указатель.
class PartitionGpu;
struct RunSettings;
namespace history { struct Samples; struct Wall; struct Load; struct Force; }
struct FieldNodeSelection;
class Report;
struct FlowSummary;
// Все ранги откатывают одну попытку. Каждый помечает только свои отказавшие узлы.
struct RejectedGasState {
    // Номера недопустимых узлов на текущем ранге.
    std::vector<MeshIndex> local_nodes;
    // Полное число зарегистрированных недопустимых состояний.
    std::size_t total;
    // Согласует число отказов всех рангов до перехода к обработке неудачного шага.
    static void check(const Processes& world, std::vector<MeshIndex>& failed);

};
namespace residual_detail { struct FluxCfl; }
namespace turbulence { class ScalarSolver; }
// Пространственный оператор одной подобласти. Сетка и её владельцы живут дольше оператора.
class PartitionOperator {
    // Тип номера узла, ребра или строки подобласти.
    using Id = MeshIndex;

public:
    // Строит локальные поверхности, определяет владельцев потоков и готовит геометрию оператора.
    PartitionOperator(const MeshPartition& part, CvView cv, const PeriodicPartition* periodic,
                      const BoundaryPatches& patches, ResidualOptions options, const ResidualFrame& frame,
                      const Processes& world, StencilRequests* requests, bool cuda, bool cell_height_cfl);
    // Собирает независимые нормали в собственных узлах и проецирует движение в базис поля.
    void bind_symmetry(const MeshPartition&,const ResidualFrame&);
    // Накладывает условие на поле field. До загрузки на карту вызывается с host=true.
    void apply_symmetry(std::vector<double>& field,bool host);
    // Сохраняет локальные номера парных строк и готовит обмен их суммами на каждой стадии.
    void bind_sector(const SectorMap&,const ResidualFrame&,bool cuda,bool sa);
    // Сверяет консервативные переменные после поворота, включая узлы оси и разделы MPI.
    void check_sector_state(const std::vector<double>& field);
    // Число узлов состояния с учётом удалённых узлов шаблонов реконструкции.
    Id state_nodes() const;
    // Обмен метками повторно использует план передачи всех консервативных переменных.
    unsigned mark_stride() const { return width_; }
    // Возвращает число активных площадок для общей проверки входов на всех рангах.
    Id synthetic_sites() const { return inlets_.count(); }
    // Сохраняет абсолютное время стадии до сборки граничного потока.
    void set_boundary_time(double time) { boundary_time_ = time; }
#ifdef AERO_HAS_ROTATION
    // Забирает коэффициенты из построителя, переводит их в локальный порядок MPI и базис импульса.
    void bind_rotation(std::unique_ptr<rotation::Geometry> motion, const MeshPartition& part, CvView dual,
                       const ResidualFrame& frame) {
        motion->prepare(part,dual,frame,world_.rank,heights_!=nullptr,grid_.edges,surfaces_);
        if (motion->moving() || !motion->flux.empty()) motion_=std::move(motion);
    }
#endif
    // Собирает таблицу поглощения до планирования памяти карты.
    Id prepare_sponge(const MeshPartition&, const PeriodicPartition*, const RunSettings&);
    // Привязывает исходное поле или загружает отдельный эталон после восстановления.
    void bind_sponge(const RunSettings&, const FieldNodeSelection&, const std::string& hash,
                     const std::vector<double>& initial);
    // Учитываем время отдельного ядра только там, где есть работа после шага.
    bool separate_sponge() const { return sponge_ && sponge_->count && !sponge_->stage.blocks; }
    // Обновляет только принадлежащие процессу узлы слоя в активной памяти.
    void apply_sponge(std::vector<double>& state, double dt,double time);
    // Средние нужны только при заказе пульсаций. Раскладка GPU учитывает их размер.
    void enable_time_samples() { track_time_ = true; }
    // Инициализирует накопление статистики с учётом восстановленных моментов.
    void start_samples(const std::vector<double>& state, std::vector<diagnostic::Moments>& saved, bool restored);
    // Накопление выполняется там же, где хранится принятое состояние. На GPU
    // за один шаг читаем только узел и его историю, без копирования поля на CPU.
    void sample_accepted(const std::vector<double>& state, double dt);
    // Копирует накопленные моменты поля для вывода или восстановления.
    void copy_samples(std::vector<diagnostic::Moments>& target) const;
    // Включает вычисление производной давления по времени.
    void enable_pressure_rate() { need_pressure_rate_ = true; }
    // Берёт потоки записываемого слоя и возвращает dp/dt в нумерации полей вывода.
    std::vector<double> output_pressure_rate(const std::vector<double>& state);
    // Заполняет запрошенные поля из одного обхода площадок контрольного объёма.
    void output_gradients(const std::vector<double>& state, std::vector<double>* rotation,
                          std::vector<double>* schlieren);
    // Переводит локальный номер узла в исходную глобальную нумерацию.
    Id global_node(Id local) const { return ids_[local]; }
#ifdef AERO_HAS_PETROVGALERKIN
    // Учитывает дополнительные удалённые узлы вязкого шаблона.
    Id pg_global_node(Id local) const {
        return local<ids_.size()?ids_[local]:stencil_.extra_nodes.at(local-ids_.size()).first;
    }
    // Представление штатного переноса SA на активном исполнителе, данные принадлежат AES.
    turbulence::View pg_transport() const { return sa_step().transport.sa; }
    // Связывает уравнение SA с актуальными потоками и геометрией средних.
    turbulence::Step pg_scalar_step() const {
        auto s=sa_step();
        if (!device()) s.transport.gas_faces={grid_.surfaces,grid_.incidence,grid_.offsets};
        return s;
    }
    // Передаёт рабочий вектор линейного решения SA в ореолы соседей.
    void pg_exchange_scalar(double* values) {
        if (turbulence_exchange_) turbulence_exchange_->transfer(world_,{1,values,nullptr},device());
    }
    // После поправки скаляра обновляет ореол и расходы при фиксированном газе.
    void pg_refresh_scalar() {sa_exchange();prepare_sa_convection(sa_step());}
    // Возвращает буфер потоков на активном исполнителе. PG заменяет только
    // расходы внутренних рёбер перед первой сборкой SA на текущем газе.
    EulerFluxResult* pg_mass_faces() {
#ifdef AERO_WITH_KOKKOS_GPU
        if (gpu_) return gpu_->active_grid().flux;
#endif
        return flux_.data();
    }
    // При active разрешает выводу читать интегралы Д2 из уже отработавших
    // граничных потоков этого слоя. На ранге без физических границ читать нечего.
    void pg_wall_loads(bool active) {
        pg_wall_loads_=active && grid_.faces>grid_.edges;
    }
    // Собирает перенос SA и сохраняет входящие расходы на поле средних state
    // после готовности всех рёбер PG. Время добавляется к общему счётчику SA.
    void pg_evaluate_scalar(const std::vector<double>& state,SolverTimings& timing) {
        evaluate_sa(state,timing);
    }
#endif
    // Возвращает объём работы и обменов процесса для отчёта о разбиении.
    PartitionWork work(Id leaves) const;
    // Строит шаблоны и добавляет в обмен удалённые узлы, нужные для реконструкции.
    Id prepare_stencil(const MeshPartition& part, const PeriodicPartition* seam,
                       const std::vector<PeriodicPair>& pairs, PartitionInput* input,
                       const StencilRequests& requests, const ReconstructionOptions& options);
    // Согласует с соседями порядок узлов и рёбер и выделяет буферы для повторных обменов.
    void connect(bool cuda, bool implicit_time);
    // Подготавливает геометрию и рабочие массивы вязкого оператора.
    void prepare_viscosity(const MeshPartition&, const PeriodicPartition*, const ResidualFrame&,
                           const RunSettings&);
    // Готовит поле SA, расстояния до стенок и геометрию переноса.
    void prepare_sa(const MeshPartition&,const PeriodicPartition*,const BoundaryPatches&,
                    const std::vector<PeriodicPair>&,const turbulence::Settings&,bool gpu,bool implicit,bool has_stencil);
    // Формирует рабочую и физическую вихревую вязкости для вывода.
    std::vector<double> sa_output(const std::vector<double>& state);
    // Сохраняет или восстанавливает текущее и предыдущее поля SA.
    void sa_checkpoint(std::vector<double>& current,std::vector<double>& previous,bool restore,double previous_dt);
    // Обновляет замороженный фильтр DDES и зависящие от него строки SA на принятом поле.
    void refresh_accepted_ddes(const std::vector<double>& state, SolverTimings& timing);
    // При задании u=0 убираем только кинетическую энергию: начальные p и T сохраняются.
    void apply_wall(std::vector<double>& field) const;
#ifdef AERO_WITH_KOKKOS_GPU
    // Размещает данные сетки и индексы обмена в общей области памяти GPU.
    void layout_gpu(bool compact_buffer);
    // Возвращает размер неявной системы и отдельно записывает объём градиентов в байтах.
    // При modal исключает поля Ньютона из базовой системы, при scalar учитывает матрицу SA.
    MeshIndex implicit_gpu_bytes(const implicit::NewtonSettings* settings, MeshIndex& gradient_bytes,
                                 bool modal,bool scalar) const;
    // Возвращает бюджет в байтах для грубого уровня текущей раскладки или ноль без него.
    MeshIndex coarse_gpu_bytes(const implicit::NewtonSettings* settings) const;
    // Оценивает объём по той же раскладке и резервирует память карты.
    void reserve_gpu(bool compact_buffer, GpuMemoryFit& fit, const implicit::NewtonSettings* settings);
    // Передаёт начальное и текущее состояния на GPU перед первым шагом.
    void upload_state(const std::vector<double>& state, const std::vector<double>& initial);
    // Один раз загружает на GPU список узлов для выборочных снимков.
    void prepare_surface_readback(std::vector<Id> slots);
#endif
    bool first_order_start = false; // На текущем шаге все рёбра используют узловые состояния до t_fo.
    // Согласует метки по MPI и включает первый порядок на обеих сторонах рёбер отмеченных узлов.
    void set_low_order(std::vector<double>& marks);
    // Пересобираем матрицу только при ручном изменении потока. Для BDF2 переносим предыдущий слой.
    void set_flux_weights(double upwind, double hybrid);
    // Обновляет CFL и согласованный с интегратором параметр MP.
    void set_courant(double previous_cfl, double cfl, bool implicit_time);
    // Сохраняет поле перед попыткой шага или восстанавливает его после отказа.
    void copy_backup(std::vector<double>& state, std::vector<double>& backup, bool restore);
    // Собирает номера узлов с недопустимым газодинамическим состоянием.
    // Возвращает true, если за эту проверку подготовлен газ всех узлов для следующего пакета потоков.
    bool failed_nodes(const std::vector<double>& state, std::vector<Id>& failed, bool implicit);
    // Собирает значения только собственных узлов в компактный буфер.
    void copy_owned(const std::vector<double>& state, std::vector<double>& compact) const;
#ifdef AERO_WITH_KOKKOS_GPU
    // Сводка принятого steady-шага на одной карте с запасным путём расширенной точности.
    FlowSummary steady_report(std::uint64_t number, Report& report, std::vector<double>& host) const;
#endif
    // Обновляет копию текущих полей на CPU для записи результатов.
    void download(std::vector<double>& state, bool surface_only = false, std::size_t limit = ~std::size_t(0)) const;
    // Обменивает значения узлов после стадии на активном вычислительном устройстве.
    void halo(std::vector<double>& u, double* seconds);
    // Заполняет узлы соседей в памяти CPU при подготовке и восстановлении расчёта.
    void halo_host(std::vector<double>& u);
    // Определяет момент, к которому должны быть проверены потоки и подготовлены оценки CFL.
    enum class FluxUse {
        Immediate,    // Обычная сборка, включая вывод по принятому слою и неявные итерации.
        BeforeCfl,    // Сразу после сборки будет вызван cfl_step на том же поле.
        Intermediate, // Внутренняя стадия явной схемы, шаг уже выбран.
        PgGas         // Сборка SA отложена до получения рёберного расхода PG.
    };
    // Вычисляет потоки поля u с граничными данными initial и обменивает их между рангами.
    // timing собирает время, use задаёт потребителя. При trial возвращает false для
    // недопустимой пробы. retry_boundary допускает откат, validated_gas отмечает готовый кэш.
    bool assemble_fluxes(std::vector<double>& u, const std::vector<double>& initial,
                         SolverTimings& timing, FluxUse use = FluxUse::Immediate, bool trial = false,
                         bool retry_boundary = false, bool validated_gas = false);
    // Находит допустимый шаг по собственным узлам и берёт минимум по всем процессам.
    double cfl_step(double cfl);
    // После отказа повторяем ту же попытку с половиной фактически использованного шага.
    void retry_auto_step(double failed_dt);
    // После отката сокращаем уже согласованные шаги всех узлов в одной пропорции.
    double reduce_auto_attempt(double failed_dt,double factor);
    // Сбрасывает историю адаптации и расписание коррекций после смены схемы.
    void reset_rate_history() {
        rate_samples_ = 0;
        if (bdf_) bdf_->clear_prediction_history();
        sa_rate_dt_ = 0.;
        if (step_spread_) step_spread_->reset();
        coarse_schedule_ = multigrid::CycleSchedule{}; // Новая пространственная схема начинает свой цикл.
    }
    // Возвращает расписание попыток многосеточной коррекции.
    multigrid::CycleSchedule& coarse_schedule() { return coarse_schedule_; }
    // work, cfl и stencil используют общий регулятор диапазона.
    SteadyStepSpread* step_spread() {
        return step_mode_ == LocalStepMode::Auto ? step_spread_.get() : nullptr;
    }
    // Возвращает фактическое отношение шагов последнего обновления.
    double applied_step_ratio() const { return applied_ratio_; }
    // Проверяет ограничение локальных шагов по скорости изменения поля.
    bool has_node_rate_control() const { return rate_control_; }
    // Суммирует по процессам число узлов, ограниченных по невязке.
    std::uint64_t limited_rate_nodes() const { return world_.sum(rate_limited_); }
    // Суммирует по процессам число узлов, достигших предела шага.
    std::uint64_t capped_rate_nodes() const { return world_.sum(rate_capped_); }
    // Ищем владельца один раз. Для отчёта читаем только данные выбранного узла.
    void set_rate_probe(MeshIndex id);
#ifdef AERO_HAS_PETROVGALERKIN
    // Возвращает строку владельца датчика в owned либо пустой индекс на другом ранге.
    MeshIndex pg_probe_row() const { return probe_row_; }
#endif
    // Считывает диагностику шага и число узлов с растущей невязкой.
    void read_rate_probe(double accepted_dt, double* values, MeshIndex* growth_nodes) const;
    // Готовит данные ограничения шагов по опорам реконструкции.
    void prepare_stencil_rates(bool cuda);
    // Настраивает локальные псевдошаги стационарного расчёта.
    void prepare_steady_steps(bool gpu, LocalStepMode mode, double max_ratio, ResidualLimit residual_limit,
                              const AdaptiveStepSettings& adaptive_step);
    // Готовит второй слой шагов и обмен скалярами на рёбрах между процессами.
    void prepare_neighbour_step_limit(double ratio, bool cuda);
    // Возвращает отношение соседних шагов до сглаживания.
    double neighbour_ratio_before() const { return neighbour_limit_ && steady_steps_->local ? neighbour_limit_->before : 0.; }
    // Возвращает отношение соседних шагов после сглаживания.
    double neighbour_ratio_after() const { return neighbour_limit_ && steady_steps_->local ? neighbour_limit_->after : 0.; }
    // Меняет режим локальных шагов и сбрасывает несовместимую историю адаптации.
    void set_steady_steps(LocalStepMode mode, double max_ratio);
    // Снимает параметры выбранных узлов перед попыткой длительностью dt.
    void sample_steps(history::Samples& samples, double dt) const;
    // Готовит принадлежащие процессу площадки и узлы для одного интеграла.
    void prepare_force(history::Wall& wall, const std::vector<Id>& patches) const;
    // Возвращает общие данные интеграла и локальных нагрузок на принятом
    // состоянии state с опорным давлением reference для текущего исполнителя.
    history::Force wall_data(const std::vector<double>& state,double reference) const;
    // Локальные грани с индексами узлов для привязки вязких источников FW-H.
    const std::vector<residual_detail::Surface>& wall_surfaces() const { return surfaces_; }
#ifdef AERO_HAS_PETROVGALERKIN
    // Возвращает начало физических площадок в общем массиве потоков.
    MeshIndex first_boundary() const { return grid_.edges; }
    // Возвращает профиль физической полуграни j на хосте. Нумерация
    // начинается с нуля без внутренних рёбер. При отсутствии таблицы
    // или записи возвращает nullptr даже в расчёте на GPU.
    const ProfileState* pg_profile(MeshIndex j) const {
        return j<boundary_profiles_.size() ? &boundary_profiles_[j] : nullptr;
    }
    // Показывает рассчитанный поток площадки face до сложения по владельцам.
    const double* surface_flux(MeshIndex face) const {
#ifdef AERO_WITH_KOKKOS_GPU
        if (gpu_) return flux_[face-grid_.edges].flux;
#endif
        return flux_[face].flux;
    }
    // Возвращает признак необходимости отдельной проекции симметрии в балансе PG.
    bool pg_has_symmetry() const {return !symmetry_.empty();}
    // Делает граничные потоки доступными на хосте перед подготовкой строк PG.
    void read_pg_boundary();
    // После размещения полей Д2 снимает сильные связи газа на обоих
    // исполнителях до создания якобиана, предобусловливателя и multigrid.
    // Физическая стенка по-прежнему задаёт непроницаемость, температуру
    // для Нитше и граничное условие SA, включая узлы общего шва MPI.
    void weak_pg_wall() {
        grid_.options.wall=nullptr;
#ifdef AERO_WITH_KOKKOS_GPU
        if (gpu_) gpu_->weak_pg_wall();
#endif
    }
    // Вычисляет вклад Aero на исполнителе в rhs. При first_order включает
    // внутреннюю конвекцию, при combine прибавляет к готовой производной PG.
    // При sipg газовая диффузия всегда собирается отдельно, в том числе при откате.
    void add_pg_physics(double* rhs,bool first_order,bool combine,bool sipg=false);
    // Возвращает общие параметры молекулярного переноса для включённой вязкости PG.
    viscosity::Law pg_law() const {return aes_->view().law;}
#ifdef AERO_WITH_KOKKOS_GPU
    // Поля газа и начальные граничные данные матрицы средних принадлежат оператору.
    const partition_detail::Grid* pg_active() const {return gpu_?&gpu_->active_grid():nullptr;}
#endif
    // Возвращает скорости волн и вязкие ограничения для локального шага средних PG.
    residual_detail::FluxCfl pg_cfl_grid() const;
    // Применяет штатный обмен и ограничение по соседям к узловым шагам PG.
    void limit_pg_steps(double minimum,double maximum);
    // Возвращает данные стенки владельца для общей нумерации средних PG.
    viscosity::WallState pg_wall(Id node) const {
        return aes_?grid_.options.motion.at(aes_->wall.data(),node,width_-2):viscosity::WallState{};
    }
    // Проецирует итоговую производную среднего PG после суммирования всех вкладов MPI.
    void project_pg_wall(Id node,double* balance) const {
        if (aes_ && aes_->wall[node])
            pg_wall(node).constrain(width_-2,balance);
    }
#endif
    // Возвращает силу на собственных площадках wall по принятому состоянию state.
    // reference — давление отсчёта. Результат включает запрошенные моменты.
    history::Load wall_force(const history::Wall& wall, const std::vector<double>& state,
                             double reference) const;
    // Масштабирует наибольший локальный шаг по фактически принятому минимуму.
    double largest_step(double accepted_minimum) const {
        return steady_steps_ && steady_steps_->local ? (accepted_minimum / minimum_step_) * maximum_step_ : 0.;
    }
    // Геометрия и обмены, которыми будет пользоваться матрица на этом процессе.
    implicit::LinearGrid linear_grid();
    // Лениво создаёт неявный интегратор подобласти.
    implicit::BdfStep& implicit_step(); // Один решатель для интегрирования и контрольных точек.
    // Решает уравнение BDF, используя потоки, подготовленные для CFL.
    // Норма пространственной невязки по текущим потокам всех процессов.
    double steady_residual(std::vector<double>& state, const std::vector<double>& initial, bool accepted = false,
                           bool observe = false);
    // Выполняет неявный шаг газа с согласованным обновлением турбулентности.
    implicit::NewtonResult advance_bdf(std::vector<double>& state, const std::vector<double>& initial,
                                        double dt, const implicit::NewtonSettings& settings,
                                        SolverTimings& timing, const std::function<bool()>& validate);
    // Обновляет собственные узлы на одной стадии интегратора.
    void update_owned(explicit_detail::Stage stage, std::vector<double>& start, double dt,
                      std::vector<double>& state, bool save_original, const std::vector<double>* backup, bool last);

    std::vector<MeshIndex> owned; // Локальные номера узлов, которые обновляет этот процесс.
private:
    // В начале compute_ идут рёбра, поток которых вычисляет этот процесс.
    // Физические граничные площадки в конце списка обрабатываются отдельно.
    Id computed_edges() const { return compute_.size() - (grid_.faces - grid_.edges); }
#ifdef AERO_HAS_ROTATION
    std::unique_ptr<rotation::Geometry> motion_; // Движение блока или граничные интегралы для момента в покое.
#endif
    std::unique_ptr<sponge::Storage> sponge_; // Отсутствует при выключенном слое.
    // Устанавливает условие прилипания узла node в строке u текущего или опорного поля.
    void apply_wall_row(Id node,double* u) const;
    // Добавляет рёбра с собственным узлом и запоминает, кому нужно передать поток.
    void add_edge_surfaces(MeshView mesh, CvView cv, const PeriodicPartition* periodic,
                           const ResidualFrame& frame, StencilRequests* requests);
    // Добавляет физические границы, за которые отвечает эта подобласть.
    void add_boundary_surfaces(CvView cv, const PeriodicPartition* periodic, Id physical_patches,
                               const BoundaryPatches& patches, const ResidualFrame& frame,
                               double gamma, StencilRequests* requests);
    // Возвращает активное устройство или nullptr для обмена в памяти CPU.
    PartitionGpu* device() const;
#ifdef AERO_WITH_KOKKOS_GPU
    std::unique_ptr<PartitionGpu> gpu_; // Раскладка, рабочая память и ядра текущей карты.
    std::shared_ptr<implicit::GpuMatrixPlan> matrix_plan_; // Фактический граф расчёта памяти переходит в решатель.
    std::shared_ptr<const multigrid::Aggregates> coarse_graph_; // Граф агрегатов из оценки памяти GPU.
    bool shared_csgs_ = false; // Способ хранения определяем до создания системы Ньютона.
    bool shared_step_start_ = false; // BDF1 и откат используют одно неизменное начальное поле.
#endif
    // Подготавливает представление распределённой системы. Формулы и итерации общие для всех режимов.
    struct ImplicitFields {
        // Изменяемое поле консервативных переменных.
        double* state;
        // Начальное поле для задания граничных условий.
        const double* initial;
        // Объёмы, входящие во временную диагональ.
        const double* volumes;
        // Потоки текущего приближения на гранях.
        const EulerFluxResult* flux;
    };
    // Подключает актуальные CPU- или GPU-поля к неявному интегратору.
    ImplicitFields implicit_fields(std::vector<double>& state, const std::vector<double>& initial);
    // Возвращает максимальную невязку SA либо ноль при выключенной модели.
    double steady_sa_rate(); // Глобальная пространственная норма переноса SA, ноль для чистого газа.
    multigrid::CycleSchedule coarse_schedule_; // Следующая проба только после требуемых обычных шагов.
    // Пробует грубосеточную коррекцию по текущему расписанию.
    void try_steady_multigrid(std::vector<double>& state, const std::vector<double>& initial,
                              double dt, const implicit::NewtonSettings& settings, SolverTimings& timing);
    // Задаёт обмены и редукции распределённой линейной системы.
    implicit::Partition linear_partition();
    // Раскладываем только собственные компоненты x, затем используем обычный обмен узлами.
    // На GPU и рабочее поле, и индексы упаковки остаются в памяти выбранной карты.
    const double* extend_linear_vector(const double* compact);
    std::unique_ptr<PartitionTransfers> derivative_exchange_; // Два блока LF на каждое общее ребро.
    std::vector<double> linear_input_; // Вход A*x в локальной нумерации для CPU, включая соседние узлы.
    std::vector<SymmetryNode> symmetry_; // Только узлы плоскостей симметрии.
    const SymmetryNode* device_symmetry_=nullptr; // Копия ограничений на устройстве.
    // Выделяется только для поворотной пары. Запись суммы содержит ещё одно число для CFL.
    struct SectorStorage {
        rotation::Turn turn; // Ось и угол от первого среза ко второму в базисе поля.
        unsigned copies; // Число секторов вокруг оси для проекции тензоров.
        bool transport; // Пересылаются ли интегральные градиенты SA.
        std::vector<SectorNode> rows; // Владеющие узлы на срезах.
        std::vector<double> sums; // Строки владельцев и места приёма в оперативной памяти.
        PartitionTransfers exchange; // Пересылает суммы только для разделённых пар.
        const SectorNode* device_rows=nullptr; // Таблица узлов на устройстве.
        const SectorImage* device_images=nullptr; // Опоры реконструкции на устройстве.
        double* device_sums=nullptr; // Буфер локальных и полученных невязок на устройстве.
        // Создаёт таблицы для всех ranks. stride — число double на передаваемый узел.
        SectorStorage(int ranks,unsigned stride):exchange(ranks,stride) {}
    };
    // Сравнивает собственные строки на срезах, запрашивая значения через read(node,out).
    template<class Read> void check_sector_rows(const Read& read);
    // Для внешнего эталона external проверяет также периодичность самого поля.
    void check_sector_sponge(bool external);
    std::unique_ptr<SectorStorage> sector_; // Пусто в расчётах без поворотного шва.
    // Достраивает хвост поля u по значениям текущей стадии и обновляет готовый кэш газа.
    void update_sector_images(double* field,EulerState* gas,bool scalar) const;
    // После обмена рёбрами добавляет к узлам среза суммы потока второй стороны.
    void complete_sector(SectorField field={});
    // Объединяет вязкий остаток и спектральную оценку после каждой сборки AES.
    void complete_sector_diffusion();
    PartitionTransfers nodes_; // Значения узлов, общие для соседних подобластей.
    PartitionTransfers edges_; // Результаты расчёта потоков на рёбрах между подобластями.
    // Владелец вязкой геометрии подобласти.
    std::unique_ptr<viscosity::Aes> aes_;
    bool compact_jacobian_ = false; // Ширину шаблона матрицы задаём до построения таблиц на CPU и GPU.
    // Обновляет замыкание LES по текущему газовому полю.
    void update_les(const std::vector<double>& state, SolverTimings& timing,
                    viscosity::Evaluation phase=viscosity::Evaluation::LesClosure);
    // Проверяет, включено ли LES-замыкание без DDES.
    bool les_active() const { return aes_ && aes_->view().les.scale!=turbulence::Scale::Off && !aes_->view().c_des; }
    // Проверяет наличие активного переноса рабочей вязкости SA.
    bool sa_active() const { return aes_ && aes_->view().sa.active; }
    // Разрешает учитывать диагональ, изменение поля и рост невязки SA при выборе шага.
    bool sa_limits_step() const { return !cfl_gas_only_ && sa_active(); }
    bool cfl_gas_only_ = false; // Режим CFL из main.txt для общего шага и LTS.
    // Формирует данные одного шага уравнения SA.
    turbulence::Step sa_step() const;
    // Выполняет выбранную операцию SA на CPU или GPU.
    void sa_apply(const turbulence::Step&, turbulence::Operation) const;
    // Вычисляет глобальную максимальную норму SA.
    double sa_max(const turbulence::Step&, turbulence::Norm,bool refresh=false) const;
    // Обменивает рабочую вязкость с соседними подобластями.
    void sa_exchange();
    // Обменивает интегралы SA, затем вычисляет нелинейный источник на объединённой ячейке.
    void complete_sector_sa(const turbulence::Step& step,bool frozen);
    // Пересчитывает поправку при каждом изменении газа или рабочей вязкости, затем передаёт её соседу.
    void prepare_sa_convection(const turbulence::Step&) const;
    // Собирает оператор SA с учётом уже подготовленных потоков и строк.
    implicit::TransportResult evaluate_sa(const std::vector<double>& state,SolverTimings& timing,bool rates_ready=false,bool rows_ready=false,
                     bool reference_only=false,bool intermediate_explicit=false);
    // Решает стадию SA с учётом готовности потоков и диффузионных строк.
    implicit::TransportResult solve_sa_stage(const std::vector<double>& state,bool rates_ready,bool rows_ready,bool reference_only,
                          bool intermediate_explicit);
    std::unique_ptr<PartitionTransfers> turbulence_exchange_; // Те же владельцы узлов, один скаляр на запись.
    std::unique_ptr<PartitionTransfers> sa_edge_exchange_; // Одна поправка на общее ребро MPI.
    // Использовать газовый шаблон для конвекции SA.
    bool sa_high_order_ = false;
    std::vector<double> host_sa_correction_; // Хранилище потока для CPU.
    double* sa_correction_ = nullptr; // Адрес на активном исполнителе, включая GPU.
    // Текущий и предыдущий шаг SA, целевое значение и допуск итераций.
    std::shared_ptr<turbulence::ScalarSolver> sa_linear_; // Разреженная скалярная система на общей топологии.
    bool sa_history_allowed_=false; // Как у газа, экстраполяция отключена при проверке стабилизации.
    void begin_sa_linear_step(bool history_allowed); // Согласует интервалы кэширования и разрешение прогноза.
    void commit_sa_linear_step(double dt); // Добавляет поле принятого слоя в историю предиктора.
    implicit::NewtonSettings sa_settings_; // Параметры того же неявного шага газа.
    // Текущий и предыдущий шаги и целевое время для модели SA.
    double sa_dt_ = 0., sa_previous_dt_ = 0., sa_target_ = 0., sa_tol_ = 0.;
    bool ddes_filter_pending_ = false; // Газ уже обновлён, а фильтр DDES ещё относится к началу шага.
    double sa_rate_dt_ = 0.; // Интервал между двумя последними балансами SA для пробного поля steady LTS.
    // Признаки двухслойной истории и неявного интегрирования SA.
    bool sa_bdf2_ = false, sa_implicit_time_ = false;
    bool sa_prediction_pending_ = false; // Газовый предиктор изменил газ при фиксированной nu_tilde.
    // Для общего и локального шага используем те же геометрию, газ и вязкие ограничения.
    residual_detail::FluxCfl cfl_grid() const;
    // Вычисляет локальные шаги по CFL и возвращает общий минимум.
    double prepare_local_steps(double cfl);
    // Уменьшает шаги до выполнения ограничения на соседних узлах.
    void limit_neighbour_steps();
    // Вся дополнительная память принадлежит опции local_time_step_neighbor_ratio.
    // Два поля dt меняются ролями: обход ни на CPU, ни на GPU не перезаписывает вход.
    struct NeighbourStepLimit {
        // Предел отношения соседних шагов и экстремумы до и после ограничения.
        double ratio = 0., before = 0., after = 0.;
        // Рабочий массив итерации распространения ограничений на CPU.
        std::vector<double> host_scratch;
        double* scratch = nullptr; // Свободное поле; второе всегда доступно через steady_steps_->values.
        // Обмен граничными значениями шагов между подобластями.
        std::unique_ptr<PartitionTransfers> halo;
    };
    // Рабочие данные ограничения шага между соседями.
    std::unique_ptr<NeighbourStepLimit> neighbour_limit_;
    std::unique_ptr<SteadyNodeSteps> steady_steps_; // Для steady резервируем память сразу, даже при старте с общего шага.
    std::vector<double> host_steps_; // При работе на GPU массив входит в общую раскладку карты.
    // Действующий способ выбора локального псевдошага.
    LocalStepMode step_mode_ = LocalStepMode::Off;
    const double* accepted_field_ = nullptr; // Поле после принятого шага на активном устройстве.
    double current_step_cfl_ = 0.; // CFL, с которым предложен шаг до ограничения расписанием.
    // Принятый множитель узлового массива, CFL принятой попытки и шаг повтора.
    double accepted_fraction_ = 1., previous_cfl_ = 0., retry_dt_ = 0.;
    unsigned retries_ = 0; // Сбрасывается только после успешного шага или переключения режима.
    // Признак загруженного состояния регулятора шага.
    bool recovered_step_ = false;
    std::uint64_t rate_samples_ = 0; // После сброса первая принятая невязка инициализирует историю.
    MeshIndex rate_capped_ = 0; // Действующая доля местного CFL меньше единицы.
    MeshIndex rate_limited_ = 0; // Сколько собственных шагов уменьшено до согласования по рёбрам.
    MeshIndex probe_row_ = ~MeshIndex(0); // Только владелец хранит номер строки для наблюдения.
    int probe_owner_ = -1; // После выбора узла его владелец известен всем процессам.
    // Максимальные узловые скорости изменения газа и рабочей вязкости.
    double gas_rate_max_ = 0., sa_rate_max_ = 0.;
    std::unique_ptr<SteadyStepSpread> step_spread_; // Одно состояние на весь процесс, независимо от числа узлов.
    bool cfl_after_limit_ = false; // В режиме auto + cfl узловой массив хранит шаги при CFL=1.
    AdaptiveStepSettings adaptive_step_; // Параметры auto действуют также после переключения из control.txt.
    double applied_ratio_ = 0.; // Отношение шагов, разрешённое при выборе принятого шага.
    // Поля пар (газ, SA) нужны только при проверке по шаблону. Строки реконструкции общие с потоком.
    struct StencilRateStorage {
        // Рабочие значения критерия в узлах и на рёбрах.
        double *nodes = nullptr, *edges = nullptr;
        // Владельцы соответствующих массивов при расчёте на CPU.
        std::vector<double> host_nodes, host_edges;
        unsigned stride = 2; // При наблюдении за узлом пересылаем также источник каждой оценки.
        // Обмен значениями критерия на стыке подобластей.
        std::unique_ptr<PartitionTransfers> node_exchange, edge_exchange;
    };
    // Данные проверки невязки на шаблоне реконструкции.
    std::unique_ptr<StencilRateStorage> stencil_rates_;
    // Межпроцессное ребро вычисляет тот же владелец, который строил обе строки его реконструкции.
    void collect_stencil_rates(const double* sa_rate, const EulerFluxResult* flux);
    bool rate_control_ = false; // Память под историю нужна только при включённом ограничителе.
    // Сохранённые узловые значения для сравнения соседних шагов.
    double* rate_history_ = nullptr;
    std::vector<double> host_rate_history_; // Три double на собственный узел для steady, включая переключение из control.txt.
    double minimum_step_ = 0., maximum_step_ = 0.; // Границы в единицах узлового массива.
    bool need_pressure_rate_ = false; // Резервируем рабочую память только при заказе dp_dt.
    std::unique_ptr<PartitionTransfers> pressure_exchange_; // Передаёт dp/dt от владельцев узлов.
    // Включает сбор времени операций подобласти.
    bool track_time_ = false;
    std::vector<diagnostic::Moments> moments_; // На CPU хранит средние в расчётной нумерации.
#ifdef AERO_WITH_KOKKOS_GPU
    double* device_pressure_rate_ = nullptr; // По одному double на собственный узел.
    const double* device_heights_ = nullptr; // Высоты загружаются один раз при подготовке GPU.
    diagnostic::Moments* device_moments_ = nullptr; // Владельцем памяти остаётся PartitionGpu.
#endif
    unsigned width_;           // Число консервативных переменных в одном узле.
    const double* volumes_;    // Объёмы контрольных ячеек в расчётной нумерации.
    const double* heights_;    // Наименьшая высота у узла; nullptr для CFL по площадкам.
    const std::vector<Id>&
        ids_; // Исходный номер каждого локального узла или его периодического представителя.
    const std::vector<int>& owners_;                 // MPI-процесс, отвечающий за каждый узел.
    const Processes& world_;                         // Все процессы этого расчёта.
    // Выделяет узловой кэш газовых параметров для расчёта потоков.
    void prepare_nodal_gas(); // Резервирует одну запись на собственный или удалённый узел.
    std::vector<residual_detail::FaceNormal> normals_; // Направление потока на каждом ребре, на CPU.
    std::vector<EulerState> nodal_gas_; // Величины текущей стадии для рёбер на CPU.
    bool gas_current_ = false; // В однопроцессном расчёте стадия обновляет сразу и поле, и этот массив.
    PartitionStencil stencil_;                       // Строки реконструкции и дополнительные удалённые узлы.
    std::vector<ProfileState> boundary_profiles_; // Профили физических площадок в порядке сборки потоков.
    sem::Inlets inlets_;       // Только площадки с активными пульсациями скорости.
    double boundary_time_ = 0.; // Время текущей стадии, включая повтор после отказа.
    std::vector<residual_detail::Surface> surfaces_; // Сначала рёбра, затем части физических границ.
    std::vector<EulerFluxResult> flux_;              // Потоки для каждой поверхности при расчёте на CPU.
    bool split_faces_=false; // Разбивать ли невязкий пакет для перекрытия обмена MPI.
    bool pg_wall_loads_=false; // Во время вывода Д2 граничные потоки содержат вязкие силы на газ.
    Id export_end_=0; // Конец префикса, содержащего все отправляемые рёбра MPI.
    std::vector<Id> compute_; // Индексы поверхностей, на которых процесс сам вычисляет поток.
    std::vector<residual_detail::Index> offsets_;          // Начало списка поверхностей каждого узла.
    std::vector<residual_detail::OrientedFace> incidence_; // Связи узлов с прилегающими поверхностями.
    residual_detail::Geometry grid_{}; // Представление этих массивов для вычислительных ядер.
    std::unique_ptr<implicit::BdfStep> bdf_; // Матрица и рабочие поля между неявными шагами.
};
}
#endif
