#ifndef AERO_PARTITION_OUTPUT_H
#define AERO_PARTITION_OUTPUT_H
#include "../io/diagnostic_fields.h"
#include "../io/submesh.h"
#include "wall_history.h"
#include "../io/field_history.h"
#include "../io/async_output/queue.h"
#include "surface_sampling.h"
#include "indexed_io.h"
#include "../bc/bc.h"
#include <map>
#include <functional>
#include "mpi_periodic.h"
#include "../io/scheduled_output.h"

namespace aero {
struct RunSettings;
class PartitionOperator;

// Одно соответствие между номерами сетки и строками файлов для полей и восстановления.
struct PartitionFileLayout {
    FieldNodeSelection selection; // Исходные номера узлов, отпечаток сетки и её глобальные размеры.
    // Все узлы раздела в порядке сумм усреднения, включая общие узлы при восстановлении.
    std::vector<OwnedNode> average_rows;
    std::vector<OwnedNode> rows;  // Строки, за которые отвечает этот процесс в общем файле.
    std::string rank_directory;   // Имя подкаталога процесса относительно каталога результатов.
    bool global_fields = false;   // Есть хотя бы одна зона с коллективной записью в общий файл.
    bool local_fields = false;    // Есть хотя бы одна зона с записью из локальной части сетки.

    // Согласует размеры сетки, проверяет пути зон и находит узлы для выборочного ввода-вывода.
    PartitionFileLayout(const RunSettings& run, const MeshPartition& part, const PeriodicPartition* seam,
                        const Processes& world);
};

// Пишет все зоны по общему расписанию и выбирает способ записи по настройке зоны.
class PartitionOutput {
public:
    OutputSchedule schedule; // Номера шагов и моменты записи, общие для всех процессов.

    // Готовит каталоги и передаёт локальному выводу нумерацию расчётных узлов.
    PartitionOutput(const RunSettings& run, const MeshPartition& part, const PartitionFileLayout& layout,
                    const Processes& world, const std::string& directory, std::vector<MeshIndex>& node_dof,
                    PartitionOperator* op, const BoundaryPatches& patches, std::map<std::string,FieldAverage>& averages);

    // Записывает назначенные зоны из одного уже доступного на CPU состояния.
    void write(std::uint64_t step, double time, const std::vector<double>& state, bool final_field = false,const diagnostic::Fields& scalars={});
    // При пакетном выводе нескольких блоков параметры принятого шага уже известны.
    void set_step(history::Step step) { step_=step; }
    // Объединяет индексы для выборочной выгрузки с GPU.
    std::vector<MeshIndex> surface_slots();
    // Длина начального участка списка, достаточного для мониторинга в точках.
    std::size_t probe_count() const { return probe_count_; }
    // До обновления потоков сохраняет диагностику попытки для предстоящих таблиц.
    void begin_step(std::uint64_t number, double time, double cfl, double dt);
    // Проверяет, запрошена ли хотя бы одна таблица.
    bool monitors() const { return !tables_.empty(); }
    // Получает тот же вид силового оператора, что и при записи интегралов в history.
    using ForceReader=std::function<history::Force(const std::vector<double>&,double)>;
    // Привязывает выбранные площадки зоны к исходным узлам FW-H на данном ранге.
    // select заполняет список граней, read выдаёт состояние на нужном устройстве.
    void bind_panels(const OutputZone& zone,const std::vector<residual_detail::Surface>& faces,
                     const std::function<void(history::Wall&)>& select,ForceReader read);
    // Завершает выдачу всех файлов ранга перед публикацией контрольной точки.
    void flush();
    // Продолжает запись историй из исходного каталога на восстановленном шаге.
    void resume_histories(const std::string& original, std::uint64_t step, double time) {
        previous_directory_=original;
        recovered_step_=step;
        recovered_time_=time;
    }

private:
    PartitionOperator* op_;          // Владелец потоков, вычислительных площадок и шага.
    bool steady_; // Псевдовремя не поворачивает векторы нагрузок Frozen Rotor.
    std::map<std::string,history::Monitor> tables_; // Секции по уникальному имени history.txt.
    history::Step step_{};           // Параметры последней попытки до команды управления.
    std::size_t probe_count_=0;      // Число уникальных узлов датчиков на этом ранге.
    bool local_values_=false;        // Нужны ли узловые характеристики шага.
    // Собирает нагрузки, затем записывает параметры шага, тягу, момент и коэффициенты принятого слоя.
    void write_summary(const OutputZone&,std::uint64_t,double,const std::vector<double>&);
    // Метаданные подсетки, точки интерполяции и схема записи среза.
    // Разреженная группировка физических площадок по узлам акустической поверхности.
    struct Panels {
        history::Wall wall; // Локальные площадки одной метки и их номера на устройстве.
        ForceReader read; // Получает актуальные указатели на каждый принятый слой.
        std::vector<size_t> offsets,indices; // Номера площадок каждой строки slice.sources.
        std::vector<Coordinate> values; // Силы на газ по площадкам в осях оператора.
        Coordinate* device=nullptr; // Временный массив GPU, памятью владеет wall.storage.

        // Заполняет values на CPU или копирует с GPU силы для слоя force.
        void sample(history::Force force);
        // Складывает части узла i и возвращает силу в осях исходной сетки.
        Coordinate sum(size_t i,const history::Force& force,bool sliding) const;
    };
    struct SliceOutput {
        std::unique_ptr<Panels> panels; // Только для вязкой непроницаемой стенки FW-H.
        bool probes=false;                  // Облако точек, включая ранги без собственных доноров.
        std::vector<history::Point> points; // Имена и координаты датчиков для CSV на ранге 0.
        std::unique_ptr<history::Samples> local; // Параметры шага только для заказавших их датчиков.
        std::unique_ptr<Mesh> geometry;      // Сетка среза хранится только для заказанной визуализации на ранге 0.
        FieldSnapshot metadata;             // Геометрия и отпечаток именно подсетки.
        std::vector<Coordinate> areas;       // Ориентированные веса квадратуры только для компактных историй на ранге 0.
        std::vector<double> swept;           // Расход сетки через каждую площадку, объём за единицу времени.
        std::vector<Coordinate> velocities;  // Скорости площадок только для трёх столбцов ближнего поля.
        std::vector<size_t> offsets;        // Строки разреженной матрицы интерполяции.
        size_t donors_per_point = 0;        // При одинаковых шаблонах длины 1, 4 или 8 смещения вычисляются напрямую.
        // Веса интерполяции от узлов раздела к точкам поверхности.
        std::vector<SurfaceWeight> weights;
        std::vector<OwnedNode> sources;     // На каждом ранге только принадлежащие ему строки.
        std::vector<std::vector<MeshIndex>> received_ids; // Порядок доноров каждого ранга, только на корневом.
        // Число элементов исходного набора для формирования среза.
        std::size_t source_count = 0;
    };
    // Подготовленные срезы по именам выходных зон.
    std::map<std::pair<std::string,FieldLocation>,SliceOutput> slices_;
    FieldHistoryBuffer surface_buffer_; // Одна рабочая область ранга 0 для истории всех поверхностей.
    // Открытые файлы многокадровых полей по имени зоны.
    std::map<std::string,FieldHistoryWriter> histories_;
    HistoryReference history_reference_; // Один фон расчёта для всех поверхностных серий.
    Coordinate source_wind_{};           // Вектор внешнего потока для нагрузок с фиксированным фоном.
    // Исходный каталог контрольной точки при продолжении расчёта.
    std::string previous_directory_;
    // Номер шага, с которого возобновлена запись.
    std::uint64_t recovered_step_=0;
    // Физическое время восстановленного состояния.
    double recovered_time_=0.;
    // Строит общие шаблоны срезов и датчиков, для Cp проверяет принадлежность стенке.
    void prepare_surfaces(const RunSettings&,const MeshPartition&,const BoundaryPatches&);
    // Готовит метки стенок, нормировку и площадки интегрирования.
    void prepare_walls(const RunSettings&,const MeshPartition&,const BoundaryPatches&,
                       const std::vector<MeshIndex>& node_dof);
    // Поля сначала вычисляются в размерности исходной задачи (в срез 3D входит и uz).
    // Интерполируем именно заказанные столбцы, включая производные и пульсации.
    void write_slice(const OutputZone&,const std::vector<unsigned>&,std::uint64_t,double,
                     const std::vector<double>&,const diagnostic::Fields&);
    // Исходный номер, локальная строка и координаты узла стенки.
    struct WallNode {
        MeshIndex id, slot; // Исходный номер узла и его номер в массиве расчётных значений.
        // Координаты узла стенки в исходной сетке.
        Coordinate point;
    };
    // Наборы узлов по именам стеночных зон.
    std::map<std::string,std::vector<WallNode>> walls_;
    // Опорное давление и скоростной напор для коэффициента давления.
    double reference_pressure_=0., dynamic_pressure_=0.;
    // Единая нормировка Cp для узлового снимка и наблюдений на стенке.
    double pressure_coefficient(double p) const { return (p-reference_pressure_)/dynamic_pressure_; }
    // Для Cp в файл попадают только узлы указанной стенки. На общей границе
    // двух разделов один и тот же исходный номер попадает в общий снимок один раз.
    void write_wall(const OutputZone&, std::uint64_t, double, const std::vector<double>&, const diagnostic::Fields&);
    // Накопленные окна усреднения, которыми владеет вызывающий код.
    std::map<std::string,FieldAverage>& averages_;
    // Индексы выбранных строк для накопления выходных полей.
    std::vector<std::size_t> sample_slots_;
    const Processes& world_;            // Участники коллективной записи полей.
    const PartitionFileLayout& layout_; // Нумерация узлов принадлежит постановке расчёта.
    std::string directory_;             // Корень результатов текущего запуска или продолжения.
    LinearBackground background_; // Величины фона для вычисления пульсации энергии.
    double gamma_;                      // Показатель адиабаты для вычисления полей газа.
    std::unique_ptr<Mesh> global_mesh_; // Полная геометрия из .mdec только на ранге 0 для общей визуализации.
    LocalFieldOutput local_;            // Метаданные сетки и нумерация локального вывода.
    // Разрушается первой, пока открытые истории, расписание и геометрия доступны писателю.
    std::unique_ptr<OutputQueue> queue_;
    // Опция zip передаёт готовые поля фоновой записи.
    OutputQueue* queue_for(const OutputZone& zone) const { return zone.zip ? queue_.get() : nullptr; }
};
}
#endif
