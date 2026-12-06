#ifndef AERO_PARTITION_OUTPUT_H
#define AERO_PARTITION_OUTPUT_H
#include "../io/diagnostic_fields.h"
#include "../io/submesh.h"
#include "../io/field_history.h"
#include "../io/async_output/queue.h"
#include "surface_sampling.h"
#include "indexed_io.h"
#include "../bc/bc.h"
#include <map>
#include "mpi_periodic.h"
#include "../io/scheduled_output.h"

namespace aero {
struct RunSettings;

// Одно соответствие между номерами сетки и строками файлов для полей и восстановления.
struct PartitionFileLayout {
    FieldNodeSelection selection; // Исходные номера узлов, отпечаток сетки и её глобальные размеры.
    std::vector<OwnedNode> average_rows; // All mesh nodes on this rank, including shared nodes on recovery.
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
                    MeshIndex state_nodes, const BoundaryPatches& patches, std::map<std::string,FieldAverage>& averages);

    // Записывает назначенные зоны из одного уже доступного на CPU состояния.
    void write(std::uint64_t step, double time, const std::vector<double>& state, bool final_field = false,const diagnostic::Fields& scalars={});
    std::vector<MeshIndex> surface_slots() const;
    // Завершает выдачу всех файлов ранга перед публикацией контрольной точки.
    void flush() { if (queue_) queue_->flush(); }
    void resume_histories(const std::string& original, std::uint64_t step, double time) {
        previous_directory_=original;
        recovered_step_=step;
        recovered_time_=time;
    }

private:
    // Метаданные подсетки, точки интерполяции и схема записи среза.
    struct SliceOutput {
        std::unique_ptr<Mesh> geometry;      // Сетка среза хранится только для заказанной визуализации на ранге 0.
        FieldSnapshot metadata;             // Геометрия и отпечаток именно подсетки.
        std::vector<Coordinate> areas;       // Ориентированные веса квадратуры только для компактных историй на ранге 0.
        std::vector<size_t> offsets;        // Строки разреженной матрицы интерполяции.
        size_t donors_per_point = 0;        // При одинаковых шаблонах длины 1, 4 или 8 смещения вычисляются напрямую.
        std::vector<SurfaceWeight> weights;
        std::vector<OwnedNode> sources;     // На каждом ранге только принадлежащие ему строки.
        std::vector<std::vector<MeshIndex>> received_ids; // Порядок доноров каждого ранга, только на корневом.
        // Число элементов исходного набора для формирования среза.
        std::size_t source_count = 0;
    };
    // Подготовленные срезы по именам выходных зон.
    std::map<std::pair<std::string,FieldLocation>,SliceOutput> slices_;
    FieldHistoryBuffer surface_buffer_; // Одна рабочая область ранга 0 для истории всех поверхностей.
    std::map<std::string,FieldHistoryWriter> histories_;
    HistoryReference history_reference_; // Один фон расчёта для всех поверхностных серий.
    Coordinate source_wind_{};           // Вектор внешнего потока для нагрузок с фиксированным фоном.
    std::string previous_directory_;
    std::uint64_t recovered_step_=0;
    double recovered_time_=0.;
    void prepare_surfaces(const RunSettings&,const MeshPartition&);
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
    // Для Cp в файл попадают только узлы указанной стенки. На общей границе
    // двух разделов один и тот же исходный номер попадает в общий снимок один раз.
    void write_wall(const OutputZone&, std::uint64_t, double, const std::vector<double>&, const diagnostic::Fields&);
    std::map<std::string,FieldAverage>& averages_;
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
    // Только zip=1 передаёт готовые поля фоновой записи.
    OutputQueue* queue_for(const OutputZone& zone) const { return zone.zip ? queue_.get() : nullptr; }
};
}
#endif
