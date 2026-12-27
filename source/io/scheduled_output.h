#ifndef AERO_IO_SCHEDULED_OUTPUT_H
#define AERO_IO_SCHEDULED_OUTPUT_H
#include "diagnostic_fields.h"
#include "output_settings.h"
#include "flow_values.h"
#include <functional>
#include <map>

namespace aero {
class OutputQueue;
// Сколько узлов газа нужно передать с устройства для текущей выборки.
enum class OutputReadback {
    None,     // Параметры шага и интегралы не требуют копирования поля.
    Probes,   // Только доноры точек history.txt.
    Surfaces, // Все доноры срезов и точек.
    Full      // Диагностические поля, объёмный снимок или recovery.
};
// Публикует готовый снимок одной операцией. При ошибке сохраняется предыдущий выходной файл.
class StagedFieldFile {
public:
    // Создаёт временный путь для последующей публикации законченного снимка.
    explicit StagedFieldFile(const std::string& path);
    // Освобождает принадлежащие объекту ресурсы при завершении его времени жизни.
    ~StagedFieldFile();
    // Запрещает копирование, чтобы ресурсы объекта сохраняли единственного владельца.
    StagedFieldFile(const StagedFieldFile&) = delete;
    // Запрещает копирование, чтобы ресурсы объекта сохраняли единственного владельца.
    StagedFieldFile& operator=(const StagedFieldFile&) = delete;
    // Возвращает путь временного файла незавершённого снимка.
    const std::string& temporary() const { return temporary_; }
    // Переименовывает законченный временный файл в итоговый путь.
    void publish(bool replace);
    // Отзывает созданное этой попыткой имя серии при ошибке публикации соседнего файла.
    void withdraw() noexcept;

private:
    // Конечное имя снимка и путь для записи перед публикацией.
    std::string path_, temporary_;
    bool created_ = false; // Только успешная публикация без замены даёт право удалить результат.
};

// Выбирает физическую или диагностическую величину для столбца вывода.
Field output_field(const std::string& name, FieldPrecision precision = FieldPrecision::Float64);

// Все зоны используют общую последовательность принятых шагов и моментов записи.
struct FieldAverage {
    // Количество учтённых отсчётов в текущем окне.
    std::uint64_t count = 0;
    // Число значений в одной строке накопителя.
    unsigned columns = 0;
    // Суммы значений по выходным строкам и столбцам.
    std::vector<double> sums;
    // Номер последнего учтённого шага для защиты от повторного накопления.
    std::uint64_t last_sample = 0;
    // Добавляет строки выбранных полей в суммы окна на принятом шаге step.
    void sample(std::uint64_t step, const FieldRows&, const std::vector<std::size_t>& slots, std::size_t nodes);
};

// Общее расписание мгновенных полей, окон усреднения и таблиц датчиков.
class OutputSchedule {
public:
    // Создаёт расписание зон и выбирает их столбцы по размерности задачи.
    OutputSchedule(const std::vector<OutputZone>& zones, unsigned dimension);
    // Переносит расписание за восстановленные шаг и время, исключая повтор старых снимков.
    void resume(std::uint64_t step, double time);
    // Ограничивает шаг ближайшим сроком записи активной зоны.
    double limit_dt(double time, double candidate) const;
    // Возвращает ближайший срок записи после физического времени time.
    double next_deadline(double time) const;
    // Проверяет, наступил ли шаг или физическое время записи зоны.
    bool due(std::uint64_t step, double time, bool final_field = false) const;
    // Выбирает минимальный набор данных для всех наступивших сроков этого шага.
    OutputReadback readback(std::uint64_t step, double time) const;
    // Проверяет, понадобится ли столбец хотя бы одной зоне именно в этом снимке.
    bool column_due(unsigned column, std::uint64_t step, double time, bool final_field) const;
    // Возвращает true, если на шаге step в момент time нужны силы history или панели FW-H.
    // Учитывает последнюю запись final_field и не сдвигает сроки зон.
    bool wall_load_due(std::uint64_t step, double time, bool final_field = false) const;
    // Записывает одну зону с выбранными столбцами.
    using Writer = std::function<void(const OutputZone&, const std::vector<unsigned>& columns, bool sample, bool publish)>;
    // Проверяет наличие активных зон вывода.
    bool has_zones() const { return !zones_.empty(); }
    // Проверяет наличие активного окна с ключом восстановления key.
    bool uses_average(const std::string& key) const;
    // Записывает зоны, срок которых наступил на принятом шаге.
    void write_due(std::uint64_t step, double time, const Writer& writer, bool final_field = false);

private:
    // Расписание и выбранные столбцы одной зоны с отметкой последней записи.
    struct Zone {
        // Настройки этой зоны вывода.
        OutputZone config;
        // Индексы выводимых компонент.
        std::vector<unsigned> columns;
        // Следующий интервал расписания и последний записанный шаг.
        std::uint64_t next_tick = 1, last_step = 0;
        // Номер окна усреднения, начиная с единицы.
        std::uint64_t window = 1;
        // Признак уже выполненной записи зоны.
        bool wrote = false;
        // Возвращает момент закрытия текущего окна.
        double window_end() const;
        // Проверяет, достигнута ли граница окна в момент time.
        bool closing(double time) const;
        // Проверяет, нужен ли отсчёт на указанном шаге и в заданный момент.
        bool sampling(std::uint64_t step, double time) const;
        // Вычисляет ближайшее физическое время записи зоны по целочисленному номеру срока.
        double deadline() const;
        // Проверяет, наступил ли шаг или физическое время записи зоны.
        bool due(std::uint64_t step, double time, bool final_field = false) const;
    };
    // Состояние расписания отдельно по зонам.
    std::vector<Zone> zones_;
};

// Записывает выбранные поля локальной сетки в файлы зон.
class LocalFieldOutput {
public:
    // Инициализирует объект стандартными значениями его полей.
    LocalFieldOutput() = default;
    // Подготавливает локальную запись полей. Для визуализации сетка должна жить до последней записи.
    LocalFieldOutput(const std::string& directory, const Mesh& mesh, double gamma,
                     std::vector<std::uint64_t> node_dof, std::size_t state_nodes, const LinearBackground& background = {});
    // Формирует выбранные поля и записывает снимок зоны в нужном формате.
    void write(const OutputZone& zone, const std::vector<unsigned>& columns, std::uint64_t step, double time,
               const std::vector<double>& state,const diagnostic::Fields& scalars={}, OutputQueue* queue=nullptr) const;

private:
    const Mesh* mesh_ = nullptr; // Невладеющая ссылка на исходную геометрию для визуализации.
    // Каталог для выходных файлов.
    std::string directory_;
    // Заголовок снимка с описанием сетки.
    FieldSnapshot metadata_;
    // Соответствие исходных узлов степеням свободы.
    std::vector<std::uint64_t> node_dof_;
    // Число узлов локального поля.
    std::size_t nodes_ = 0;
    // Показатель адиабаты для преобразования состояния.
    double gamma_ = 0;
    // Стационарный фон для вывода пульсаций.
    LinearBackground background_;
};

// Связывает расписание зон с записью снимков поля.
class ScheduledOutput : public OutputSchedule {
public:
    // Связывает расписание зон с геометрией и полями для записи снимков.
    ScheduledOutput(const std::vector<OutputZone>& zones, const std::string& directory, const Mesh& mesh,
                    double gamma, std::vector<std::uint64_t> node_dof = {}, std::size_t state_nodes = 0);
    // Формирует выбранные поля и записывает снимок зоны в нужном формате.
    void write(std::uint64_t step, double time, const std::vector<double>& state);

private:
    // Записывает поля текущего процесса по расписанию.
    LocalFieldOutput local_;
    // Накопители полей по ключу расписания зоны.
    std::map<std::string, FieldAverage> averages_;
    // Индексы строк состояния для выборки по выходной сетке.
    std::vector<std::size_t> slots_;
    // Показатель адиабаты газа для вычисления выходных величин.
    double gamma_;
    // Пространственная размерность выходной сетки.
    unsigned dimension_;
};
}
#endif
