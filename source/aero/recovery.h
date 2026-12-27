#ifndef AERO_RECOVERY_H
#define AERO_RECOVERY_H
#include "../io/settings.h"
#include "../io/scheduled_output.h"
#include "indexed_io.h"
#include "../io/diagnostic_fields.h"
#include <memory>
#include <limits>

namespace aero {
// Строки следуют исходным номерам узлов. Каждый процесс записывает свои узлы вместе с их периодическими копиями.
// При восстановлении значения соседей заполняются обменом.
struct ScalarHistory {
    std::vector<double> current, previous; // Поле SA и предыдущий слой BDF2 в расчётной нумерации.
};
// Управляет записью и восстановлением контрольных точек расчёта.
class Recovery {
public:
    // Связывает контрольные точки с настройками, сеткой и собственными узлами процесса.
    Recovery(const RunSettings& run, const Processes& world, std::uint64_t count, unsigned dimension,
             std::string mesh_sha256, const std::vector<OwnedNode>& nodes);
    // Освобождает принадлежащие объекту ресурсы при завершении его времени жизни.
    ~Recovery();
    // При --recover продолжает расчёт из выходного каталога. При заданном initial_file
    // читает текущие газ и SA в качестве начальных полей нового расчёта, со своим отсчётом времени.
    // Возвращает false, если расчёт стартует с формулы или файла полей и читать контрольную точку не нужно.
    bool restore(std::vector<double>& state, std::vector<double>& initial, const std::string& initial_file = {});
    // Записывает данные владельцев в другой слот и завершает запись проверенным заголовком.
    void save(std::uint64_t step, double time, const std::vector<double>& state,
              const std::vector<double>& initial);
    // Только промежуточные точки подчиняются расписанию. Итоговую пишет интегратор.
    bool due(std::uint64_t step) const;
    // Возвращает каталог полей текущего запуска или продолжения.
    const std::string& fields_directory() const { return fields_; }
    // Номер последнего принятого шага в контрольной точке.
    std::uint64_t step = 0;
    // Расчётное время этого шага.
    double time = 0;
    double steady_reference = -1.; // Норма невязки исходного поля. Отрицательное значение означает отсутствие записи.
    // Нормирует невязку на сохранённый начальный уровень.
    double relative_steady_residual(double norm) const {
        if (steady_reference > 0.) return norm / steady_reference;
        return norm == 0. ? 0. : std::numeric_limits<double>::infinity();
    }
    std::string stabilization_state; // CFL, счётчик успешных шагов и глобальные номера отмеченных узлов.
    // Незавершённые окна усреднения по ключам расписания.
    std::map<std::string,FieldAverage> averages;
    // Порядок узлов при записи и чтении накопленных сумм.
    const std::vector<OwnedNode>* average_rows = nullptr;
    bool has_samples = false; // Признак формата одинаков и на процессе с пустой подобластью.
    std::vector<diagnostic::Moments> samples; // Средние и последние значения для продолжения с тем же dt.
    std::unique_ptr<ScalarHistory> scalar; // Выделяется только для расчёта с уравнением SA.
    implicit::BdfHistory history; // Предыдущий слой и фактический шаг, если они есть в файле BDF2.

private:
    struct Lock;
    // Блокировка каталога исключает одновременную запись контрольных точек разными запусками.
    std::unique_ptr<Lock> lock_;
    // Настройки записи и проверки совместимости контрольной точки.
    const RunSettings& run_;
    // Группа процессов распределённого расчёта.
    const Processes& world_;
    // Число исходных узлов. Каждому соответствует одна запись независимо от разбиения.
    std::uint64_t count_;
    // Число консервативных компонент в текущем и начальном состояниях узла.
    unsigned width_;
    // Хеш сетки привязывает файл к геометрии, fields_ задаёт каталог полей текущего продолжения.
    std::string hash_, fields_;
    // Соответствие собственных узлов глобальным записям.
    const std::vector<OwnedNode>& nodes_;
    // Номер последнего принятого слота. Следующая запись идёт в противоположный.
    int last_ = -1;
    // Формирует путь одного из чередующихся файлов контрольных точек.
    std::string path(int slot) const;
};
}
#endif
