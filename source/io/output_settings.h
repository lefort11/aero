#ifndef AERO_IO_OUTPUT_SETTINGS_H
#define AERO_IO_OUTPUT_SETTINGS_H

#include "fields.h"
#include <limits>
#include <memory>

namespace aero {
namespace history { struct Settings; }
namespace fwh { struct Motion; }
// Способ хранения результатов одной зоны. Значения совпадают с параметром multi в output.txt.
enum class OutputFileMode {
    Replace = 0,  // Последний снимок заменяет предыдущий файл.
    Numbered = 1, // Каждый снимок получает отдельный файл с номером шага.
    Append = 2    // Все кадры поверхности дописываются в один бинарный файл истории.
};

// Параметры файла, набора полей и расписания одной зоны вывода.
struct OutputZone {
    // Имя секции и путь к выходному файлу относительно каталога результатов.
    std::string name, file;
    std::shared_ptr<const fwh::Motion> motion; // Закон перехода к неподвижным осям для снимков.
    std::string block; // Выбор сетки для многоблочного снимка, пустое имя означает все блоки.
    // Для таблицы из history.txt расписание общее со снимками, получатель отдельный.
    std::shared_ptr<history::Settings> monitor;
    // Порядок полей в снимке этой зоны.
    std::vector<std::string> variables;
    // У непроницаемой стенки сохраняем только избыточное давление на узлах её сетки.
    bool fwh_wall() const { return !variables.empty() && variables.front()=="fwh_wall"; }
    // Компактная зона содержит только одну или обе группы источников.
    bool compact_sources() const {
        return !variables.empty() && (variables.front()=="fwh_1r" || variables.front()=="fwh_1r2");
    }
    // Массовый поток нужен для дальнего члена и записывается один раз при выборе обеих групп.
    bool source_mass() const {
        return compact_sources() && (variables.front()=="fwh_1r" || variables.size()==2);
    }
    std::string wall_label; // Метка твёрдой границы для отдельного файла Cp или истории fwh_wall.
    std::string submesh; // Путь к геометрии среза и таблице интерполяции.
    FieldLocation location = FieldLocation::Node; // Узлы поверхности или центры её ячеек.
    std::string average_key; // Идентификатор состава полей и расписания для восстановления окна.
    // Включает усреднение отсчётов по окнам.
    bool average = false;
    // Длина окна в единицах физического времени.
    double interval = 0.;
    // Начало и конец периода записи в единицах физического времени.
    double tmin = 0., tmax = std::numeric_limits<double>::infinity();
    // Интервал в принятых шагах. Для расписания по физическому времени используется every_time.
    std::uint64_t every_steps = 0;
    // Интервал снимков в единицах физического времени.
    double every_time = 0;
    // По умолчанию любая зона хранит последний снимок по указанному пути.
    OutputFileMode multi = OutputFileMode::Replace;
    // Проверяет, входит ли номер шага в имя выходного файла.
    bool numbered() const { return multi == OutputFileMode::Numbered; }
    // Проверяет, требуется ли писатель многокадровой истории поверхности.
    bool appends_history() const { return multi == OutputFileMode::Append; }
    // В MPI общая зона записывается одним файлом в исходной нумерации, локальная — по разделам.
    bool global = false;
    // Дополнительные файлы визуализации публикуются рядом с основным снимком.
    bool tecplot = false; // Запрашивает двоичный файл Tecplot PLT.
    bool vtk = false;     // Запрашивает двоичный файл VTK Legacy.
    // Проверяет, нужна ли геометрия для записи дополнительных файлов.
    bool visualize() const { return tecplot || vtk; }
    // Кодирование данных зоны при записи на диск.
    FieldFormat format = FieldFormat::Binary;
    FieldPrecision precision = FieldPrecision::Float64; // Точность физических полей при записи этой зоны.
    bool zip = false; // Потоковое сжатие основного .fields этой зоны без потерь.
    // Явный формат сжатия работает и при синхронной записи.
    bool compressed() const { return zip || format == FieldFormat::Lzma || format == FieldFormat::Zstd; }
    // Возвращает формат сохранения кадров этой зоны в общем файле.
    FieldFormat history_format() const {
        return format == FieldFormat::Binary && zip ? FieldFormat::Lzma : format;
    }
};

// Читает секции output.txt или при tables=true таблицы history.txt. Отсутствующий файл
// даёт пустой список, неизвестные ключи history.txt всегда считаются ошибкой.
std::vector<OutputZone> read_output_zones(const std::string& path, std::vector<std::string>* warnings = nullptr, bool tables = false);
// Проверяет расписание, допустимые имена полей и пересечения выходных путей.
void validate_output_zones(const std::vector<OutputZone>& zones);
// Формирует имя файла снимка по настройкам зоны и номеру шага.
std::string output_filename(const OutputZone& zone, std::uint64_t step);
// Заменяет последнее расширение, сохраняя каталог и номер шага.
std::string visualization_filename(const std::string& name, const char* suffix);
// Нормализует имя для проверки, могут ли две зоны записать в один файл.
std::string output_path_key(std::string file);
}
#endif
