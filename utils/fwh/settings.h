#pragma once
#include "kernel.h"
#include <map>
#include <string>
#include <vector>

namespace aero {
namespace fwh {
// Настройки одного куска с однозначным способом ориентации всех площадок.
struct Surface {
    std::string label;                 // Имя столбцов идентифицирует микрофон, имя файла — кусок.
    std::string mesh;                  // Геометрия .mesh либо .submesh.
    std::vector<std::string> history;  // Пути к последовательным сегментам .fields.
    std::vector<std::string> sources{""}; // Явное разложение стенки либо один полный сигнал без суффикса.
    std::string normals;               // inside, mesh либо flip.
    Coordinate inside{};               // Внутренняя точка для режима inside.
};

// Настройки одного запуска постпроцессора.
struct Settings {
    std::vector<std::string> options;    // Явно заданные строки [fwh] для протокола запуска.
    Medium medium{};                     // Параметры распространения звука.
    std::vector<Term> terms{Term::Total}; // По одной таблице на выбранный вклад.
    std::string directory;               // Каталог инпутника и выходных таблиц.
    std::map<std::string,std::string> scratch_paths; // Исходный путь истории -> временная копия.
    bool cuda = false;                   // Исполнитель интеграла.
    std::vector<int> devices;            // Номера видимых устройств по локальному рангу.
    int threads = 0;                     // Размер команды OpenMP на процесс, 0 сохраняет выбор среды.
    size_t block_mib = 0;                // Целевой размер блока на процесс, 0 внутри программы означает auto.
    double dt = 0.;                      // Шаг наблюдения, в единицах времени истории.
    double tmin, tmax;                   // Запрошенные границы времени наблюдения.
    std::vector<Surface> surfaces;       // Куски в порядке объявления.
    std::vector<std::string> names;      // Имена контрольных точек для заголовков TSV.
    std::vector<Coordinate> microphones; // Координаты в системе сетки.
};

// Разбирает файл настроек, разрешает относительные пути и проверяет обязательные ключи.
Settings read_settings(const std::string& path);
// Формирует имя таблицы куска, оставляя прежнее имя для полного сигнала.
inline std::string table_name(const Surface& surface,Term term,const std::string& source="") {
    return surface.label+(source.empty() ? "" : "_"+source)+
           (term==Term::Far ? "_1r.tsv" : term==Term::Near ? "_1r2.tsv" : ".tsv");
}
}
}
