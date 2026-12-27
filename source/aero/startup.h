#ifndef AERO_STARTUP_H
#define AERO_STARTUP_H
#include "../io/settings.h"
#include "../io/output_paths.h"
#include "../mesh/partition.h"

namespace aero {
class Processes;
// Читает постановку в directories на всех процессах world и выполняет
// расчёт или экспорт геометрии. Возвращает код завершения программы.
int run_case(const RunDirectories& directories, const Processes& world);
// Возвращает сетку текущего процесса world для расчёта или экспорта по настройкам run.
// При archive читает назначенные планом layout листья .mdec. Для распределённого
// шаблона сохраняет в stencil_input открытый архив. Ход чтения печатает процесс 0.
MeshPartition load_case_mesh(const RunSettings& run, const Processes& world, bool archive,
                             const LeafLayout& layout, std::unique_ptr<PartitionInput>* stencil_input = nullptr);
// Печатает предупреждения из run в out только на ведущем процессе world.
void print_input_warnings(const RunSettings& run,const Processes& world,std::ostream& out);
// Печатает параметры, по которым фактически запускается расчёт.
void show_settings(const RunSettings&);
// Выводит имена участков сетки и число помеченных граней каждого участка.
void show_boundary_labels(const Mesh&);
// При первом запуске создаёт заготовку секций по меткам сетки. Возвращает false, если её нужно заполнить.
bool prepare_boundary_file(const RunSettings&, const std::vector<std::string>& names);
// Готовит каталог расчёта и подкаталоги запрошенных зон вывода.
void prepare_output_directories(const RunSettings&);
// Готовит каталоги только для зон заданного размещения: общих или локальных.
void prepare_zone_directories(const std::string& directory, const std::vector<OutputZone>& zones,
                              bool global);
// Выделяет новый пронумерованный каталог продолжения, чтобы отличать результаты разных перезапусков.
unsigned create_resume_directory(const std::string& prefix);
// Возвращает непустые строки настроек для вывода постановки в журнал.
std::string settings_text(const std::string& path);
// Печатает начало этапа подготовки с немедленным обновлением консоли.
void stage(const char* name);
// Отмечает завершение этапа подготовки в консоли.
void done();
}
#endif
