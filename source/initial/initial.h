#ifndef AERO_INITIAL_H
#define AERO_INITIAL_H
#include "../parallel/row_table.h"
#include "../mesh/mesh_index.h"
#include "../riemannsolver/linear_euler.h"
#include <array>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

namespace aero {
class Mesh;
struct Coordinate;
// Вычисляет начальные состояния Эйлера в физических точках points по формулам
// из path. Для uniform читает только числа. Возвращает d+2 компонент на точку.
std::vector<double> initial_points(const std::string& path,unsigned d,double gamma,
                                   const std::vector<Coordinate>& points,bool uniform);
struct PeriodicView;
struct FieldNodeSelection;

// Один раз разбирает init.txt для всех сеток процесса. В памяти находится
// только текущая выборка .fields, координаты для формул передаёт вызывающий код.
class InitialInput {
    struct Data; // Формулы, привязки полей и параметры уравнений.
    std::unique_ptr<Data> data_; // Владелец выражений и столбцов текущего блока.
public:
    // Читает input для размерности dim и газа gamma, background, mach.
    // directory задаёт начало относительных путей, warnings принимает лишние ключи.
    // Для внешнего состояния constants допускает только числовые формулы.
    InitialInput(std::istream& input,unsigned dim,double gamma,const std::string& directory,
                 const LinearBackground& background,double mach,std::vector<std::string>* warnings,
                 bool constants=false);
    // Освобождает разобранные настройки и последний снимок.
    ~InitialInput();
    // Возвращает путь к общей контрольной точке или пустую строку для остальных режимов.
    const std::string& checkpoint() const;
    // Возвращает true, если перед вычислением узлов нужно привязать снимок.
    bool from_file() const;
    // Загружает узлы selection либо всю mesh с проверкой сетки. Имя block
    // подставляется в путь к файлу. Предыдущая выборка при этом освобождается.
    void bind(const Mesh* mesh,const FieldNodeSelection* selection,const std::string& block={});
    // Записывает dim+2 компонент узла n в q. Координата x нужна только для формул.
    void evaluate(MeshIndex n,const Coordinate& x,double* q) const;
};
// Сравнивает консервативные компоненты копии с представителем шва в пределах абсолютного и относительного допусков.
void check_periodic_initial(const double* reference, const double* copy, unsigned width, MeshIndex owner,
                            MeshIndex node);

// Возвращает состояние каждого узла. Для Euler это плотность, импульс и энергия,
// для Linear — пульсации плотности, скорости и давления.
// Относительные пути из настроек отсчитываются от directory. Периодическое отображение
// позволяет склеить копии узлов и проверить согласованность их начальных состояний.
// Для режима recovery возвращает пустой вектор и передаёт путь солверу через recovery_path.
std::vector<double> read_initial(const Mesh& mesh, double gamma, std::istream& settings,
                                 const std::string& directory = ".", const PeriodicView* periodic = nullptr,
                                 const FieldNodeSelection* selection = nullptr,
                                 const LinearBackground& background = {}, std::vector<std::string>* warnings = nullptr,
                                 double mach = 0., std::string* recovery_path = nullptr,
                                 const std::string& block = {});

// Возвращает эталонные rho, ux, uy, uz, p, E в порядке переданных локальных номеров узлов.
RowTable<double,6> read_exact_fields(const Mesh&, double gamma, std::istream&,
        const std::string& directory, const FieldNodeSelection*, const LinearBackground&,
        const std::vector<MeshIndex>& nodes, std::vector<std::string>* warnings = nullptr);

// Читает рабочие переменные газа только для запрошенных глобальных узлов снимка.
// Без имени составного поля ожидает скалярные rho, компоненты скорости и p.
std::vector<double> read_selected_state(const FieldNodeSelection& selection, const std::string& path,
        const std::string& field, double gamma, const LinearBackground& background);

// Разрешает пути к полям относительно каталога файла начальных условий.
std::vector<double> read_initial_file(const Mesh& mesh, double gamma, const std::string& settings_path,
                                      const PeriodicView* periodic = nullptr, const LinearBackground& background = {}, double mach = 0.);
}
#endif
