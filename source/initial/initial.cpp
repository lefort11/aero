#include "initial.h"
#include "../io/freestream.h"
#include "../io/block_path.h"
#include "../parallel/parallel_for.h"
#include "../bc/periodic.h"
#include "../io/expression.h"
#include "../io/flow_values.h"
#include "../io/settings_text.h"
#include "../io/fields.h"
#include "../riemannsolver/euler.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>

namespace aero {
namespace {
using settings_detail::trim;
// Текст настройки и место её определения для диагностики ошибок.
struct Setting {
    // Текст значения до преобразования в требуемый тип.
    std::string value;
    std::string where; // Имя файла и номер строки для диагностики привязки полей.
};
// Непрочитанные настройки начального поля и имя исходного файла.
struct Settings {
    // Имя входного файла для диагностики.
    const char* filename;
    // Именованные записи разобранных настроек.
    std::map<std::string, Setting> entries;
};
// Добавляет имя источника и строку к ошибке задания начального поля.
std::invalid_argument error(const std::string& where, const std::string& msg) {
    return std::invalid_argument(where + ": " + msg);
}
// Читает настройки начального поля в таблицу ещё не использованных ключей.
Settings read_settings(std::istream& input, const char* filename) {
    Settings out{filename, {}};
    std::string line;
    std::size_t row = 0;
    while (std::getline(input, line)) {
        ++row;
        const auto where = std::string(filename) + ":" + std::to_string(row);
        line = settings_detail::clean(line, where, row);
        if (line.empty())
            continue;
        const auto cut = line.find_first_of(" \t=");
        if (cut == std::string::npos)
            throw error(where, "missing value");
        std::string key = line.substr(0, cut), value = trim(line.substr(cut));
        if (!value.empty() && value[0] == '=')
            value = trim(value.substr(1));
        if (key.empty() || value.empty())
            throw error(where, "missing key or value");
        if (!out.entries.emplace(key, Setting{value, where}).second)
            throw error(where, "duplicate " + key);
    }
    if (input.bad() || !input.eof())
        throw std::runtime_error(std::string(filename) + ": read failed");
    return out;
}
// Извлекает и помечает использованной настройку начального поля.
Setting take(Settings& settings, const std::string& key) {
    const auto it = settings.entries.find(key);
    if (it == settings.entries.end())
        throw std::invalid_argument(std::string(settings.filename) + ": missing " + key);
    const Setting s = it->second;
    settings.entries.erase(it);
    return s;
}
// Разбирает имена полей и путей, сохраняя пробелы внутри кавычек и номер исходной строки при ошибке.
std::vector<std::string> words(const Setting& s) {
    std::vector<std::string> result;
    std::size_t pos = 0;
    while ((pos = s.value.find_first_not_of(" \t", pos)) != std::string::npos) {
        const bool quote = s.value[pos] == '"';
        if (quote)
            ++pos;
        const auto end = quote ? s.value.find('"', pos) : s.value.find_first_of(" \t", pos);
        if (quote && end == std::string::npos)
            throw error(s.where, "unclosed quote");
        const std::string word = s.value.substr(pos, end - pos);
        if (word.empty() || word.find('"') != std::string::npos)
            throw error(s.where, "invalid name");
        result.push_back(word);
        if (end == std::string::npos)
            break;
        pos = end + (quote ? 1 : 0);
        if (quote && pos < s.value.size() && s.value[pos] != ' ' && s.value[pos] != '\t')
            throw error(s.where, "missing separator after quoted name");
    }
    return result;
}
// Проверяет единственность требуемого значения или привязки.
std::string single(const Setting& s) {
    const auto tokens = words(s);
    if (tokens.size() != 1)
        throw error(s.where, "expected one name or path");
    return tokens[0];
}
// Разрешает путь поля относительно каталога начальной постановки.
std::string resolve(const std::string& dir, const std::string& path) {
    return settings_detail::resolve(dir,path,settings_detail::Separator::Append);
}
// Проверяет отсутствие неизвестных и лишних параметров начального поля.
void finish_settings(const Settings& settings, std::vector<std::string>* warnings) {
    for (const auto& item : settings.entries) {
        if (!warnings) throw error(item.second.where, "unexpected key " + item.first);
        warnings->push_back(item.second.where + ": unknown parameter " + item.first);
    }
}
// Собирает примитивные газовые величины для получения консервативного состояния.
std::vector<std::string> primitives(unsigned d) {
    std::vector<std::string> names = {"rho", "ux"};
    if (d >= 2)
        names.push_back("uy");
    if (d == 3)
        names.push_back("uz");
    names.push_back("p");
    return names;
}
// Однородный поток задаём в осях компонент импульса. Азимут отсчитывается от x к y,
// угол возвышения — от плоскости xy к z. Оба входных угла заданы в градусах.
std::vector<double> freestream(Settings& settings, unsigned d, double gamma, double mach) {
    // Переводит заданный угол начального состояния в используемые единицы.
    const auto angle = [&](const char* name) {
        if (!settings.entries.count(name)) return 0.;
        const auto s = take(settings, name);
        return settings_detail::finite_real(s.value, s.where + ": " + name);
    };
    return FreestreamGas{gamma, mach, angle("phi"), angle("theta")}.primitive(d);
}

// Преобразует примитивные переменные одного узла в консервативные прямо на месте.
void primitive_to_conservative(double* q, unsigned d, double gamma) {
    const double rho = q[0], p = q[d + 1];
    if (!(rho > 0 && p > 0))
        throw std::domain_error("expected positive rho and p");
    // Начинаем с внутренней энергии. При замене каждой скорости импульсом добавляем её кинетический вклад.
    double energy = p / (gamma - 1);
    for (unsigned k = 1; k <= d; ++k) {
        const double u = q[k];
        q[k] = rho * u;
        energy += .5 * q[k] * u;
    }
    q[d + 1] = energy;
}
// Приводит строку начального или опорного поля к переменным решателя и проверяет её.
void prepare_state_row(double* q, unsigned d, double gamma, const LinearBackground& background,
                       bool conservative) {
    if (background.active()) {
        // Составное поле пульсаций содержит импульс и энергию, а Linear хранит скорости и давление.
        if (conservative) background.to_primitive(d,q,gamma);
        for (unsigned k = 0; k < d + 2; ++k)
            if (!std::isfinite(q[k])) throw std::domain_error("nonfinite perturbation");
        return;
    }
    if (!conservative) primitive_to_conservative(q, d, gamma);
    EulerState physical;
    if (euler_state(d, q, gamma, &physical) != EulerStatus::Success)
        throw std::domain_error("invalid conservative state");
}

// Компоненты в снимке хранятся целыми столбцами: сначала все узлы первой компоненты, затем второй.
struct Column {
    // Поле снимка, содержащее столбец.
    const Field* field;
    // Индекс компоненты в поле.
    std::size_t column;
};
// Находит именованное узловое поле в сохранённом снимке.
const Field* find_node_field(const FieldSnapshot& snapshot, const std::string& name) {
    for (const Field& field : snapshot.fields)
        if (field.location == FieldLocation::Node && field.name == name) return &field;
    return nullptr;
}
// Получает узловое поле и проверяет требуемое размещение и размер.
const Field& node_field(const FieldSnapshot& snapshot, const std::string& name, const std::string& where) {
    const Field* field = find_node_field(snapshot, name);
    if (!field) throw error(where, "missing NODE field '" + name + "'");
    return *field;
}
// Определяет компоненту исходного поля для заданной привязки.
Column component(const Field& f, const std::string& name, const std::string& where) {
    const auto it = std::find(f.components.begin(), f.components.end(), name);
    if (it == f.components.end())
        throw error(where, "missing component '" + name + "' of '" + f.name + "'");
    return {&f, static_cast<std::size_t>(it - f.components.begin())};
}
// В привязке «имя поля [компонента]» второй аргумент обязателен только для составных полей.
Column mapped_column(const FieldSnapshot& snapshot, const Setting& setting) {
    const auto names = words(setting);
    if (names.empty() || names.size() > 2) throw error(setting.where, "expected field name and optional component");
    const Field& f = node_field(snapshot, names.front(), setting.where);
    if (names.size() == 1 && f.components.size() != 1) throw error(setting.where, "choose a component of " + f.name);
    return component(f, names.size() == 2 ? names.back() : f.components.front(), setting.where);
}
// Читает только нужные узлы архива в MPI или сверяет всю сетку при обычном запуске.
FieldSnapshot read_snapshot(const Mesh* mesh, const std::string& path, const FieldNodeSelection* selection) {
    FieldSnapshot snapshot;
    if (selection) {
        if (mesh && selection->nodes.size() != mesh->view().node_count)
            throw std::invalid_argument("invalid local node count for field snapshot");
        snapshot.fields = FieldSnapshot::read_nodes(path, *selection);
    } else {
        snapshot = FieldSnapshot::read(path);
        snapshot.check_mesh(*mesh);
    }

    return snapshot;
}

// Описание столбцов независимо от конкретной сетки. Пустой список
// скалярных колонок означает одно составное консервативное поле.
struct FieldBindings {
    Setting combined;                // Имя составного поля и место его задания.
    std::vector<Setting> primitive;    // Источники плотности, скоростей и давления.

    // Извлекает привязки из settings в порядке names. Только для exact.txt
    // допускаем имена по умолчанию, используя путь fallback для диагностики.
    void read(Settings& settings,const std::vector<std::string>& names,const Setting* fallback=nullptr) {
        if (settings.entries.count("field")) combined=take(settings,"field");
        else for (const auto& name:names)
            primitive.push_back(fallback && !settings.entries.count(name)
                ? Setting{name,fallback->where} : take(settings,name));
    }
};

// Общий для init.txt и exact.txt читатель. Снимок владеет памятью столбцов до конца чтения.
struct NodalSnapshot {
    FieldSnapshot snapshot;      // Таблицы файла в нумерации локальной сетки.
    std::vector<Column> columns; // Плотность, скорости и давление либо консервативные компоненты.
    Column energy{nullptr, 0};   // Необязательная отдельная колонка E для сравнения с эталоном.
    bool conservative = false;  // Составное поле содержит импульсы и полную энергию.
    MeshIndex node_count = 0;    // Расстояние между компонентами одного поля в памяти.

    // Находит консервативные компоненты по именам независимо от порядка столбцов в файле.
    void bind_conservative(const std::string& name, const std::string& where,
                           const std::vector<std::string>& names) {
        const Field& f = node_field(snapshot, name, where);
        if (f.components.size() != names.size()) throw error(where, "incorrect conservative component count");
        columns.push_back(component(f, "rho", where));
        for (std::size_t j = 1; j + 1 < names.size(); ++j)
            columns.push_back(component(f, "rho_" + names[j], where));
        columns.push_back(component(f, "E", where));
        conservative = true;
    }

    // Связывает привязки bindings с колонками загруженного снимка в порядке names.
    void bind(const FieldBindings& bindings,const std::vector<std::string>& names) {
        if (bindings.primitive.empty()) {
            const auto& spec=bindings.combined;
            bind_conservative(single(spec),spec.where,names);
        } else for (const auto& spec:bindings.primitive)
            columns.push_back(mapped_column(snapshot,spec));
    }

    // Вычисляет или извлекает значение одной начальной физической величины.
    double value(const Column& c, MeshIndex node) const {
        return c.field->values[c.column * node_count + node];
    }
    // Собирает полное начальное состояние одного узла.
    void read_node(MeshIndex node, double* q) const {
        for (std::size_t k = 0; k < columns.size(); ++k) q[k] = value(columns[k], node);
    }
};
}

// Описание исходных данных общее для обычной сетки, ALE и всех шайб.
// Привязки храним отдельно от значений, чтобы повторять их для каждого блока.
struct InitialInput::Data {
    unsigned dim;                       // Размерность расчёта от 1 до 3.
    double gamma;                       // Показатель адиабаты.
    LinearBackground background;        // Фон Linear или пустое значение для Euler.
    std::vector<std::string> names;      // Имена примитивных компонент этой размерности.
    std::vector<Expression> expressions; // По одной формуле на компоненту.
    std::vector<double> uniform;         // Постоянные примитивные значения freestream.
    std::string recovery;               // Единый файл нового старта для всех блоков.
    std::string path;                   // Путь к снимку, возможно с маркером блока.
    FieldBindings bindings;             // Привязки из init.txt для всех снимков.
    NodalSnapshot file;                 // Узловые столбцы только одной локальной выборки.
};

// В режиме recovery загрузку берёт на себя штатный читатель контрольных точек.
// Для file откладываем чтение до появления нумерации узлов конкретного блока.
InitialInput::InitialInput(std::istream& input,unsigned dim,double gamma,const std::string& directory,
        const LinearBackground& background,double mach,std::vector<std::string>* warnings,bool constants)
    :data_(new Data{}) {
    if (dim<1 || dim>3) throw std::invalid_argument("initial: invalid dimension");
    if (!(gamma>1 && std::isfinite(gamma))) throw std::invalid_argument("initial: invalid gamma");
    auto& data=*data_;
    data.dim=dim;
    data.gamma=gamma;
    data.background=background;
    data.names=primitives(dim);
    auto settings=read_settings(input,constants?"freestream.txt":"init.txt");
    const auto type=single(take(settings,"initial_type"));
    if (constants && type!="formula")
        throw std::invalid_argument("freestream.txt: expected initial_type = formula");
    if (type=="recovery") {
        data.recovery=resolve(directory,single(take(settings,"path")));
    } else if (type=="formula") {
        for (const auto& name:data.names) {
            const auto s=take(settings,name);
            if (constants) settings_detail::finite_real(s.value,s.where);
            try {
                data.expressions.emplace_back(s.value);
            } catch (const std::invalid_argument& e) {
                throw error(s.where,name+": "+e.what());
            }
        }
    } else if (type=="freestream") {
        if (background.active()) throw std::invalid_argument("initial_type freestream requires Equations = Euler");
        data.uniform=freestream(settings,dim,gamma,mach);
    } else if (type=="file") {
        data.path=resolve(directory,single(take(settings,"path")));
        data.bindings.read(settings,data.names);
    } else throw std::invalid_argument("initial: unknown initial_type "+type);
    finish_settings(settings,warnings);
}

// Завершает работу с локальными столбцами и формулами.
InitialInput::~InitialInput()=default;
// Возвращает разрешённый относительно init.txt путь к общей контрольной точке.
const std::string& InitialInput::checkpoint() const {return data_->recovery;}
// Определяет, требуется ли привязка узловых данных перед чтением строк.
bool InitialInput::from_file() const {return !data_->path.empty();}

// Отпечаток и размеры проверяет один и тот же читатель .fields. При
// скольжении локальная сетка к этому моменту уже может быть освобождена.
void InitialInput::bind(const Mesh* mesh,const FieldNodeSelection* selection,const std::string& block) {
    auto& data=*data_;
    if (!from_file() || (!selection && !mesh)) throw std::invalid_argument("initial: missing field source");
    if ((selection && selection->dimension!=data.dim) || (mesh && mesh->view().dimension!=data.dim))
        throw std::invalid_argument("initial: inconsistent field dimension");
    const auto path=block_field_path(data.path,block);
    auto& file=data.file;
    file=NodalSnapshot{};
    file.snapshot=read_snapshot(mesh,path,selection);
    file.node_count=selection?selection->nodes.size():mesh->view().node_count;
    file.bind(data.bindings,data.names);
}

// Вычисляет строку без промежуточного массива координат или второго поля.
// Формулы используют физическую точку, значения снимка уже относятся к узлу n.
void InitialInput::evaluate(MeshIndex n,const Coordinate& x,double* q) const {
    const auto& data=*data_;
    try {
        if (!data.uniform.empty()) {
            std::copy(data.uniform.begin(),data.uniform.end(),q);
        } else if (from_file()) {
            if (n>=data.file.node_count) throw std::out_of_range("initial: missing snapshot node");
            data.file.read_node(n,q);
        } else {
            if (data.expressions.empty()) throw std::logic_error("initial: expected checkpoint reader");
            for (unsigned k=0;k<data.dim+2;++k) {
                try {
                    q[k]=data.expressions[k].evaluate(x[0],x[1],x[2]);
                } catch (const std::domain_error& e) {
                    throw std::domain_error(data.names[k]+": "+e.what());
                }
            }
        }
        prepare_state_row(q,data.dim,data.gamma,data.background,data.file.conservative);
    } catch (const std::domain_error& e) {
        throw std::domain_error("initial node "+std::to_string(n)+": "+e.what());
    }
}

// Координаты передаются уже с начальной фазой. За счёт этого у двух сторон
// стыка одна физическая формула даже при разных осях компонентов импульса.
std::vector<double> initial_points(const std::string& path,unsigned d,double gamma,
                                   const std::vector<Coordinate>& points,bool uniform) {
    std::ifstream input(path);
    if (!input) throw std::invalid_argument("cannot open "+path);
    InitialInput source(input,d,gamma,".",{},0.,nullptr,uniform);
    std::vector<double> values(points.size()*(d+2));
    parallel_for(points.size(),[&](size_t i) {
        source.evaluate(i,points[i],values.data()+i*(d+2));
    });
    return values;
}

// Выборка не требует промежуточного поля размером со всю сетку даже на одном процессе.
std::vector<double> read_selected_state(const FieldNodeSelection& selection, const std::string& path,
        const std::string& field, double gamma, const LinearBackground& background) {
    const unsigned d = selection.dimension, width = d + 2;
    const auto names = primitives(d);
    NodalSnapshot file;
    file.snapshot.fields = FieldSnapshot::read_nodes(path, selection);
    file.node_count = selection.nodes.size();
    if (field.empty()) {
        for (const auto& name : names) file.columns.push_back(mapped_column(file.snapshot, {name, path}));
    } else file.bind_conservative(field, path, names);
    std::vector<double> result(file.node_count * width);
    parallel_for(file.node_count, [&](MeshIndex i) {
        double* q = result.data() + i * width;
        file.read_node(i, q);
        try {
            prepare_state_row(q, d, gamma, background, file.conservative);
        } catch (const std::domain_error& e) {
            throw std::domain_error(path + ": node " + std::to_string(selection.nodes[i]) + ": " + e.what());
        }
    });
    return result;
}

// Из снимка сохраняем только представителей, которые участвуют в нормах данного процесса.
RowTable<double,6> read_exact_fields(const Mesh& mesh, double gamma, std::istream& input,
        const std::string& directory, const FieldNodeSelection* selection, const LinearBackground& background,
        const std::vector<MeshIndex>& nodes, std::vector<std::string>* warnings) {
    const unsigned d = mesh.view().dimension;
    Settings settings = read_settings(input, "exact.txt");
    NodalSnapshot file;
    const auto path=take(settings,"path");
    file.snapshot=read_snapshot(&mesh,resolve(directory,single(path)),selection);
    file.node_count=mesh.view().node_count;
    const auto names=primitives(d);
    FieldBindings bindings;
    bindings.read(settings,names,&path);
    file.bind(bindings,names);
    if (!file.conservative) {
        if (settings.entries.count("E")) file.energy=mapped_column(file.snapshot,take(settings,"E"));
        else if (find_node_field(file.snapshot,"E")) file.energy=mapped_column(file.snapshot,Setting{"E",path.where});
    }
    finish_settings(settings, warnings);
    RowTable<double,6> reference(nodes.size());
    parallel_for(nodes.size(), [&](MeshIndex i) {
        const MeshIndex node = nodes[i];
        if (node >= file.node_count) throw std::out_of_range("exact.txt: invalid local node");
        double q[5];
        file.read_node(node, q);
        if (file.conservative) {
            const double energy = q[d + 1];
            if (background.active()) background.to_primitive(d, q, gamma);
            reference.set_row(i,output_values(d, q, gamma, node, background));
            reference(i,5) = energy;
        } else {
            reference.set_row(i,primitive_output_values(d, q, gamma, background));
            // Если E записана, сравниваем именно сохранённые числа, без пересчёта из давления.
            if (file.energy.field) reference(i,5) = file.value(file.energy, node);
        }
    });
    return reference;
}

// Проверяет совпадение начальных значений периодически связанных узлов.
void check_periodic_initial(const double* ref, const double* q, unsigned width, MeshIndex owner,
                            MeshIndex node) {
    for (unsigned k = 0; k < width; ++k) {
        const double scale = std::max(std::fabs(q[k]), std::fabs(ref[k]));
        if (std::fabs(q[k] - ref[k]) > 1e-13 + 1e-10 * scale)
            throw std::domain_error("initial: periodic mismatch between nodes " + std::to_string(owner) +
                                    " and " + std::to_string(node));
    }
}
// Создаёт начальное поле по формулам или привязкам к сохранённым данным.
std::vector<double> read_initial(const Mesh& mesh, double gamma, std::istream& input,
                                 const std::string& directory, const PeriodicView* seam,
                                 const FieldNodeSelection* selection, const LinearBackground& background, std::vector<std::string>* warnings,
                                 double mach, std::string* recovery_path,const std::string& block) {
    const auto m=mesh.view();
    const unsigned width=m.dimension+2;
    InitialInput source(input,m.dimension,gamma,directory,background,mach,warnings);
    if (recovery_path) *recovery_path=source.checkpoint();
    if (!source.checkpoint().empty()) {
        if (!recovery_path) throw std::invalid_argument("initial_type recovery requires the solver checkpoint reader");
        return {};
    }
    if (source.from_file()) source.bind(&mesh,selection,block);
    const MeshIndex count = seam ? seam->node_count : m.node_count;
    if (seam && (seam->original_node_count != m.node_count || !seam->node_dof || count > m.node_count))
        throw std::invalid_argument("initial: incompatible periodic view");
    std::vector<double> result;
    if (count > result.max_size() / width)
        throw std::length_error("initial state too large");
    result.resize(static_cast<std::size_t>(count) * width);
    std::vector<MeshIndex> owner(seam ? count : 0, m.node_count);
    // Для копий периодического шва и обычных узлов действуют одни и те же привязки.
    const auto evaluate=[&](MeshIndex n,double* q){source.evaluate(n,m.coordinate(n),q);};
    // На периодической границе несколько геометрических узлов делят одну степень свободы.
    // Представителем берём первый узел в порядке сетки.
    if (seam) {
        for (MeshIndex n = 0; n < m.node_count; ++n) {
            const MeshIndex id = seam->node_dof[n];
            if (id >= count)
                throw std::invalid_argument("initial: periodic node index out of range");
            if (owner[id] == m.node_count)
                owner[id] = n;
        }
        if (std::find(owner.begin(), owner.end(), m.node_count) != owner.end())
            throw std::invalid_argument("initial: incomplete periodic map");
    }
    parallel_for(count, [&](MeshIndex id) { evaluate(seam ? owner[id] : id, result.data() + width * id); });
    // Проверяем каждую копию независимо: формулы или входной файл обязаны давать согласованные значения.
    if (seam) {
        parallel_for(m.node_count, [&](MeshIndex n) {
            const MeshIndex id = seam->node_dof[n];
            if (owner[id] == n)
                return;
            double q[5] = {};
            evaluate(n, q);
            const double* dst = result.data() + width * id;
            check_periodic_initial(dst, q, width, owner[id], n);
        });
    }
    return result;
}
// Открывает источник начального поля и загружает значения для сетки.
std::vector<double> read_initial_file(const Mesh& mesh, double gamma, const std::string& path,
                                      const PeriodicView* seam, const LinearBackground& background, double mach) {
    std::ifstream in(path.c_str());
    if (!in)
        throw std::runtime_error("cannot open initial settings: " + path);
    const auto slash = path.find_last_of("/\\");
    return read_initial(mesh, gamma, in, slash == std::string::npos ? "." : path.substr(0, slash + 1), seam,
                        nullptr, background, nullptr, mach);
}
}
