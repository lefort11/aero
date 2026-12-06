#include "../../source/io/utf8_label.h"
#include "converter.h"
#include "detail.h"
#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <set>
namespace aero {
namespace converter {
namespace {
typedef std::uint64_t U64;
// Удаляет комментарии и лишние пробелы строки исходного формата.
std::string clean(std::string s) {
    if (s.compare(0, 3, "\xef\xbb\xbf") == 0)
        s.erase(0, 3);
    const std::size_t comment = s.find('#');
    if (comment != std::string::npos)
        s.erase(comment);
    return s;
}
// Разбирает числовое значение и отвергает некорректную запись.
U64 number(const std::string& s) {
    if (s.empty())
        throw MeshError("another: missing integer");
    U64 n = 0;
    for (char c : s) {
        if (c < '0' || c > '9' || n > (std::numeric_limits<U64>::max() - static_cast<unsigned>(c - '0')) / 10)
            throw MeshError("another: invalid nonnegative integer: " + s);
        n = n * 10 + static_cast<unsigned>(c - '0');
    }
    return n;
}
// Возвращает каталог входного файла для поиска связанных таблиц.
std::string directory(std::string path) {
    if (path.empty() || path.find('\0') != std::string::npos)
        throw MeshError("another: invalid input path");
    const std::size_t slash = path.find_last_of("/\\");
    if (aero::lower_keyword(path.substr(slash == std::string::npos ? 0 : slash + 1)) == "mesh.txt")
        return slash == std::string::npos ? "." : path.substr(0, slash + 1);
    return path;
}
// Соединяет каталог и относительное имя файла исходного формата.
std::string join(const std::string& dir, const char* file) {
    return dir + "/" + file;
}
// Проверяет существование указанного пути.
bool exists(const std::string& path) {
    std::ifstream in(path.c_str(), std::ios::binary);
    return static_cast<bool>(in);
}
typedef std::map<std::string, std::string> Header;
// Читает заголовок таблицы и проверяет ожидаемые размеры.
Header header(const std::string& path) {
    std::ifstream in(path.c_str());
    if (!in)
        throw MeshError("another: cannot open " + path);
    Header h;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream row(clean(line));
        std::string key, value;
        if (!(row >> key))
            continue;
        if (!(row >> value))
            throw MeshError("another: missing header value: " + key);
        if (!h.insert(std::make_pair(aero::lower_keyword(key), value)).second)
            throw MeshError("another: duplicate header key: " + key);
    }
    if (in.bad())
        throw MeshError("another: header read failed");
    return h;
}
// Читает обязательную строку или токен с диагностикой конца файла.
std::string get(const Header& h, const char* name, const char* alias = nullptr) {
    auto i = h.find(name);
    if (i == h.end() && alias)
        i = h.find(alias);
    if (i == h.end())
        throw MeshError(std::string("another: missing header key: ") + name);
    if (alias && h.count(name) && h.count(alias) && h.find(name)->second != h.find(alias)->second)
        throw MeshError("another: conflicting header aliases");
    return i->second;
}
// Проверяет попадание индекса или размера в разрешённый диапазон.
U64 bounded(U64 n) {
    if (n > 1000000000ULL)
        throw MeshError("another: array count exceeds converter limit");
    return n;
}
// Координаты и связность читаем из текстовых .msh по одному значению.
class TextArray {
public:
    // Открывает текстовую таблицу исходного формата сетки.
    explicit TextArray(const std::string& path) : in_(path.c_str()) {
        if (!in_)
            throw MeshError("another: cannot open " + path);
    }
    // Читает целое значение с учётом формата и порядка байтов.
    U64 integer() { return number(token()); }
    // Читает вещественное значение с учётом формата и порядка байтов.
    double real() {
        std::istringstream value(token());
        value.imbue(std::locale::classic());
        double d;
        if (!(value >> d) || value.peek() != std::char_traits<char>::eof())
            throw MeshError("another: invalid coordinate");
        return d;
    }
    // Проверяет, что таблица прочитана полностью и лишних записей нет.
    void finish() {
        std::string extra;
        if (next(extra))
            throw MeshError("another: trailing array data");
        if (in_.bad())
            throw MeshError("another: array read failed");
    }

private:
    // Переходит к следующей содержательной записи исходной таблицы.
    bool next(std::string& t) {
        while (!(row_ >> t)) {
            std::string line;
            if (!std::getline(in_, line))
                return false;
            if (line.size() > 1048576)
                throw MeshError("another: text line too long");
            row_.clear();
            row_.str(clean(line));
        }
        return true;
    }
    // Читает следующий токен текстовой таблицы.
    std::string token() {
        std::string t;
        if (!next(t))
            throw MeshError("another: truncated text array");
        return t;
    }
    // Входной текстовый файл массива.
    std::ifstream in_;
    // Поток разбора текущей строки.
    std::istringstream row_;
};
// Читает имена и номера граничных участков.
std::map<U64, std::string> labels(const std::string& path) {
    std::ifstream in(path.c_str());
    if (!in)
        throw MeshError("another: cannot open " + path);
    std::map<U64, std::string> result;
    std::string line;
    U64 declared = 0;
    bool have_count = false, first = true;
    while (std::getline(in, line)) {
        std::istringstream row(clean(line));
        std::string id, name;
        if (!(row >> id))
            continue;
        if (!(row >> name)) {
            if (!first)
                throw MeshError("another: boundary label has no name");
            declared = bounded(number(id));
            have_count = true;
            first = false;
            continue;
        }
        first = false;
        if (!result.insert(std::make_pair(number(id), name)).second)
            throw MeshError("another: duplicate boundary label ID");
        // Последующие слова задают псевдонимы и классификацию. Для основного имени берём первое.
    }
    if (in.bad() || (have_count && declared != result.size()))
        throw MeshError("another: incorrect label count");
    return result;
}

// Для двумерной сетки третью координату оставляем нулевой.
void read_coordinates(detail::Builder& builder, const std::string& dir, U64 dim,
                      U64 nodes_count) {
    builder.data.x.resize(static_cast<std::size_t>(nodes_count));
    builder.data.y.resize(static_cast<std::size_t>(nodes_count));
    builder.data.z.resize(static_cast<std::size_t>(nodes_count), 0);
    TextArray coordinates(join(dir, "coordinate.msh"));
    for (std::size_t i = 0; i < nodes_count; ++i) {
        builder.data.x[i] = coordinates.real();
        builder.data.y[i] = coordinates.real();
        if (dim == 3)
            builder.data.z[i] = coordinates.real();
    }
    coordinates.finish();
}

// Гибридная запись начинается числом вершин, регулярная использует фиксированную ширину.
void read_cells(detail::Builder& builder, const std::string& dir, bool hybrid, U64 dim,
                U64 nodes_count, U64 cells_count) {
    TextArray topology(join(dir, "topo.msh"));
    const U64 fixed = dim == 2 ? 4 : 8;
    for (U64 cell = 0; cell < cells_count; ++cell) {
        const U64 n = hybrid ? topology.integer() : fixed;
        if (n < 3 || n > 1000000 || n > nodes_count)
            throw MeshError("another: invalid element size");
        detail::Nodes nodes(static_cast<std::size_t>(n));
        for (MeshIndex& v : nodes) {
            v = topology.integer();
            if (v >= nodes_count)
                throw MeshError("another: cell node index out of range");
        }
        int kind = 100;
        if (dim == 3) {
            if (n == 4)
                kind = 4;
            else if (n == 5)
                kind = 7;
            else if (n == 6)
                kind = 6;
            else if (n == 8)
                kind = 5;
            else
                throw MeshError("another: unsupported 3D element arity");
        }
        // Переставляем вершины четырёхугольника из тензорного порядка another в циклический порядок Gmsh.
        if (n == 4 && dim == 2)
            std::swap(nodes[2], nodes[3]);
        if (dim == 3 && (n == 5 || n == 8))
            std::swap(nodes[2], nodes[3]);
        if (dim == 3 && n == 8)
            std::swap(nodes[6], nodes[7]);
        builder.cell(detail::cell_faces(kind, nodes));
    }
    topology.finish();
}

// В поверхностной сетке каждая запись bctopo задаёт ячейку с готовым контуром.
void read_boundary_faces(detail::Builder& builder, const std::string& dir, bool hybrid, U64 dim,
                         U64 nodes_count, U64 boundary_count, bool surface) {
    const std::map<U64, std::string> names =
        boundary_count && !surface ? labels(join(dir, "label.txt")) : std::map<U64, std::string>();
    TextArray boundary(join(dir, "bctopo.msh"));
    std::set<detail::Nodes> seen;
    for (U64 f = 0; f < boundary_count; ++f) {
        const U64 n = hybrid ? boundary.integer() : (dim == 2 ? 2 : 4);
        if ((dim == 2 && n != 2) || (dim == 3 && (n < 3 || n > 1000000)) || n > nodes_count)
            throw MeshError("another: invalid boundary face size");
        detail::Nodes nodes(static_cast<std::size_t>(n));
        for (MeshIndex& v : nodes) {
            v = boundary.integer();
            if (v >= nodes_count)
                throw MeshError("another: boundary node index out of range");
        }
        const U64 tag = boundary.integer();
        if (!seen.insert(detail::key(nodes)).second)
            throw MeshError("another: duplicate boundary face");
        if (surface) {
            builder.cell(detail::cell_faces(100, nodes));
            continue;
        }
        const auto name = names.find(tag);
        if (name == names.end())
            throw MeshError("another: missing name for boundary label " + std::to_string(tag));
        builder.mark(nodes, name->second);
    }
    boundary.finish();
}
}

// Читает многокомпонентную сетку формата NTTE.
Mesh read_another(const std::string& input, const Options& options) {
    const std::string dir = directory(input);
    const Header h = header(join(dir, "mesh.txt"));
    // Отказываем по заголовку до выделения памяти и открытия массивов сетки.
    const std::string format = aero::lower_keyword(get(h, "meshformat"));
    if (format != "text" && format != "0")
        throw MeshError("another: only text .msh input is supported (MeshFormat text or 0)");
    const U64 dim = number(get(h, "numcoords"));
    if (dim != 2 && dim != 3)
        throw MeshError("another: only 2D and 3D meshes are supported");
    const U64 nn = bounded(number(get(h, "num_node", "nn"))), ne = bounded(number(get(h, "num_elem", "nt"))),
              nb = bounded(number(get(h, "num_bndface", "nfacebc")));
    const bool surface = dim == 3 && ne == 0 && nb > 0;
    if (!nn || (!ne && !surface))
        throw MeshError("another: empty volume/area mesh");
    for (const auto& pair : {std::make_pair("num_node_base", nn), std::make_pair("nnbase", nn),
                             std::make_pair("num_elem_base", ne), std::make_pair("ntbase", ne)}) {
        const auto i = h.find(pair.first);
        if (i != h.end() && i->second != "-1" && number(i->second) != pair.second)
            throw MeshError("another: buffer/periodic meshes are not supported; use the ordinary _ntte mesh");
    }
    auto buffer = h.find("bufferzonetype");
    if ((buffer != h.end() && aero::lower_keyword(buffer->second) != "no") || exists(join(dir, "periodic03.msh")) ||
        exists(join(dir, "periodic03.msb")))
        throw MeshError("another: buffer/periodic meshes are not supported; use the ordinary _ntte mesh");
    const auto type = h.find("meshtype");
    const bool hybrid = type != h.end() && aero::lower_keyword(type->second) == "hybrid";
    if (type != h.end() && !hybrid && aero::lower_keyword(type->second) != "hex" && aero::lower_keyword(type->second) != "hexa" &&
        aero::lower_keyword(type->second) != "quad")
        throw MeshError("another: unsupported MeshType");
    detail::Builder builder(surface ? 2u : static_cast<unsigned>(dim), options);
    read_coordinates(builder, dir, dim, nn);
    if (!surface)
        read_cells(builder, dir, hybrid, dim, nn, ne);
    read_boundary_faces(builder, dir, hybrid, dim, nn, nb, surface);
    // У исходной сетки каждая внешняя грань должна иметь метку. Отсутствующую метку считаем ошибкой.
    Mesh result = builder.finish();
    if (!surface && result.view().boundary_face_count != nb)
        throw MeshError("another: incomplete boundary topology");
    return result;
}
}
}
