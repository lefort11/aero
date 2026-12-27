#include "output_settings.h"
#include "history/settings.h"
#ifdef AERO_HAS_ROTATION
#include "../rotation/revolutions.h"
#endif
#include "settings_text.h"
#include "diagnostic_fields.h"
#include "number_codec.h"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <iomanip>
#include <locale>
#include <set>
#include <sstream>

namespace aero {
namespace {
using namespace settings_detail;
// Читает список форматов одной зоны и сообщает о пропущенном или повторном значении.
void read_visualization(OutputZone& zone, const std::string& value, const std::string& where) {
    visit_comma_list(value,[&](const std::string& token) {
        if (token == "tecplot" && !zone.tecplot) zone.tecplot = true;
        else if (token == "vtk" && !zone.vtk) zone.vtk = true;
        else throw std::invalid_argument(where + ": unknown or duplicate visualization format: " + token);
    });
}
// Заполняет один параметр текущей зоны. Совместимость всех параметров проверяется после чтения.
void entry(OutputZone& z, const std::string& key, std::string value, const std::string& where,
           std::string& zip_codec, std::vector<std::string>* warnings) {
    if (key == "zip" || key == "format") value = lower_value(std::move(value));
    if (z.monitor) {
        if (history::entry(*z.monitor,key,value,where)) return;
        if (key!="block" && key!="file" && key!="variables" && key!="every_steps" && key!="every_time" && key!="tmin" && key!="tmax")
            throw std::invalid_argument(where+": unknown history setting: "+key);
    }
    if (key == "block") z.block=label(value,where);
    else if (key == "file")
        z.file = label(value, where);
    else if (key == "zone") {
        if (value != "inst" && value != "avg") throw std::invalid_argument(where + ": expected inst or avg");
        z.average = value == "avg";
    } else if (key == "int") {
        z.interval = finite_real(value, where);
        if (!(z.interval > 0.)) throw std::invalid_argument(where + ": expected int > 0");
    }
    else if (key == "wall_label") z.wall_label=label(value,where);
    else if (key == "submesh" || key == "surface") {
        if (!z.submesh.empty()) throw std::invalid_argument(where + ": specify one surface path");
        z.submesh=label(value,where);
    } else if (key == "location") {
        if (value == "node") z.location = FieldLocation::Node;
        else if (value == "cell") z.location = FieldLocation::Cell;
        else throw std::invalid_argument(where + ": location must be node or cell");
    } else if (key == "tmin") z.tmin = finite_real(value, where);
    else if (key == "tmax") z.tmax = finite_real(value, where);
    else if (key == "every_steps") {
        z.every_steps = number_codec::parse_decimal(value, [&](const char* reason) {
            throw std::invalid_argument(where + ": " + reason);
        });
        if (!z.every_steps) throw std::invalid_argument(where + ": expected a positive step count");
    } else if (key == "every_time") {
        z.every_time = finite_real(value, where);
        if (z.every_time <= 0.) throw std::invalid_argument(where + ": expected a positive time interval");
    } else if (key == "precision") {
        if (value == "float32") z.precision = FieldPrecision::Float32;
        else if (value == "float64") z.precision = FieldPrecision::Float64;
        else throw std::invalid_argument(where + ": precision must be float32 or float64");
    } else if (key == "zip") {
        if (value != "0" && value != "1" && value != "lzma" && value != "zstd")
            throw std::invalid_argument(where + ": zip must be 0, 1, lzma or zstd");
        z.zip = value != "0";
        if (value == "lzma" || value == "zstd") zip_codec = value;
    } else if (key == "append") {
        throw std::invalid_argument(where + ": remove append; use multi = 2 for a surface history");
    } else if (key == "multi") {
        if (value == "0") z.multi = OutputFileMode::Replace;
        else if (value == "1") z.multi = OutputFileMode::Numbered;
        else if (value == "2") z.multi = OutputFileMode::Append;
        else throw std::invalid_argument(where + ": multi must be 0, 1 or 2");
    } else if (key == "layout" && (value == "local" || value == "global"))
        z.global = value == "global";
    else if (key == "format" && value == "text")
        z.format = FieldFormat::Text;
    else if (key == "format" && value == "binary")
        z.format = FieldFormat::Binary;
    else if (key == "format" && value == "lzma")
        z.format = FieldFormat::Lzma;
    else if (key == "format" && value == "zstd")
        z.format = FieldFormat::Zstd;
    else if (key == "visualization")
        read_visualization(z, value, where);
    else if (key == "variables") {
        z.variables=comma_list(value);
    } else if (warnings && !key.empty() && key != "format" && key != "layout") {
        warnings->push_back(where + ": unknown parameter " + key);
    } else
        throw std::invalid_argument(where + ": unknown setting or invalid value: " + key + " = " + value);
}
// Определяет расширение выходного имени для выбора формата.
std::size_t extension(const std::string& name) {
    const auto dot = name.rfind('.');
    // Точку ищем только в имени файла. Точка внутри имени каталога не относится к расширению.
    const auto leaf = name.find_last_of("/\\") + 1;
    return dot != std::string::npos && dot > leaf ? dot : name.size();
}
// Проверяет, может ли серия нумерованных файлов создать файл с указанным именем.
bool in_series(const std::string& file, const std::string& series, std::size_t ext) {
    const auto prefix = series.substr(0, ext) + "_", suffix = series.substr(ext);
    if (file.size() < prefix.size() + 6 + suffix.size() || file.compare(0, prefix.size(), prefix) != 0 ||
        file.compare(file.size() - suffix.size(), suffix.size(), suffix) != 0)
        return false;
    const auto digits = file.substr(prefix.size(), file.size() - prefix.size() - suffix.size());
    return digits.find_first_not_of("0123456789") == std::string::npos &&
           (digits.size() == 6 || digits.front() != '0');
}
}
// Строит ключ сравнения путей, общий для проверки конфликтов между зонами и контрольными точками.
std::string output_path_key(std::string file) {
    std::replace(file.begin(), file.end(), '\\', '/');
    if (file.empty() || file.find_first_of(":*?\"<>|") != std::string::npos)
        throw std::invalid_argument("invalid relative file name: " + file);
    for (unsigned char c : file)
        if (c < 32)
            throw std::invalid_argument("control character in file name");
    std::string normalized;
    std::size_t start = 0;
    for (;;) {
        const auto slash = file.find('/', start);
        const auto part = file.substr(start, slash - start);
        if (part.empty() || (part == "." && slash == std::string::npos) ||
            (part != "." && (part.back() == '.' || part.back() == ' ')))
            throw std::invalid_argument("expected a relative file name under --output: " + file);
        if (part != ".") {
            if (!normalized.empty())
                normalized += '/';
            normalized += part;
        }
        if (slash == std::string::npos)
            break;
        start = slash + 1;
    }
#ifdef _WIN32
    for (char& c : normalized)
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
#endif
    return normalized;
}
// Меняет расширение только у последнего компонента пути.
std::string visualization_filename(const std::string& name, const char* suffix) {
    return name.substr(0, extension(name)) + suffix;
}
// При раздельном выводе вставляет номер шага перед расширением файла.
std::string output_filename(const OutputZone& zone, std::uint64_t step) {
    if (!zone.numbered())
        return zone.file;
    std::ostringstream suffix;
    suffix.imbue(std::locale::classic());
    suffix << '_' << std::setfill('0') << std::setw(6) << step;
    auto name = zone.file;
    return name.insert(extension(name), suffix.str());
}
// Проверяет имена, поля и расписания зон вывода.
void validate_output_zones(const std::vector<OutputZone>& zones) {
    std::set<std::string> names;
    // У описания движения номер вставляется перед расширением снимка,
    // например flow_000001.fields.rotation. Позиция та же, что у самого снимка.
    struct OutputPath {
        std::string key; // Нормализованный относительный путь для сравнения.
        std::size_t position; // Позиция номера шага в серии.
        const OutputZone* zone; // Секция, зарезервировавшая путь.
    };
    std::vector<OutputPath> paths;
    std::set<std::string> supported={"primary","fluctuations","dp/dt","fwh_1r","fwh_1r2","fwh_wall"};
    for(unsigned c=0;c<diagnostic::ColumnCount;++c) supported.insert(diagnostic::name(c));
    supported.insert("turbulence");
    for (const auto& z : zones) {
        const std::string prefix = "[" + z.name + "] ";
        if (z.name.empty() || !names.insert((z.monitor ? "history/" : "output/")+z.name).second)
            throw std::invalid_argument(prefix + "invalid or duplicate zone");
        if (!std::isfinite(z.every_time) || z.every_time < 0 || (!z.every_steps && !z.every_time))
            throw std::invalid_argument(prefix + "expected every_steps or every_time");
        if (z.average != (z.interval > 0.) || !std::isfinite(z.interval) ||
            (z.average && (!(z.tmin + z.interval > z.tmin) || !std::isfinite(z.tmin + z.interval))))
            throw std::invalid_argument(prefix + "avg requires a positive, representable int");
        if (z.variables.empty())
            throw std::invalid_argument(prefix + "missing variables");
        if (!(z.tmin >= 0. && std::isfinite(z.tmin) && z.tmax >= z.tmin))
            throw std::invalid_argument(prefix + "expected 0 <= tmin <= tmax");
        if (z.location == FieldLocation::Cell && z.submesh.empty())
            throw std::invalid_argument(prefix + "location = cell needs a surface");
        if (z.format == FieldFormat::Zstd && !z.appends_history())
            throw std::invalid_argument(prefix + "zstd requires a surface history with multi = 2");
        if (z.appends_history() && ((z.submesh.empty() && !z.fwh_wall()) || z.format == FieldFormat::Text || z.visualize()))
            throw std::invalid_argument(prefix + "multi = 2 requires a surface, format=binary, lzma or zstd, and no visualization");
#ifdef AERO_HAS_ROTATION
        if (z.monitor && z.monitor->turns) z.monitor->turns->validate(z);
#endif
        if (z.monitor) history::validate(*z.monitor,z.variables,prefix);
        std::set<std::string> used;
        for (const auto& var : z.variables)
            if (!(z.monitor ? history::supports(*z.monitor,var,supported.count(var)!=0) : supported.count(var)!=0) || !used.insert(var).second)
                throw std::invalid_argument(prefix + "unknown or duplicate variable: " + var);
        if(!z.monitor && used.count("Cp") && (used.size()!=1 || z.wall_label.empty()))
            throw std::invalid_argument(prefix+"Cp needs a separate zone with wall_label");
        const auto groups=used.count("fwh_1r")+used.count("fwh_1r2");
        if (groups && (groups!=used.size() || !z.appends_history() || z.average))
            throw std::invalid_argument(prefix+"FW-H groups require a dedicated instantaneous surface history with multi=2");
        if (used.count("fwh_wall") && (z.monitor || z.wall_label.empty() || used.size()!=1 ||
            !z.appends_history() || z.average || z.location!=FieldLocation::Node))
            throw std::invalid_argument(prefix+"fwh_wall requires a dedicated instantaneous wall_label history with multi=2");
        if(!used.count("Cp") && !z.wall_label.empty() && !z.fwh_wall())
            throw std::invalid_argument(prefix+"wall_label requires variables = Cp or fwh_wall");
        if (!z.submesh.empty() && !z.wall_label.empty())
            throw std::invalid_argument(prefix+"choose wall_label or submesh");
        // Проверяем, могут ли две зоны при каком-либо шаге записать в один и тот же файл.
        const auto snapshot = output_path_key(output_filename(z, 1));
        const auto first = snapshot.substr(0, snapshot.find('/'));
        if (first == "aero.log" || first == "control.txt" || (z.monitor && first=="sol_error.txt"))
            throw std::invalid_argument(prefix + "field output overlaps a solver file: " + z.file);
        if (z.global) {
            if (z.submesh.empty() && !z.fwh_wall() && z.format != FieldFormat::Binary)
                throw std::invalid_argument(prefix + "layout = global requires format = binary");
            if (first == "recovery-0.bin" || first == "recovery-1.bin" || first == "recovery.lock")
                throw std::invalid_argument(prefix + "field output overlaps recovery data: " + z.file);
        }
        // Проверяем также пересечения .fields с визуализацией этой и соседних зон.
        const auto check_path = [&](const std::string& name,bool motion) {
            auto key = output_path_key(name);
            const auto position=extension(key);
            if (motion) key+=".rotation";
            for (const auto& previous : paths) {
                const auto& other = *previous.zone;
                if (!z.monitor && !other.monitor && !z.block.empty() && !other.block.empty() && z.block!=other.block)
                    continue;
                const bool overlap = z.numbered() == other.numbered() ? key == previous.key :
                    (z.numbered() ? in_series(previous.key,key,position) : in_series(key,previous.key,previous.position));
                if (overlap)
                    throw std::invalid_argument(prefix + "file names overlap with zone " + other.name);
            }
            paths.push_back({std::move(key),position,&z});
        };
        check_path(z.file,false);
        if (z.motion && !z.appends_history()) check_path(z.file,true);
        if (z.fwh_wall()) check_path(visualization_filename(z.file,".mesh"),false);
        if (z.tecplot) check_path(visualization_filename(z.file, ".plt"),false);
        if (z.vtk) check_path(visualization_filename(z.file, ".vtk"),false);
    }
}
// Разбирает секции зон вывода и проверяет их параметры.
std::vector<OutputZone> read_output_zones(const std::string& path, std::vector<std::string>* warnings, bool tables) {
    errno = 0;
    std::ifstream input(path.c_str());
    if (!input) {
        if (errno == ENOENT)
            return {};
        throw std::runtime_error("cannot open output settings: " + path);
    }
    std::vector<OutputZone> zones;
    std::set<std::string> keys;
    std::string line, where, zip_codec;
    std::size_t row = 0;
    const auto finish_zone = [&] {
        if (zones.empty()) return;
        auto& zone=zones.back();
        if ((zip_codec == "zstd" && zone.format != FieldFormat::Binary && zone.format != FieldFormat::Zstd) ||
            (zip_codec == "lzma" && zone.format == FieldFormat::Zstd))
            throw std::invalid_argument(path + ": [" + zone.name + "] incompatible format and zip = " + zip_codec);
        if (zip_codec == "zstd") zone.format = FieldFormat::Zstd;
        if (zone.monitor && zone.monitor->per_revolution() && !zone.every_steps && !zone.every_time)
            zone.every_steps=1;
        if (zone.every_time) zone.every_steps = 0;
        if (keys.count("location") && zone.submesh.empty() && !zone.fwh_wall())
            throw std::invalid_argument(path+": ["+zone.name+"] location needs a surface");
        if (!zone.submesh.empty() || zone.fwh_wall()) zone.global=true;
    };
    while (settings_detail::next_line(input, path, row, line, where)) {
        if (line.front() == '[' && line.back() == ']') {
            finish_zone();
            zones.emplace_back();
            if (tables) {
                zones.back().monitor=std::make_shared<history::Settings>();
                zones.back().global=true;
            }
            zones.back().name =
                settings_detail::label(settings_detail::trim(line.substr(1, line.size() - 2)), where);
            // Имена параметров должны быть уникальны внутри каждой отдельной секции.
            keys.clear();
            zip_codec.clear();
            continue;
        }
        const auto eq = line.find('=');
        if (zones.empty() || eq == std::string::npos)
            throw std::invalid_argument(where + ": expected [zone] then key = value");
        const auto key = settings_detail::trim(line.substr(0, eq));
        if (!keys.insert(key).second)
            throw std::invalid_argument(where + ": duplicate " + key);
        entry(zones.back(), key, settings_detail::trim(line.substr(eq + 1)), where, zip_codec, warnings);
        // Нумерация .submesh общая для всех процессов, включая точки на стыке разделов.
        if (!zones.back().submesh.empty() && keys.count("layout") && !zones.back().global)
            throw std::invalid_argument(where + ": submesh requires layout = global (or omit layout)");
    }
    if (input.bad() || !input.eof())
        throw std::runtime_error("error reading output settings: " + path);
    finish_zone();
    try {
        validate_output_zones(zones);
    } catch (const std::invalid_argument& e) {
        throw std::invalid_argument(path + ": " + e.what());
    }
    return zones;
}
}
