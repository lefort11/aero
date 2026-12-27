#include "settings.h"
#include "history/settings.h"
#ifdef AERO_HAS_ROTATION
#include "../rotation/history.h"
#include "../rotation/revolutions.h"
#endif
#include "fwh/sources.h"
#include "diagnostic_fields.h"
#include "../reconstruction/mp5.h"
#include "settings_text.h"
#include <algorithm>
#include <cmath>
#include <cerrno>
#include <cctype>
#include <initializer_list>
#include <locale>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace aero {
namespace {
using namespace settings_detail;


// Текст параметра и место его определения для сообщений об ошибках.
struct Entry {
    // Текст параметра и место определения для сообщения об ошибке.
    std::string value, where;
};

// Таблица ещё не прочитанных ключей одного файла. take удаляет ключ, а finish находит опечатки и лишние поля.
class Entries {
public:
    // Читает файл настроек и применяет переопределения командной строки.
    Entries(const RunDirectories& dirs, const std::string& file, bool optional = false) : path_(resolve(dirs.input, file + ".txt")) {
        const auto& path = path_;
        std::ifstream input(path.c_str());
        const bool absent = !input && optional && errno == ENOENT;
        if (!input && !absent)
            throw std::runtime_error("cannot open settings file: " + path);
        std::string line, where;
        std::size_t row = 0;
        while (settings_detail::next_line(input, path, row, line, where)) {
            const auto eq = line.find('=');
            if (eq == std::string::npos)
                throw std::invalid_argument(where + ": expected key = value");
            const std::string key = trim(line.substr(0, eq));
            const std::string value = trim(line.substr(eq + 1));
            if (key.empty() || value.empty())
                throw std::invalid_argument(where + ": empty key or value");
            if (!entries_.emplace(key, Entry{value, where + " (" + key + ")"}).second)
                throw std::invalid_argument(where + ": duplicate " + key);
        }
        if (!absent && (input.bad() || !input.eof()))
            throw std::runtime_error("error reading " + path);
        // Подменяем значения в памяти до общей проверки типов и допустимых диапазонов.
        const auto overrides = dirs.overrides.find(file);
        if (overrides != dirs.overrides.end())
            for (const auto& item : overrides->second)
                entries_[item.first] = {item.second, file + ":" + item.first};
    }

    // Извлекает параметр и удаляет его из таблицы непрочитанных ключей.
    Entry take(const std::string& key) {
        const auto it = entries_.find(key);
        if (it == entries_.end())
            throw std::invalid_argument(path_ + ": missing " + key);
        Entry entry = it->second;
        entries_.erase(it);
        return entry;
    }
    // Проверяет наличие ещё не использованного ключа настройки.
    bool contains(const std::string& key) const { return entries_.count(key) != 0; }
    // Читает необязательное целочисленное значение с проверкой диапазона.
    template <class T> T optional_count(const std::string& key) {
        if (!entries_.count(key))
            return 0;
        return count<T>(key);
    }
    // Разбирает неотрицательное целое значение настройки с проверкой диапазона типа.
    template <class T> T count(const std::string& key) {
        const Entry e = take(key);
        std::istringstream stream(e.value);
        stream.imbue(std::locale::classic());
        T count;
        if (e.value.find_first_not_of("0123456789") != std::string::npos || !(stream >> count) ||
            !stream.eof())
            throw std::invalid_argument(e.where + ": expected a nonnegative integer in range");
        return count;
    }

    // Читает обязательный предел числа шагов или поправок из текущего файла.
    unsigned positive_count(const std::string& key) {
        const unsigned value = count<unsigned>(key);
        if (!value) throw std::invalid_argument(path_ + ": " + key + " must be positive");
        return value;
    }

    // Для старых файлов без ключа сохраняет предел, заданный в настройках решателя.
    unsigned optional_positive_count(const std::string& key, unsigned fallback) {
        return contains(key) ? positive_count(key) : fallback;
    }

    // Сообщает о неиспользованных ключах как об ошибках или предупреждениях.
    void finish(std::vector<std::string>* warnings) const {
        for (const auto& item : entries_) {
            const auto message = item.second.where + ": unknown parameter";
            if (!warnings) throw std::invalid_argument(message);
            warnings->push_back(message);
        }
    }

private:
    // Путь к разбираемому файлу параметров.
    std::string path_;
    // Прочитанные параметры, индексированные по имени.
    std::map<std::string, Entry> entries_;
};

// Проверяет значение настройки по списку поддерживаемых вариантов.
std::string choice(const Entry& e, std::initializer_list<const char*> allowed) {
    if (std::find(allowed.begin(), allowed.end(), e.value) == allowed.end())
        throw std::invalid_argument(e.where + ": unknown value " + e.value);
    return e.value;
}

// Для сокращений BDF1, LF и BJ разрешаем также строчные буквы.
Entry lowercase(Entry e) {
    e.value = lower_value(e.value);
    return e;
}

#ifdef AERO_HAS_PETROVGALERKIN
// Извлекает из settings значение key из списка allowed. При отсутствии
// ключа возвращает off. Если разрешающий режим available не выбран,
// при включении сообщает место ошибки и нужную настройку requirement.
std::string read_pg_option(Entries& settings,const std::string& key,bool available,const char* requirement,
                           std::initializer_list<const char*> allowed={"on","off"}) {
    if (!settings.contains(key)) return "off";
    const auto entry=settings.take(key);
    const auto value=choice(lowercase(entry),allowed);
    if (value!="off" && !available)
        throw std::invalid_argument(entry.where + ": " + key + " requires " + requirement);
    return value;
}

// Читает из scheme флаг key и возвращает его значение. Включение
// разрешено только при локальном сдвиге, который обозначает local.
bool read_pg_local_switch(Entries& scheme,const std::string& key,bool local) {
    return read_pg_option(scheme,key,local,"pg_delta_mode=local")=="on";
}

// Читает в run единственный режим поправки V-цикла. Старые ключи отклоняем
// даже при значении off, чтобы переопределение не изменяло смысл старого файла.
void read_pg_cycle_correction(Entries& settings,RunSettings& run) {
    for (const char* key:{"pg_multigrid_modes","pg_multigrid_energy","pg_multigrid_split"})
        if (settings.contains(key))
            throw std::invalid_argument(settings.take(key).where+
                ": remove pg_multigrid_modes, pg_multigrid_energy and pg_multigrid_split, "
                "use pg_multigrid_correction=means|common|split with steady_multigrid=v_cycle");
    if (!settings.contains("pg_multigrid_correction")) return;
    const auto entry=settings.take("pg_multigrid_correction");
    if (!run.pg_v_cycle)
        throw std::invalid_argument(entry.where+": pg_multigrid_correction requires steady_multigrid=v_cycle");
    const auto mode=choice(lowercase(entry),{"means","common","split"});
    if (mode=="common") run.pg_multigrid_correction=PgMultigridCorrection::Common;
    if (mode=="split") run.pg_multigrid_correction=PgMultigridCorrection::Split;
}

// Находит метод Jv по записи e без учёта регистра. При ошибке сохраняет
// имя файла и ключа, в том числе для переопределений командной строки.
PgJv parse_pg_jv(const Entry& e) {
    const auto name=lower_value(e.value);
    for (auto method:{PgJv::Central,PgJv::Yildirim,PgJv::AdaptiveCentral,PgJv::AdaptiveForward})
        if (name==pg_jv_name(method)) return method;
    throw std::invalid_argument(e.where+": unknown value "+e.value);
}

// Разбирает запись e из implicit.txt и сохраняет в run вид диагонали мод и связь
// со средними. Выбор матрицы средних и её предобусловливателя остаётся независимым.
void read_pg_mode_preconditioner(const Entry& e, RunSettings& run) {
    const auto name=choice(lowercase(e),{"none","lf_diagonal","lf_lines","lf_coupled","roe_diagonal","roe_coupled"});
    run.pg_mode_lines=name=="lf_lines";
    run.pg_lf_diagonal=run.pg_mode_lines || name=="lf_diagonal" || name=="lf_coupled";
    run.pg_mode_roe=name=="roe_diagonal" || name=="roe_coupled";
    run.pg_mode_coupled=name=="lf_coupled" || name=="roe_coupled";
}

// Проверяет совместимость переноса SA с прочитанными настройками run.
// Нодальный режим сохраняет все прежние сочетания. Для модального
// нужен вязкий блок Д2, а реконструкция узлового переноса неприменима.
void validate_pg_sa(const RunSettings& run) {
    if (!run.pg_sa_modal) return;
    if (!run.steady())
        throw std::invalid_argument("scheme.txt: pg_sa=modal requires time_scheme=steady");
    if (!run.turbulence.uses_sa() || run.turbulence.ddes)
        throw std::invalid_argument("scheme.txt: pg_sa=modal requires Turbulence=On, model=RANS and rans_eq=SA");
    if (run.turbulence.high_order)
        throw std::invalid_argument("scheme.txt: pg_sa=modal requires sa_high_order=off");
    if (!run.pg_local_delta)
        throw std::invalid_argument("scheme.txt: pg_sa=modal requires pg_delta_mode=local");
    if (!run.pg_sipg_mode_block())
        throw std::invalid_argument("scheme.txt: pg_sa=modal requires pg_viscosity=sipg and pg_mode_preconditioner=lf_diagonal");
}

// Проверяет run после чтения потока и параметров движения. Связь мод,
// блок Роу, компенсация V-цикла и энергетический критерий имеют общие
// ограничения. При ошибке сообщаем имя включённого параметра до загрузки сетки.
void validate_pg_mode_settings(const RunSettings& run) {
#ifdef AERO_HAS_ROTATION
    if (run.pg_edge_time && !run.rotation_blocks.empty())
        throw std::invalid_argument("implicit.txt: pg_edge_time requires a single stationary mesh (rotation=off)");
#endif
    std::string option;
    if (run.pg_compensates_modes())
        option=std::string("implicit.txt: pg_multigrid_correction=")+run.pg_multigrid_correction_name();
    else if (run.pg_mode_coupled || run.pg_mode_roe || run.pg_mode_lines)
        option=std::string("implicit.txt: pg_mode_preconditioner=")+run.pg_mode_preconditioner_name();
    else return;
    if (!run.steady() || run.background.active())
        throw std::invalid_argument(option+" requires time_scheme=steady and Equations=Euler");
    if (!run.pg_local_delta)
        throw std::invalid_argument(option+" requires pg_delta_mode=local");
    if (!run.pg_characteristic_roe())
        throw std::invalid_argument(option+" requires reconstruction_variables=characteristic and riemann_solver=roe");
#ifdef AERO_HAS_ROTATION
    if (!run.rotation_blocks.empty())
        throw std::invalid_argument(option+" requires a stationary mesh (rotation=off)");
#endif
}
#endif

// Используем те же имена режимов, которые солвер затем выведет при запуске.
ResidualLimit read_residual_limit(const Entry& entry) {
    const auto name = lower_value(entry.value);
    for (auto mode : {ResidualLimit::Off, ResidualLimit::Node, ResidualLimit::Stencil, ResidualLimit::Work, ResidualLimit::Cfl})
        if (name == residual_limit_name(mode)) return mode;
    throw std::invalid_argument(entry.where + ": expected off, on, stencil, work or cfl");
}

// Разбирает конечное вещественное значение параметра.
double finite_number(const Entry& e) {
    return finite_real(e.value, e.where);
}

// Разбирает числовое значение настройки с диагностикой исходной строки.
double number(const Entry& e, bool zero_allowed) {
    const double value = finite_number(e);
    if (value < 0 || (!zero_allowed && value == 0))
        throw std::invalid_argument(
            e.where + (zero_allowed ? ": expected finite value >= 0" : ": expected finite value > 0"));
    return value;
}

// Точки и направления задаются тройками в исходных координатах сетки, в том числе в 2D.
Coordinate coordinate_setting(const Entry& entry) {
    return read_triple<Coordinate>(entry.value,entry.where,": extra coordinate",[&](std::istream& input) {
        double value;
        if (!(input>>value) || !std::isfinite(value))
            throw std::invalid_argument(entry.where + ": expected three finite coordinates");
        return value;
    });
}

// Префикс отделяет параметры разных слоёв. Для одиночного слоя нумерация не нужна.
sponge::Profile read_sponge_profile(Entries& file, const std::string& prefix) {
    sponge::Layer layer;
    const auto shape = choice(lowercase(file.take(prefix + "shape")), {"flat", "cylinder", "axicone"});
    if (shape == "cylinder") layer.shape = sponge::Layer::Shape::Cylinder;
    if (shape == "axicone") {
        layer.shape = sponge::Layer::Shape::Axicone;
        layer.angle_deg = finite_number(file.take(prefix + "angle_deg"));
        if (file.contains(prefix + "thickness_mode"))
            layer.radial = choice(lowercase(file.take(prefix + "thickness_mode")), {"normal", "radial"}) == "radial";
    }
    layer.axis = coordinate_setting(file.take(prefix + "axis"));
    if (file.contains(prefix + "origin")) layer.origin = coordinate_setting(file.take(prefix + "origin"));
    layer.start = finite_number(file.take(prefix + "start"));
    layer.thickness = number(file.take(prefix + "thickness"), false);
    if (file.contains(prefix + "reverse"))
        layer.reverse = choice(lowercase(file.take(prefix + "reverse")), {"off", "on"}) == "on";
    layer.sound = number(file.take(prefix + "a"), false);
    if (file.contains(prefix + "v")) layer.velocity = finite_number(file.take(prefix + "v"));
    layer.epsilon = number(file.take(prefix + "epsilon"), false);
    if (file.contains(prefix + "d")) layer.degree = number(file.take(prefix + "d"), false);
    try {
        return sponge::Profile(layer);
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument("sponge.txt: " + prefix + error.what());
    }
}

// Читаем отдельный файл только по запросу. Источник эталона одинаков для всех слоёв.
void read_sponge(RunSettings& run) {
    Entries file(run.directories, "sponge");
    auto& settings = run.sponge;
#ifdef AERO_HAS_ROTATION
    if (file.contains("block")) {
        const auto name=file.take("block");
        settings.block=label(name.value,name.where);
    }
#endif
    if (file.contains("reference") && choice(lowercase(file.take("reference")), {"initial", "fields"}) == "fields") {
        const auto path = file.take("path");
        settings.path = resolve(run.directories.input, label(path.value, path.where));
        if (file.contains("field")) {
            const auto field = file.take("field");
            settings.field = label(field.value, field.where);
        }
    }
    const unsigned layers = file.optional_positive_count("layers", 1);
    for (unsigned i = 0; i < layers; ++i)
        settings.profiles.push_back(read_sponge_profile(file, layers == 1 ? "" : std::to_string(i + 1) + "."));
    file.finish(&run.input_warnings);
}

// Проверяем все явно заданные величины. Для активного закона take также проверяет
// наличие обязательных ключей. Это позволяет менять закон, сохранив общий gas.txt.
// Читает и согласует параметры закона вязкости и теплопроводности.
void read_viscosity_parameters(Entries& gas, ViscositySettings& settings) {
    const bool active = settings.law != "off";
    // Извлекает именованный параметр с диагностикой его исходной записи.
    const auto parameter = [&](const char* key, bool required, bool allow_zero, double& value) {
        if (required || gas.contains(key)) value = number(gas.take(key), allow_zero);
    };
    parameter("reynolds", active, false, settings.reynolds);
    parameter("prandtl", active, false, settings.prandtl);
    parameter("t_amb", active, false, settings.t_amb);
    parameter("sutherland_s", settings.law == "sutherland", true, settings.sutherland_s);
}

// Разбирает список положительных чисел из настройки.
std::vector<double> positive_list(const Entry& e) {
    std::vector<double> values;
    visit_comma_list(e.value, [&](const std::string& token) {
        values.push_back(number({token, e.where}, false));
    });
    return values;
}

// Разбирает перечень номеров GPU для назначения процессам.
std::vector<int> device_list(const Entry& e) {
    return device_ids(e.value, e.where);
}

// Пустой список означает автоматический выбор. Явные веса и бюджеты обязаны быть положительными.
std::vector<double> optional_mpi_list(Entries& entries, const char* key) {
    if (!entries.contains(key))
        return {};
    const auto entry = entries.take(key);
    if (entry.value == "auto")
        return {};
    return positive_list(entry);
}

// Собирает настройки планировщика до чтения архива. Оценка памяти по умолчанию зависит от схемы.
void read_partition_settings(Entries& main, double default_memory_factor, RunSettings& run) {
    run.mpi_balance = main.contains("mpi_rank_weights") || main.contains("mpi_node_memory_mib") ||
                      main.contains("mpi_memory_factor");
    const bool weights_set=main.contains("mpi_rank_weights");
    run.mpi_rank_weights = optional_mpi_list(main, "mpi_rank_weights");
    run.mpi_cpu_calibration=weights_set && run.mpi_rank_weights.empty();
    if (main.contains("mpi_interface_balance"))
        run.mpi_interface_balance=choice(main.take("mpi_interface_balance"),{"on","off"})=="on";
    run.mpi_node_memory_mib = optional_mpi_list(main, "mpi_node_memory_mib");
    run.mpi_gpu_memory_mib = optional_mpi_list(main, "mpi_gpu_memory_mib");
    run.mpi_memory_factor = default_memory_factor;
    if (main.contains("mpi_memory_factor"))
        run.mpi_memory_factor = number(main.take("mpi_memory_factor"), false);
    if (main.contains("mpi_timing")) {
        const auto level=choice(main.take("mpi_timing"), {"0", "1", "2"});
        run.mpi_timing=level!="0";
        run.mpi_detail=level=="2";
    }
}
}

// Разбирает каталоги запуска и переопределения параметров командной строки.
RunDirectories parse_run_arguments(int argc, const char* const argv[]) {
    RunDirectories dirs;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto eq = arg.find('=');
        const std::string key = arg.substr(0, eq);
        if (key == "--recover") {
            if (dirs.recover)
                throw std::invalid_argument("duplicate --recover");
            dirs.recover = true;
            std::string slot;
            if (eq != std::string::npos)
                slot = arg.substr(eq + 1);
            else if (i + 1 < argc && std::string(argv[i + 1]).find('=') == std::string::npos && std::string(argv[i + 1]).compare(0, 2, "--") != 0)
                slot = argv[++i];
            else
                continue;
            if (slot != "0" && slot != "1")
                throw std::invalid_argument("--recover expects 0 or 1");
            dirs.recovery_slot = slot == "0" ? 0 : 1;
            continue;
        }
        if (arg == "--geometry-only") {
            if (dirs.geometry_only)
                throw std::invalid_argument("duplicate --geometry-only");
            dirs.geometry_only = true;
            continue;
        }
        if (arg == "--interactive") {
            if (dirs.interactive)
                throw std::invalid_argument("duplicate --interactive");
            dirs.interactive = true;
            continue;
        }
        const auto colon = key.find(':');
        if (colon != std::string::npos && eq != std::string::npos) {
            std::string file = key.substr(0, colon);
            if (file.size() >= 4 && file.substr(file.size() - 4) == ".txt")
                file.resize(file.size() - 4);
            if ((file != "main" && file != "gas" && file != "cuda" && file != "gpu" && file != "scheme" &&
                 file != "cfl" && file != "implicit" && file != "linear"
#ifdef AERO_HAS_ROTATION
                 && file != "rotation"
#endif
                 && file != "sponge" && file != "turbulence") || colon + 1 == key.size() || eq + 1 == arg.size())
                throw std::invalid_argument("invalid parameter override: " + arg);
            dirs.overrides[file][key.substr(colon + 1)] = arg.substr(eq + 1);
            continue;
        }
        if (key != "--input" && key != "--output")
            throw std::invalid_argument("unknown argument: " + arg);
        if (eq == std::string::npos || eq + 1 == arg.size())
            throw std::invalid_argument("expected " + key + "=<directory>");
        std::string& path = key == "--input" ? dirs.input : dirs.output;
        if (!path.empty())
            throw std::invalid_argument("duplicate " + key);
        path = arg.substr(eq + 1);
    }
    if (dirs.input.empty() && dirs.output.empty())
        dirs.input = dirs.output = ".";
    if (dirs.input.empty())
        throw std::invalid_argument("missing --input=<directory>");
    if (dirs.output.empty())
        throw std::invalid_argument("missing --output=<directory>");
    return dirs;
}

// Возвращает формулы из exact.txt в порядке запрошенных имён, дополняя список предупреждений.
std::vector<std::string> read_exact_formulas(const RunDirectories& dirs, const std::vector<std::string>& names, std::vector<std::string>* warnings) {
    Entries file(dirs, "exact");
    std::vector<std::string> result;
    for (const auto& name : names) result.push_back(file.take(name).value);
    file.finish(warnings);
    return result;
}

namespace {
// Читает сетку и параметры реконструкции. Возвращает свойства схемы для оценки памяти раздела.
ReconstructionSchemeInfo read_reconstruction(Entries& main, RunSettings& run) {
    // У нескольких блоков все пути можно указать вместе в rotation.txt.
    if (main.contains("mesh") || !main.contains("rotation")) {
        const auto mesh = main.take("mesh");
        run.mesh_path = resolve(run.directories.input, settings_detail::label(mesh.value, mesh.where));
    }
    const auto reconstruction = main.take("reconstruction");
    const auto scheme = reconstruction_scheme(reconstruction.value, reconstruction.where);
    auto& settings = run.reconstruction;
    settings.scheme = scheme.scheme;
    Entries scheme_settings(run.directories, "scheme", true);
#ifdef AERO_HAS_PETROVGALERKIN
    if (scheme_settings.contains("pg_sa")) {
        const auto entry=lowercase(scheme_settings.take("pg_sa"));
        run.pg_sa_modal=choice(entry,{"nodal","modal"})=="modal";
        if (run.pg_sa_modal && !is_sparse_pg(scheme.scheme))
            throw std::invalid_argument(entry.where+": pg_sa=modal requires ebrpg3 or ebrpg5");
    }
    if (is_sparse_pg(scheme.scheme)) {
        if (scheme_settings.contains("pg_viscosity"))
            run.pg_sipg=choice(lowercase(scheme_settings.take("pg_viscosity")),{"aes","sipg"})=="sipg";
        if (scheme_settings.contains("pg_delta_mode"))
            run.pg_local_delta=choice(lowercase(scheme_settings.take("pg_delta_mode")),{"global","local"})=="local";
        run.pg_delta_directional=read_pg_local_switch(scheme_settings,"pg_delta_directional",run.pg_local_delta);
        run.pg_separate_wall_groups=read_pg_local_switch(scheme_settings,"pg_separate_wall_groups",run.pg_local_delta);
        // Без явного сдвига PG выберет его по сетке при подготовке каждого блока.
        if (scheme_settings.contains("pg_delta"))
            run.pg_delta = number(scheme_settings.take("pg_delta"), false);
        run.pg_max_addresses = scheme_settings.optional_count<std::size_t>("pg_max_addresses");
    }
#endif
    if (scheme_settings.contains("stencil_geometry")) {
        const auto entry = lowercase(scheme_settings.take("stencil_geometry"));
        settings.geometry = stencil_geometry(entry.value, entry.where);
    }
    if (scheme_settings.contains("stencil_max_angle"))
        settings.max_turn_degrees = number(scheme_settings.take("stencil_max_angle"), false);
    if (!(settings.max_turn_degrees > 0. && settings.max_turn_degrees < 90.))
        throw std::invalid_argument("scheme.txt: stencil_max_angle must be between 0 and 90 degrees");
    if (scheme_settings.contains("mpweno_ad_corr"))
        settings.mpweno_ad_corr = choice(scheme_settings.take("mpweno_ad_corr"), {"on", "off"}) == "on";
    run.mp6_hybrid = scheme_settings.contains("mp6_hybrid") ? number(scheme_settings.take("mp6_hybrid"), true) : 0;
    if (run.mp6_hybrid > 1)
        throw std::invalid_argument("scheme.txt: mp6_hybrid must be in [0, 1]");
    scheme_settings.finish(&run.input_warnings);
    run.reconstruction_variables =
        choice(main.take("reconstruction_variables"), {"characteristic", "flux", "characteristic_flux"});
    if (run.reconstruction_variables == "characteristic_flux" && scheme.scheme != ReconstructionScheme::Ebr5 &&
        !is_sparse_pg(scheme.scheme) && !uses_slope_rows(scheme.family))
#ifdef AERO_HAS_PETROVGALERKIN
        throw std::invalid_argument("characteristic_flux requires ebr5, ebrpg3, ebrpg5, weno3, weno5, mp5 or MPWENO5");
#else
        throw std::invalid_argument("characteristic_flux requires ebr5, weno3, weno5, mp5 or MPWENO5");
#endif
    return scheme;
}

// Заполняет фоновое состояние и возвращает признак линейной задачи.
bool read_background(Entries& main, RunSettings& run) {
    const bool linear = main.contains("Equations") &&
        choice(lowercase(main.take("Equations")), {"euler","linear"}) == "linear";
    if (linear && run.reconstruction_variables == "characteristic_flux")
        throw std::invalid_argument("characteristic_flux requires Equations=Euler");
    if (linear) {
        Entries base(run.directories, "linear");
        run.background.rho = number(base.take("rho0"), false);
        run.background.p = number(base.take("p0"), false);
        for (const char* key : {"ux0","uy0","uz0"}) {
            if (!base.contains(key)) break;
            run.background.velocity[run.background_velocities++] = finite_number(base.take(key));
        }
        base.finish(&run.input_warnings);
    }
    return linear;
}

#ifdef AERO_HAS_PETROVGALERKIN
// Читает рёберную массу псевдовремени и ограничения LTS для мод PG.
// Проверяем их после чтения local_time_step. Нулевой предел и выключенное
// разделение не требуют ни локального шага, ни выделения слоёв в сетке.
void read_pg_wall_steps(Entries& settings,RunSettings& run) {
    if (settings.contains("pg_edge_time"))
        run.pg_edge_time=choice(lowercase(settings.take("pg_edge_time")),{"on","off"})=="on";
    if (run.pg_edge_time && (!is_sparse_pg(run.reconstruction.scheme) || !run.steady() || !run.pg_local_delta))
        throw std::invalid_argument("implicit.txt: pg_edge_time requires steady PG with pg_delta_mode=local");
    if (settings.contains("pg_stiff_lts_ratio")) {
        const auto entry=settings.take("pg_stiff_lts_ratio");
        const double ratio=number(entry,true);
        if (ratio!=0. && ratio<1.)
            throw std::invalid_argument(entry.where + ": expected 0 or a finite ratio >= 1");
        if (ratio>0. && (!is_sparse_pg(run.reconstruction.scheme) || !run.steady() || !run.pg_local_delta))
            throw std::invalid_argument(entry.where + ": requires steady PG with pg_delta_mode=local");
        if (ratio>0. && run.local_time_step==LocalStepMode::Off)
            throw std::invalid_argument(entry.where + ": requires local_time_step=on or auto");
        run.pg_stiff_lts_ratio=ratio;
    }
    if (settings.contains("pg_wall_lts_ratio")) {
        const auto entry=settings.take("pg_wall_lts_ratio");
        run.pg_wall_lts_ratio=number(entry,true);
        if (run.pg_wall_lts_ratio!=0. && run.pg_wall_lts_ratio<1.)
            throw std::invalid_argument(entry.where + ": expected 0 or a finite ratio >= 1");
    }
    if (run.pg_wall_lts_ratio==0.) return;
    const std::string option="implicit.txt: pg_wall_lts_ratio";
    if (!is_sparse_pg(run.reconstruction.scheme) || !run.steady())
        throw std::invalid_argument(option+" requires ebrpg3 or ebrpg5 with time_scheme=steady");
    if (!run.pg_separate_wall_groups)
        throw std::invalid_argument(option+" requires pg_separate_wall_groups=on");
    if (run.local_time_step==LocalStepMode::Off)
        throw std::invalid_argument(option+" requires local_time_step=on or auto");
}
#endif

// Проверяет режим локального шага и записывает параметры его ограничителей из implicit.txt.
void read_local_step(Entries& settings, RunSettings& run) {
    if (settings.contains("local_time_step")) {
        const auto entry = settings.take("local_time_step");
        run.local_time_step = parse_local_time_step(entry.value, entry.where);
        if (run.local_time_step != LocalStepMode::Off && !run.steady())
            throw std::invalid_argument("implicit.txt: local_time_step requires time_scheme=steady");
    }
#ifdef AERO_HAS_PETROVGALERKIN
    read_pg_wall_steps(settings,run);
#endif
    if (settings.contains("local_time_step_residual_limit")) {
        run.local_time_step_residual_limit = read_residual_limit(settings.take("local_time_step_residual_limit"));
        if (run.local_time_step_residual_limit != ResidualLimit::Off && !run.steady())
            throw std::invalid_argument("local_time_step_residual_limit requires steady");
    }
    // Отсутствующий ключ сохраняет стандартное значение из AdaptiveStepSettings.
    const auto read_target = [&](const char* key, double& value) {
        if (settings.contains(key)) value = number(settings.take(key), false);
    };
    auto& adapt = run.adaptive_step;
    read_target("local_time_step_density_change", adapt.density);
    read_target("local_time_step_pressure_change", adapt.pressure);
    read_target("local_time_step_velocity_change", adapt.velocity);
    read_target("local_time_step_sa_change", adapt.sa);
    read_target("local_time_step_min_factor", adapt.min_factor);
    read_target("local_time_step_max_factor", adapt.max_factor);
    if (adapt.min_factor > 1.) throw std::invalid_argument("implicit.txt: local_time_step_min_factor must be <= 1");
    if (adapt.max_factor < 1.) throw std::invalid_argument("implicit.txt: local_time_step_max_factor must be >= 1");
    if (settings.contains("local_time_step_probe_node")) {
        run.local_time_step_probe_node = settings.count<std::uint64_t>("local_time_step_probe_node");
        if (!run.steady()) throw std::invalid_argument("local_time_step_probe_node requires steady");
    }
    if (settings.contains("local_time_step_max_ratio")) {
        const auto entry = settings.take("local_time_step_max_ratio");
        run.local_time_step_max_ratio = parse_local_step_ratio(entry.value, entry.where);
    }
    if (settings.contains("local_time_step_neighbor_ratio")) {
        const auto entry = settings.take("local_time_step_neighbor_ratio");
        run.local_time_step_neighbor_ratio = parse_local_step_ratio(entry.value, entry.where);
        if (run.local_time_step_neighbor_ratio && !run.steady())
            throw std::invalid_argument(entry.where + ": local_time_step_neighbor_ratio requires time_scheme=steady");
    }
}

// Выбирает схему по времени и читает настройки итераций для неявного решателя.
void read_time_scheme(Entries& main, RunSettings& run) {
    const auto time=lowercase(main.take("time_scheme"));
#ifdef AERO_HAS_PETROVGALERKIN
    const bool pg=is_sparse_pg(run.reconstruction.scheme);
    if (pg && time.value=="dopri5")
        run.time_scheme="dopri5";
    else
#endif
        run.time_scheme=choice(time, {"euler", "ssprk3", "bdf1", "bdf2", "steady"});
    if (run.uses_implicit_time()) {
        Entries settings(run.directories, "implicit");
        choice(lowercase(settings.take("solver")), {"bicgstab"});
        auto& controls = run.implicit_settings;
        if (settings.contains("steady_multigrid")) {
            const auto entry = settings.take("steady_multigrid");
#ifdef AERO_HAS_PETROVGALERKIN
            if (pg) {
                const auto mode=choice(lowercase(entry),{"off","on","v_cycle"});
                run.pg_v_cycle=mode=="v_cycle";
                controls.steady_multigrid=mode!="off";
            } else
#endif
                controls.steady_multigrid = choice(lowercase(entry), {"on","off"}) == "on";
            if (controls.steady_multigrid && !run.steady())
                throw std::invalid_argument(entry.where + ": steady_multigrid requires time_scheme=steady");
        }
        controls.damp_correction = settings.contains("solver_damp_correction") &&
            choice(lowercase(settings.take("solver_damp_correction")), {"on","off"}) == "on";
        controls.second_order = run.time_scheme == "bdf2";
        controls.roe = choice(lowercase(settings.take("jacobian_flux")), {"lf","roe"}) == "roe";
        controls.csgs = choice(lowercase(settings.take("preconditioner")), {"bj","csgs"}) == "csgs";
#ifdef AERO_HAS_PETROVGALERKIN
        if (pg && settings.contains("pg_jv"))
            run.pg_jv=parse_pg_jv(settings.take("pg_jv"));
        if (pg && settings.contains("pg_mode_preconditioner"))
            read_pg_mode_preconditioner(settings.take("pg_mode_preconditioner"),run);
        if (pg && settings.contains("pg_sipg_jv_cutoff")) {
            const auto entry=settings.take("pg_sipg_jv_cutoff");
            run.pg_sipg_jv_cutoff=number(entry,true);
            if (run.pg_sipg_jv_cutoff && !run.pg_sipg_mode_block())
                throw std::invalid_argument(entry.where+": requires pg_viscosity=sipg and pg_mode_preconditioner=lf_diagonal");
        }
        read_pg_cycle_correction(settings,run);
#endif
        // Читает относительный допуск и проверяет, что он строго между нулём и единицей.
        const auto relative = [&](const char* key) {
            const auto entry = settings.take(key);
            const double value = number(entry, false);
            if (value >= 1.) throw std::invalid_argument(entry.where + ": expected 0 < tolerance < 1");
            return value;
        };
        controls.simplified_jacobian = settings.contains("simplified_jacobian") &&
            choice(lowercase(settings.take("simplified_jacobian")), {"on","off"}) == "on";
        controls.compact_jacobian = settings.contains("compact_jacobian") &&
            choice(lowercase(settings.take("compact_jacobian")), {"on","off"}) == "on";
        controls.jacobian_update_every = settings.optional_count<unsigned>("jacobian_update_every");
        controls.without_predictor = settings.contains("newton_without_predictor") &&
            choice(lowercase(settings.take("newton_without_predictor")), {"on","off"}) == "on";
        controls.prediction_order = settings.optional_count<unsigned>("predictor_history_order");
        if (controls.prediction_order > implicit::KrylovFieldCount)
            throw std::invalid_argument("implicit.txt: predictor_history_order must be in [0,6]");
        // В старых файлах переиспользование матрицы уже задавалось интервалом.
        // Явный переключатель имеет приоритет и задаёт тот же режим решателя.
        if (settings.contains("simplified_newton"))
            controls.set_simplified_newton(choice(lowercase(settings.take("simplified_newton")), {"on","off"}) == "on");
        read_local_step(settings, run);
        if (settings.contains("steady_criterion"))
            run.steady_absolute = choice(lowercase(settings.take("steady_criterion")), {"relative", "absolute"}) == "absolute";
        if (settings.contains("steady_tol"))
            run.steady_tol = run.steady_absolute ? number(settings.take("steady_tol"), false) : relative("steady_tol");
        run.steady_max_steps = settings.optional_positive_count("steady_max_steps", run.steady_max_steps);
        controls.linear_relative = relative("solver_tol");
        controls.linear_max_iterations = settings.optional_positive_count("solver_max_iter", controls.linear_max_iterations);
        controls.newton_relative = relative("newton_tol");
        controls.max_iterations = settings.positive_count("newton_max_iter");
        controls.sa_max_corrections = settings.optional_positive_count("sa_max_corrections", controls.sa_max_corrections);
        settings.finish(&run.input_warnings);
    }
}

// Записывает настройки потока и загружает cfl.txt только при включённой стабилизации.
void read_flux_and_cfl(Entries& main, RunSettings& run) {
    if (main.contains("entropy_fix")) {
        const auto entry = lowercase(main.take("entropy_fix"));
        run.entropy_fix = entry.value == "on" ? .1 : entry.value == "off" ? 0. : number(entry,true);
        if (run.entropy_fix > 1.) throw std::invalid_argument("main.txt: entropy_fix must be off, on or in [0,1]");
    }
    run.upw_coeff = main.contains("upw_coeff") ? number(main.take("upw_coeff"), true) : 1;
    if (run.upw_coeff > 1)
        throw std::invalid_argument("main.txt: upw_coeff must be in [0, 1]");
    auto& stable = run.stabilization;
    if (main.contains("stabilization"))
        stable.mode = choice(main.take("stabilization"), {"off", "cfl", "low", "on"});
    if (main.contains("cfl_method"))
        run.cell_height_cfl = choice(main.take("cfl_method"), {"height", "spectral"}) == "height";
    if (main.contains("cfl_gas_only"))
        run.cfl_gas_only = choice(lowercase(main.take("cfl_gas_only")), {"on", "off"}) == "on";
    if (!stable.active() || main.contains("cfl")) {
        const auto entry = main.take("cfl");
        run.cfl = finite_number(entry);
        // В main.txt проверяется обычный CFL; адаптивный диапазон задаётся ниже в cfl.txt.
        Stabilization{}.validate(run.cfl, entry.where);
    }
    if (stable.active()) {
        if (run.background.active()) throw std::invalid_argument("stabilization requires Equations = Euler");
        Entries control(run.directories, "cfl");
        stable.interval = control.count<std::uint64_t>("cfl_num_steps");
        stable.factor = finite_number(control.take("cfl_coeff"));
        run.cfl = finite_number(control.take("cfl_init"));
        stable.minimum = finite_number(control.take("cfl_min"));
        stable.maximum = finite_number(control.take("cfl_max"));
        stable.validate(run.cfl, "cfl.txt");
        control.finish(&run.input_warnings);
    }
}

// Проверяет параметры запуска и разбиения. Имя исполнителя определяет файл выбора устройств.
std::string read_execution(Entries& main, RunSettings& run, const ReconstructionSchemeInfo& scheme) {
    const auto backend = choice(main.take("backend"), {"cpu", "cuda", "hip", "gpu"});
#ifndef AERO_WITH_HIP
    if (backend == "hip") throw std::invalid_argument("backend=hip requires a HIP build");
#endif
    run.use_cuda = backend != "cpu";
    run.riemann_solver = choice(main.take("riemann_solver"), {"roe", "lf"});
    run.steps_fo = main.optional_count<std::uint64_t>("steps_fo");
    run.t_fo = main.contains("t_fo") ? number(main.take("t_fo"), true) : 0.;
    run.final_time = run.steady() && !main.contains("final_time") ? 0. : number(main.take("final_time"), true);
    run.trace_ratio_min = main.contains("trace_ratio_min") ? number(main.take("trace_ratio_min"), true) : 0;
    run.trace_ratio_max =
        main.contains("trace_ratio_max") ? number(main.take("trace_ratio_max"), false) : 1e16;
    if (run.trace_ratio_min >= 1 || run.trace_ratio_max <= 1)
        throw std::invalid_argument("main.txt: expected 0 <= trace_ratio_min < 1 < trace_ratio_max");
    read_partition_settings(main, scheme.default_memory_factor, run);
    return backend;
}

// Задаёт число потоков, ограничения очереди и периоды записи отчётов и контрольных точек.
void read_output_controls(Entries& main, RunSettings& run) {
    run.omp_threads = main.optional_count<int>("omp_threads");
    if (main.contains("zip_queue_frames")) run.zip_queue_frames = main.count<std::size_t>("zip_queue_frames");
    if (main.contains("zip_queue_mib")) run.zip_queue_mib = main.count<std::size_t>("zip_queue_mib");
    if (!run.zip_queue_frames || !run.zip_queue_mib ||
        run.zip_queue_mib > std::numeric_limits<std::size_t>::max() / (1024*1024))
        throw std::invalid_argument("main.txt: zip_queue_frames and zip_queue_mib must be positive and fit in memory size");
    if (main.contains("exact_solution")) {
        const auto mode = choice(main.take("exact_solution"), {"off", "formula", "fields", "on"});
        if (mode == "fields") run.exact_solution = ExactSolution::Fields;
        if (mode == "formula" || mode == "on") run.exact_solution = ExactSolution::Formula;
    }
    if (main.contains("control_every")) run.control_every = main.count<std::uint64_t>("control_every");
    run.prophecy_every_step = main.optional_count<std::uint64_t>("prophecy_every_step");
    run.report_every = main.optional_count<std::uint64_t>("report_every");
    run.recovery_every_steps = main.optional_count<std::uint64_t>("recovery_every_steps");
}

#ifdef AERO_HAS_ROTATION
// Извлекает движение блока из группы prefix. В прежнем формате префикс пуст.
void read_block_motion(Entries& file, const std::string& prefix, rotation::Block& block) {
    block.center=coordinate_setting(file.take(prefix+"center"));
    block.axis=coordinate_setting(file.take(prefix+"axis"));
    if (!normalize_axis(block.axis)) throw std::invalid_argument("rotation.txt: invalid axis");
    block.omega=finite_number(file.take(prefix+"omega"));
}

// Одна ссылка вида имя_блока:метка. Разделяем только по первому двоеточию,
// чтобы сохранить исходные метки с пробелами и двоеточиями.
struct SideName {
    unsigned block;    // Индекс в таблице блоков.
    std::string patch; // Имя физического участка без префикса блока.
};

// Проверяет ссылку entry по таблице имён и возвращает разрешённую сторону стыка.
SideName read_side(const Entry& entry, const std::map<std::string,unsigned>& names) {
    const std::string value=label(entry.value,entry.where);
    if (value.find('\t')!=std::string::npos) throw std::invalid_argument(entry.where+": unexpected tab");
    const auto colon=value.find(':');
    if (colon==std::string::npos || !colon || colon+1==value.size())
        throw std::invalid_argument(entry.where+": expected block:patch");
    const auto found=names.find(value.substr(0,colon));
    if (found==names.end()) throw std::invalid_argument(entry.where+": unknown block "+value.substr(0,colon));
    return {found->second,value.substr(colon+1)};
}

// Читает все сетки, затем связывает их по именам. Взаимные ссылки храним
// индексами, чтобы копирование настроек не оставляло указателей в старый массив.
void read_sliding(Entries& file, unsigned count, RunSettings& run) {
    std::map<std::string,unsigned> names;
    for (unsigned i=0;i<count;++i) {
        const std::string prefix="block"+std::to_string(i+1)+".";
        const auto name=file.take(prefix+"name");
        rotation::InputBlock block{};
        block.name=label(name.value,name.where);
        if (block.name.find_first_of(":\t")!=std::string::npos || !names.emplace(block.name,i).second)
            throw std::invalid_argument(name.where+": invalid or duplicate block name "+block.name);
        if (!i && !run.mesh_path.empty()) {
            if (file.contains(prefix+"mesh"))
                throw std::invalid_argument("rotation.txt: specify either main:mesh or block1.mesh");
            block.mesh_path=run.mesh_path;
        } else {
            const auto mesh=file.take(prefix+"mesh");
            block.mesh_path=resolve(run.directories.input,label(mesh.value,mesh.where));
            if (!i) run.mesh_path=block.mesh_path;
        }
        read_block_motion(file,prefix,block);
        if (file.contains(prefix+"phase")) block.phase=finite_number(file.take(prefix+"phase"));
        if (file.contains(prefix+"farfield")) {
            const auto entry=file.take(prefix+"farfield");
            block.farfield=label(entry.value,entry.where);
        }
        run.rotation_blocks.push_back(std::move(block));
    }
    const unsigned pairs=file.positive_count("interfaces");
    std::set<std::pair<unsigned,std::string>> assigned;
    for (unsigned i=0;i<pairs;++i) {
        const std::string prefix="interface"+std::to_string(i+1)+".";
        const auto a=read_side(file.take(prefix+"a"),names);
        const auto b=read_side(file.take(prefix+"b"),names);
        if (a.block==b.block) throw std::invalid_argument(prefix+"a and b must belong to different blocks");
        // На одну физическую метку разрешена только одна пара обмена.
        const auto attach=[&](const SideName& side,unsigned peer,bool first) {
            if (!assigned.emplace(side.block,side.patch).second)
                throw std::invalid_argument(prefix+"duplicate interface patch "+side.patch);
            run.rotation_blocks[side.block].sides.push_back({i+1,peer,first,side.patch});
        };
        attach(a,b.block,true);
        attach(b,a.block,false);
    }
    for (const auto& block:run.rotation_blocks)
        if (block.sides.empty()) throw std::invalid_argument("rotation.txt: no interface for block "+block.name);
}

// Читает необязательный предел поворота за физический шаг в градусах.
// Отсутствие ключа и off равнозначны. Числовое значение строго положительно.
double angle_limit(Entries& file, const std::string& key) {
    if (!file.contains(key)) return 0.;
    const auto entry = lowercase(file.take(key));
    return entry.value == "off" ? 0. : number(entry, false);
}

// Проверяет совместимость уравнений с движением. Читает rotation.txt один раз,
// нормирует ось блока и сохраняет его собственный закон движения в списке задачи.
// linear определяется до загрузки файла фонового состояния.
void read_rotation(RunSettings& run, bool linear) {
    if (linear) throw std::invalid_argument("rotation requires Equations = Euler");
    if (run.reconstruction_variables=="characteristic_flux")
        throw std::invalid_argument("rotation supports reconstruction_variables = characteristic or flux");
    Entries file(run.directories,"rotation");
    const double absolute = angle_limit(file, "max_angle_deg");
    const double relative = angle_limit(file, "max_relative_angle_deg");
    const unsigned count=file.optional_positive_count("blocks",1);
    if (count>1) {
        run.check_phases=file.optional_positive_count("check_phases",run.check_phases);
        read_sliding(file,count,run);
    } else {
        rotation::InputBlock block{};
        block.name=file.contains("name") ? file.take("name").value : "mesh";
        read_block_motion(file,"",block);
        run.rotation_blocks.push_back(std::move(block));
    }
    file.finish(nullptr);
    run.rotation_step = rotation::AngleStep(run.rotation_blocks, absolute, relative, run.steady());
}
#endif

// Проверяет совместимость физических моделей с выбранными уравнениями и возможностями сборки.
void read_models(Entries& main, RunSettings& run, bool linear) {
    if (main.contains("viscosity"))
        run.viscosity.law = choice(lowercase(main.take("viscosity")), {"off", "normal", "sutherland"});
    if (linear && run.viscosity.law != "off") throw std::invalid_argument("viscosity requires Equations = Euler");
    if (main.contains("Turbulence")) {
        const bool enabled = choice(lowercase(main.take("Turbulence")), {"on","off"}) == "on";
        if (enabled) {
            if (linear || run.viscosity.law == "off")
                throw std::invalid_argument("Turbulence = On requires Equations = Euler and viscosity = normal or sutherland");
            Entries model(run.directories, "turbulence");
            run.turbulence.enabled = true;
            const auto kind=choice(lowercase(model.take("model")), {"rans","les","ddes"});
            run.turbulence.ddes=kind=="ddes";
            // Один файл можно использовать и для RANS. В этом режиме зона не участвует в расчёте.
            if (model.contains("zone")) {
                const auto zone=model.take("zone");
                if (kind!="rans") run.turbulence_zone=zone.value;
            }
            if (kind=="les") choice(lowercase(model.take("les_eq")), {"sigma"});
            if (kind!="rans") {
                auto& les = run.turbulence.les;
                const auto scale = lowercase(model.take("subgridscale"));
                using turbulence::Scale;
                const auto name = scale.value=="delta_omega^tilde" ? "delta_omega_tilde" : scale.value;
                for (Scale candidate : {Scale::Max,Scale::Min,Scale::Vol,Scale::Omega,Scale::OmegaTilde,Scale::Sla})
                    if (name==turbulence::scale_name(candidate)) les.scale=candidate;
                if (les.scale==Scale::Off) throw std::invalid_argument(scale.where + ": unknown subgridscale " + scale.value);
                if (kind=="les" && model.contains("c_sigma")) les.c_sigma = number(model.take("c_sigma"),false);
                if (model.contains("switch_on_vtm"))
                    les.switch_on_vtm = choice(lowercase(model.take("switch_on_vtm")), {"on","off"}) == "on";
                if (model.contains("F_KH_lim")) {
                    les.f_kh_lim = number(model.take("F_KH_lim"),true);
                    if (les.f_kh_lim>1.) throw std::invalid_argument("turbulence.txt: F_KH_lim must be in [0,1]");
                }
                if (kind=="ddes" && les.scale==Scale::Sla && model.contains("sla_shield_epsilon")) {
                    les.sla_shield_epsilon=number(model.take("sla_shield_epsilon"),true);
                    if (les.sla_shield_epsilon>=1.)
                        throw std::invalid_argument("turbulence.txt: sla_shield_epsilon must be in [0,1)");
                }
            }
            if (kind!="les") {
                if (run.turbulence.ddes && model.contains("c_des"))
                    run.turbulence.c_des=number(model.take("c_des"),false);
                choice(lowercase(model.take("rans_eq")), {"sa"});
                if (model.contains("sa_high_order"))
                    run.turbulence.high_order = choice(lowercase(model.take("sa_high_order")), {"on","off"}) == "on";
                run.turbulence.nut_nu_amb = number(model.take("nut_nu_amb"), true);
            }
            if (model.contains("pr_t")) run.turbulence.prandtl = number(model.take("pr_t"), false);
            model.finish(&run.input_warnings);
        }
    }
    if (main.contains("sponge") && choice(lowercase(main.take("sponge")), {"on", "off"}) == "on") {
        read_sponge(run);
    }
    if (main.contains("rotation") && choice(lowercase(main.take("rotation")), {"on","off"})=="on") {
#ifdef AERO_HAS_ROTATION
        read_rotation(run,linear);
#else
        throw std::invalid_argument("rotation = on requires the source/rotation module and AERO_ENABLE_ROTATION");
#endif
    }
#ifdef AERO_HAS_ROTATION
    if (!run.sponge.block.empty()) {
        bool found=false;
        for (const auto& block:run.rotation_blocks) found|=run.sponge.includes(block.name);
        if (!found) throw std::invalid_argument("sponge.txt: unknown rotation block '"+run.sponge.block+"'");
    }
#endif
}

// Читает из main настройки Туркеля и записывает их в run после проверки режима расчёта.
// При отсутствии ключа или значении off предобусловливание остаётся выключенным.
void read_turkel(Entries& main, RunSettings& run) {
    const bool enabled=main.contains("turkel") && choice(lowercase(main.take("turkel")),{"off","on"})=="on";
    const double limit=main.contains("turkel_min_mach") ? number(main.take("turkel_min_mach"),false) : 0.;
    if (limit>1. || (limit && !std::isfinite(1./(limit*limit))))
        throw std::invalid_argument("main.txt: turkel_min_mach must be in (0,1] with finite inverse square");
    if (!enabled) return;
    if (!run.steady() || run.background.active())
        throw std::invalid_argument("turkel = on requires time_scheme = steady and Equations = Euler");
#ifdef AERO_HAS_ROTATION
    if (!run.rotation_blocks.empty())
        throw std::invalid_argument("turkel = on requires a stationary mesh (rotation = off)");
#endif
    if (run.implicit_settings.jacobian_update_every>1)
        throw std::invalid_argument("turkel = on requires jacobian_update_every = 0 or 1");
    run.turkel=true;
    run.turkel_min_mach=limit;
}

// Читает свойства газа и завершает настройку фона для линейной задачи.
void read_gas(RunSettings& run, bool linear) {
    Entries gas(run.directories, "gas");
    const Entry gamma = gas.take("gamma");
    run.gamma = number(gamma, false);
    if (run.gamma <= 1)
        throw std::invalid_argument(gamma.where + ": expected gamma > 1");
    if (gas.contains("mach")) run.mach = number(gas.take("mach"), true);
    run.mach_inf = gas.contains("mach_inf") ? number(gas.take("mach_inf"), true) : run.mach;
    if (run.turkel && !run.turkel_min_mach) {
        run.turkel_min_mach=run.mach_inf ? std::min(1.,run.mach_inf) : .01;
        if (!std::isfinite(1./(run.turkel_min_mach*run.turkel_min_mach)))
            throw std::invalid_argument("mach_inf too small for Turkel, specify turkel_min_mach");
    }
    if (gas.contains("rho_inf") || gas.contains("p_inf")) {
        if (gas.contains("rho_inf")) run.ambient.rho = number(gas.take("rho_inf"), false);
        if (gas.contains("p_inf")) run.ambient.p = number(gas.take("p_inf"), false);
        run.ambient = FreestreamGas{run.gamma,run.mach,0.,0.}.ambient(run.ambient);
    }
    if (gas.contains("phi")) run.reference_phi = finite_number(gas.take("phi"));
    if (gas.contains("theta")) run.reference_theta = finite_number(gas.take("theta"));
    read_viscosity_parameters(gas, run.viscosity);
    if (run.viscosity.law != "off" && !run.mach) throw std::invalid_argument("gas.txt: missing mach");
    gas.finish(&run.input_warnings);
    if (linear) {
        run.background.sound = std::sqrt(run.gamma*(run.background.p/run.background.rho));
        if (!(run.background.sound > 0.) || !std::isfinite(run.background.sound))
            throw std::invalid_argument("linear.txt: invalid background sound speed");
    }
}

// Загружает список устройств, объединяет расписания полей и таблиц и разрешает пути от входного каталога.
void read_case_files(RunSettings& run, const std::string& backend) {
    if (run.use_cuda) {
        Entries cuda(run.directories, backend == "gpu" || backend == "hip" ? "gpu" : "cuda");
        run.devices = device_list(cuda.take("devices"));
        cuda.finish(&run.input_warnings);
    }
    run.initial_path = resolve(run.directories.input, "init.txt");
    run.boundary_path = resolve(run.directories.input, "bc.txt");
    run.output_zones = read_output_zones(resolve(run.directories.input, "output.txt"), &run.input_warnings);
    for (auto& table:read_output_zones(resolve(run.directories.input,"history.txt"),nullptr,true)) {
        if (!table.monitor->points.empty()) table.monitor->points=resolve(run.directories.input,table.monitor->points);
#ifdef AERO_HAS_ROTATION
        if (table.monitor->turns && !table.monitor->turns->bind(table,run)) continue;
#endif
        if (table.monitor->interface_id) {
#ifdef AERO_HAS_ROTATION
            if (run.rotation_blocks.size()<2)
#endif
                throw std::invalid_argument("history.txt: interface requires sliding rotation blocks");
        }
        if (history::requests_angles(table.variables)) {
#ifdef AERO_HAS_ROTATION
            if (run.rotation_blocks.empty()) throw std::invalid_argument("history.txt: angles require rotation = on");
            // В слайдинге имя опорного блока может задаваться через wall_label.
            // Привязка двух фаз выполняется при проверке всех меток в validate_output.
            if (run.rotation_blocks.size()==1) {
                if (!table.monitor->relative_to.empty())
                    throw std::invalid_argument("history.txt: relative_to needs two different blocks");
                table.monitor->angles=std::make_shared<rotation::HistoryAngles>(
                    run.rotation_blocks.front(),nullptr,run.steady());
            }
#else
            throw std::invalid_argument("history.txt: angles require AERO_ENABLE_ROTATION");
#endif
        }
        run.output_zones.push_back(std::move(table));
    }
#ifdef AERO_HAS_ROTATION
    // Связываем одноблочные снимки с тем же описанием движения, что и у поверхностей.
    if (run.rotation_blocks.size()==1) {
        const auto& b=run.rotation_blocks.front();
        for (auto& zone:run.output_zones) if (!zone.monitor) zone.motion=b.output_motion(run.steady());
    }
#endif
    for (const auto& zone:run.output_zones) if (!zone.block.empty()) {
#ifdef AERO_HAS_ROTATION
        if (run.rotation_blocks.size()>1) continue;
        if (zone.monitor && !run.rotation_blocks.empty() && zone.block==run.rotation_blocks.front().name) continue;
#endif
        throw std::invalid_argument("output.txt: block requires multiple rotation blocks");
    }
    for (auto& zone : run.output_zones)
        if (!zone.submesh.empty()) zone.submesh=resolve(run.directories.input,zone.submesh);
    for (const auto& zone:run.output_zones) if (zone.fwh_wall()) {
        if (run.background.active()) throw std::invalid_argument("fwh_wall requires Euler");
    }
    if (run.turbulence.uses_sigma()) {
        for (auto& zone:run.output_zones) for (auto& field:zone.variables) {
            if (field=="nu_tilde") throw std::invalid_argument(std::string(zone.monitor ? "history.txt: " : "output.txt: ")+"nu_tilde requires RANS SA or DDES SA");
            if (field=="turbulence") field="nut";
        }
    }
    if (!run.turbulence.enabled) for (const auto& zone:run.output_zones)
        for (const auto& field:zone.variables) if(diagnostic::turbulent(field))
            throw std::invalid_argument(std::string(zone.monitor ? "history.txt: " : "output.txt: ")+field+" requires Turbulence = On");
}

} // namespace

// Читает и согласует настройки постановки, модулей и командной строки.
RunSettings read_run_settings(const RunDirectories& directories) {
    if (directories.input.empty() || directories.output.empty())
        throw std::invalid_argument("input and output directories are required");
    RunSettings run{};
    run.directories = directories;
    Entries main(directories, "main");
    const auto scheme = read_reconstruction(main, run);
    const bool linear = read_background(main, run);
    read_time_scheme(main, run);
    read_flux_and_cfl(main, run);
    // Начальное ограничение общее для всех шаблонов. Дальше решатель учитывает изменения CFL по шагам.
    if (scheme.family == ReconstructionFamily::Mp)
        run.reconstruction.mp5_alpha = mp5_alpha_for_time_scheme(run.cfl, run.uses_implicit_time());
    const auto backend = read_execution(main, run, scheme);
    read_output_controls(main, run);
    read_models(main, run, linear);
#ifdef AERO_HAS_PETROVGALERKIN
    validate_pg_sa(run);
    if (run.pg_sipg && (run.viscosity.law=="off" || run.turbulence.uses_sigma()))
        throw std::invalid_argument("scheme.txt: pg_viscosity=sipg requires viscosity and laminar flow or SA");
#ifdef AERO_HAS_ROTATION
    if (run.pg_sipg && !run.rotation_blocks.empty())
        throw std::invalid_argument("scheme.txt: pg_viscosity=sipg requires a stationary mesh");
#endif
    validate_pg_mode_settings(run);
#endif
    read_turkel(main, run);
    if (run.mesh_path.empty()) throw std::invalid_argument("main.txt: missing mesh");
    main.finish(&run.input_warnings);
    read_gas(run, linear);
    read_case_files(run, backend);
#ifdef _OPENMP
    // Настройка OpenMP действует на вызывающую задачу. При повторном запуске с omp_threads=0
    // возвращаем исходные параметры, чтобы предыдущая постановка не определяла число потоков.
    static thread_local const int default_threads = omp_get_max_threads();
    static thread_local const int default_dynamic = omp_get_dynamic();
    omp_set_dynamic(run.omp_threads ? 0 : default_dynamic);
    omp_set_num_threads(run.omp_threads ? run.omp_threads : default_threads);
#endif
    return run;
}
}
