#include "../parallel/backend.h"
#include "startup.h"
#include "../io/settings_text.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <system_error>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#include <fcntl.h>
#include <io.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace aero {
// Печатает начало этапа подготовки с немедленным обновлением консоли.
void stage(const char* name) {
    std::cout << name << "... " << std::flush;
}
// Отмечает завершение этапа подготовки в консоли.
void done() {
    std::cout << "done" << std::endl;
}
// Возвращает непустые строки настроек для вывода постановки в журнал.
std::string settings_text(const std::string& path) {
    auto in = settings_detail::open(path);
    std::ostringstream text;
    std::string line;
    bool first = true;
    while (std::getline(in, line)) {
        if (first && line.compare(0, 3, "\xef\xbb\xbf") == 0)
            line.erase(0, 3);
        first = false;
        line = settings_detail::trim(line);
        if (!line.empty() && line.front() != '#')
            text << line << '\n';
    }
    if (in.bad() || !in.eof())
        throw std::runtime_error("Cannot read " + path);
    return text.str();
}
// Печатает параметры, по которым фактически запускается расчёт.
void show_settings(const RunSettings& r) {
    std::cout << std::setprecision(15) << "Run settings\ninput = " << r.directories.input
              << "\noutput = " << r.directories.output << "\ninteractive = " << r.directories.interactive
              << "\nEquations = " << (r.background.active() ? "Linear" : "Euler")
              << "\nmesh = " << r.mesh_path << "\nbackend = " << (r.use_cuda ? gpu_backend_name : "cpu")
              << "\nreconstruction = " << r.reconstruction
              << "\nstencil_geometry = " << r.stencil_geometry << "\nstencil_max_angle = " << r.stencil_max_angle
                << "\nreconstruction_variables = " << r.reconstruction_variables
              << "\neuler_solver = " << r.euler_solver << "\ntime_scheme = " << r.time_scheme
              << "\nupw_coeff = " << r.upw_coeff << "\ntrace_ratio_min = " << r.trace_ratio_min << "\ntrace_ratio_max = " << r.trace_ratio_max
              << "\ngamma = " << r.gamma << "\ncfl = " << r.cfl
              << "\ncfl_method = " << (r.cell_height_cfl ? "height" : "spectral");
#ifdef AERO_HAS_TURBULENCE
    std::cout << "\ncfl_gas_only = " << (r.cfl_gas_only ? "on" : "off");
#endif
#ifdef AERO_HAS_VISCOSITY
    if (r.viscosity.law != "off") {
        const auto& v = r.viscosity;
        std::cout << "\nviscosity = " << v.law << " (AES)"
                  << "\nreynolds = " << v.reynolds << "\nprandtl = " << v.prandtl
                  << "\nt_amb = " << v.t_amb;
        if (v.law == "sutherland") std::cout << "\nsutherland_s = " << v.sutherland_s;
    }
#endif
#ifdef AERO_HAS_TURBULENCE
    if (r.turbulence.enabled) {
        const auto& t=r.turbulence;
        std::cout << "\nTurbulence = On (" << (t.ddes ? "DDES SA" : t.uses_sa() ? "RANS SA" : "LES Sigma") << ')';
        if (t.uses_sa()) std::cout << "\nnut_nu_amb = " << t.nut_nu_amb;
        if (t.les.scale!=turbulence::Scale::Off) std::cout << "\nsubgridscale = " << turbulence::scale_name(t.les.scale);
        if (!r.turbulence_zone.empty()) std::cout << "\nturbulence zone = " << r.turbulence_zone;
        if (t.ddes) std::cout << "\nc_des = " << t.c_des;
        if (t.uses_sigma()) std::cout << "\nc_sigma = " << t.les.c_sigma;
        if (t.les.scale==turbulence::Scale::Sla)
            std::cout << "\nswitch_on_vtm = " << (t.les.switch_on_vtm ? "on" : "off") << "\nF_KH_lim = " << t.les.f_kh_lim;
        if (t.ddes && t.les.scale==turbulence::Scale::Sla && t.les.sla_shield_epsilon>0.)
            std::cout << "\nsla_shield_epsilon = " << t.les.sla_shield_epsilon;
        std::cout << "\npr_t = " << t.prandtl;
    }
#endif
    if (r.mach > 0.) std::cout << "\nmach = " << r.mach;
    if (r.background.active()) {
        std::cout << "\nBackground: rho0 = " << r.background.rho << ", p0 = " << r.background.p;
        const char* names[] = {"ux0", "uy0", "uz0"};
        for (unsigned j = 0; j < r.background_velocities; ++j)
            std::cout << ", " << names[j] << " = " << r.background.velocity[j];
        std::cout << ", c0 = " << r.background.sound << "\nOutput fields are perturbations.";
    }
    if (r.steps_fo) std::cout << "\nsteps_fo = " << r.steps_fo;
    if (r.t_fo > 0.) std::cout << "\nt_fo = " << r.t_fo;
    if (!r.steady()) std::cout << "\nfinal_time = " << r.final_time;
    std::cout << "\nomp_threads = " << r.omp_threads << " (runtime maximum ";
#ifdef _OPENMP
    std::cout << omp_get_max_threads();
#else
    std::cout << 1;
#endif
    std::cout << ")\nreport_every = " << r.report_every << '\n';
    if (r.prophecy_every_step) std::cout << "prophecy_every_step = " << r.prophecy_every_step << '\n';
    if (r.steady())
        std::cout << "local_time_step = " << local_step_name(r.local_time_step) << "\nsteady_criterion = " << (r.steady_absolute ? "absolute" : "relative") << "\nsteady_tol = " << r.steady_tol << "\nsteady_max_steps = " << r.steady_max_steps << '\n';
    if (r.steady()) std::cout << "steady_multigrid = " << (r.implicit_settings.steady_multigrid ? "on" : "off") << '\n';
    if (r.local_time_step == LocalStepMode::Auto) {
        const auto& a = r.adaptive_step;
        std::cout << "local_time_step_density_change = " << a.density << "\nlocal_time_step_pressure_change = " << a.pressure
                  << "\nlocal_time_step_velocity_change = " << a.velocity << "\nlocal_time_step_sa_change = " << a.sa
                  << "\nlocal_time_step_min_factor = " << a.min_factor << "\nlocal_time_step_max_factor = " << a.max_factor << '\n';
        std::cout << "local_time_step_residual_limit = " << residual_limit_name(r.local_time_step_residual_limit) << '\n';
        if (r.local_time_step_probe_node != ~std::uint64_t(0))
            std::cout << "local_time_step_probe_node = " << r.local_time_step_probe_node << '\n';
    }
    if (r.local_time_step != LocalStepMode::Off) {
        if (r.local_time_step_neighbor_ratio > 0.)
            std::cout << "local_time_step_neighbor_ratio = " << r.local_time_step_neighbor_ratio << '\n';
        std::cout << "local_time_step_max_ratio = ";
        if (r.local_time_step_max_ratio) std::cout << r.local_time_step_max_ratio;
        else std::cout << "off";
        std::cout << '\n';
    }
    if (r.uses_implicit_time())
        std::cout <<  "solver = BiCGSTAB\njacobian_flux = " << (r.implicit_settings.roe ? "Roe" : "LF")
                  << "\npreconditioner = " << (r.implicit_settings.csgs ? "CSGS" : "BJ") << "\nsolver_tol = "
                  << r.implicit_settings.linear_relative << "\nsolver_max_iter = " << r.implicit_settings.linear_max_iterations
                  << "\nnewton_tol = " << r.implicit_settings.newton_relative
                  << "\nnewton_without_predictor = " << (r.implicit_settings.without_predictor ? "on" : "off")
                  << "\npredictor_history_order = " << r.implicit_settings.prediction_order
                  << "\nsimplified_jacobian = " << (r.implicit_settings.simplified_jacobian ? "on" : "off")
                  << "\ncompact_jacobian = " << (r.implicit_settings.compact_jacobian ? "on" : "off")
                  << "\nsolver_damp_correction = " << (r.implicit_settings.damp_correction ? "on" : "off")
                  << "\nsimplified_newton = " << (r.implicit_settings.simplified_newton() ? "on" : "off")
                  << "\njacobian_update_every = " << r.implicit_settings.jacobian_update_every
                  << "\nnewton_max_iter = " << r.implicit_settings.max_iterations
                  << "\nsa_max_corrections = " << r.implicit_settings.sa_max_corrections << '\n';
    if (r.reconstruction == "mp5" || r.reconstruction == "MPWENO5")
        std::cout << "mp6_hybrid = " << r.mp6_hybrid << '\n';
    if (r.reconstruction == "MPWENO5")
        std::cout << "mpweno_ad_corr = " << (r.mpweno_ad_corr ? "on" : "off") << '\n';
    if (r.use_cuda) {
        std::cout << "devices =";
        for (auto id : r.devices)
            std::cout << ' ' << id;
        std::cout << '\n';
    }
    std::cout << "Output zones = " << r.output_zones.size() << '\n';
    for (const auto& z : r.output_zones) {
        std::cout << "  [" << z.name << "] file = " << z.file;
        if (z.average) std::cout << "  zone = avg  int = " << z.interval;
        if (!z.every_time)
            std::cout << "  every_steps = " << z.every_steps;
        else
            std::cout << "  every_time = " << z.every_time;
        if (z.tmin>0.) std::cout<<"  tmin = "<<z.tmin;
        if (std::isfinite(z.tmax)) std::cout<<"  tmax = "<<z.tmax;
        if (!z.submesh.empty()) std::cout<<"  surface = "<<z.submesh
            <<"  location = "<<(z.location==FieldLocation::Cell?"cell":"node");
        std::cout << "  layout = " << (z.global ? "global" : "local") << "  multi = " << static_cast<int>(z.multi)
                  << "  format = "
                  << (z.format == FieldFormat::Text     ? "text"
                      : z.format == FieldFormat::Binary ? "binary"
                      : z.format == FieldFormat::Zstd   ? "zstd"
                                                        : "lzma")
                  << "  zip = " << z.zip << "  precision = float" << field_bytes(z.precision)*8 << "  variables =";
        for (const auto& v : z.variables)
            std::cout << ' ' << v;
        if (z.visualize()) {
            std::cout << "  visualization = ";
            if (z.tecplot) std::cout << "tecplot";
            if (z.tecplot && z.vtk) std::cout << ",";
            if (z.vtk) std::cout << "vtk";
        }
        std::cout << '\n';
    }
}
// Выводит имена участков сетки и число помеченных граней каждого участка.
void show_boundary_labels(const Mesh& mesh) {
    const auto& data = mesh.data();
    std::vector<std::size_t> counts(data.patch_names.size());
    for (auto patch : data.boundary_patch)
        ++counts.at(static_cast<std::size_t>(patch));
    std::cout << "Boundary label\tFaces\n";
    for (std::size_t i = 0; i < counts.size(); ++i)
        std::cout << data.patch_names[i] << '\t' << counts[i] << '\n';
}
// При первом запуске создаёт заготовку секций по меткам сетки. Возвращает false, если её нужно заполнить.
bool prepare_boundary_file(const RunSettings& run, const std::vector<std::string>& names) {
    const std::string& path = run.boundary_path;
    std::FILE* file = nullptr;
    int error = 0;
    if (!std::ifstream(path.c_str())) {
#ifdef _WIN32
        // В старой библиотеке времени выполнения MinGW режим fopen("wx") недоступен.
        // Флаг исключительного создания защищает уже существующий bc.txt и в этой сборке.
        const int fd = _open(path.c_str(), _O_WRONLY | _O_CREAT | _O_EXCL | _O_TEXT, _S_IREAD | _S_IWRITE);
        if (fd >= 0) {
            file = _fdopen(fd, "w");
            if (!file) {
                error = errno;
                _close(fd);
            }
        } else {
            error = errno;
        }
#else
        file = std::fopen(path.c_str(), "wx");
        if (!file)
            error = errno;
#endif
    }
    // В режиме исключительного создания только один процесс может записать заготовку.
    const bool created = file != nullptr;
    if (file) {
        std::string sections = "# Fill every boundary section. For a periodic pair, keep one section with "
                               "pair and translation.\n";
        for (const auto& name : names) {
            if (name.find_first_of("#\"") == std::string::npos && name == settings_detail::trim(name)) {
                sections += "\n[" + name + "]\n";
                continue;
            }
            sections += "\n[\"";
            for (char c : name) {
                sections += c;
                if (c == '"')
                    sections += c;
            }
            sections += "\"]\n";
        }
        const bool written = std::fwrite(sections.data(), 1, sections.size(), file) == sections.size();
        if (std::fclose(file) != 0 || !written)
            throw std::runtime_error("Cannot write " + path);
        std::cout << "Created " << path << " with empty boundary sections.\n";
    } else if (error && error != EEXIST)
        throw std::system_error(error, std::generic_category(), "Cannot open " + path);
    // В интерактивном запуске условия читаются снова после редактирования файла пользователем.
    if (run.directories.interactive) {
        std::cout << "Edit " << path << ", save it and press Enter to reload boundary conditions.\n"
                  << std::flush;
        std::string reply;
        if (!std::getline(std::cin, reply))
            throw std::runtime_error("End of input while waiting for Enter");
    } else if (created && !names.empty()) {
        std::cout << "Fill " << path << " and run aero again.\n";
        return false;
    }
    return true;
}
// Выделяет новый пронумерованный каталог продолжения, чтобы отличать результаты разных перезапусков.
unsigned create_resume_directory(const std::string& prefix) {
    for (unsigned i = 1; i; i++) {
        // Номер резервируется созданием каталога. Если его занял предыдущий запуск, пробуем следующий.
        const std::string path = prefix + std::to_string(i);
#ifdef _WIN32
        const int status = _mkdir(path.c_str());
#else
        const int status = mkdir(path.c_str(), 0777);
#endif
        if (!status)
            return i;
        if (errno != EEXIST)
            throw std::runtime_error("Cannot create output directory " + path);
    }
    throw std::runtime_error("Too many recovery output directories");
}
namespace {
// Создаёт вложенный каталог для файла зоны вывода.
void prepare_zone_directory(const std::string& directory, const OutputZone& zone) {
    const auto slash = zone.file.find_last_of("/\\");
    if (slash != std::string::npos)
        create_output_directory(directory + "/" + zone.file.substr(0, slash));
}
}
// Готовит каталог расчёта и подкаталоги запрошенных зон вывода.
void prepare_output_directories(const RunSettings& run) {
    create_output_directory(run.directories.output);
    if (!run.directories.geometry_only)
        for (const auto& z : run.output_zones)
            prepare_zone_directory(run.directories.output, z);
}
// Готовит каталоги только для зон заданного размещения: общих или локальных.
void prepare_zone_directories(const std::string& directory, const std::vector<OutputZone>& zones,
                              bool global) {
    create_output_directory(directory);
    for (const auto& z : zones)
        if (z.global == global)
            prepare_zone_directory(directory, z);
}
}
