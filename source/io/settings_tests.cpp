#include "settings.h"
#include "async_output/queue.h"
#include "../../tests/test_checks.h"
#include "settings_boundary.h"
#include "../bc/sem/options.h"
#include "fields.h"
#include "scheduled_output.h"
#ifdef AERO_TEST_OUTPUT_DEVICE
#include "../explicit/explicit.h"
#endif
#include "../initial/initial.h"
#include "../bc/periodic.h"
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <future>
#include <iostream>
#include <sstream>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {
using namespace aero;
using aero_test::require;
// Проверяет, что некорректный ввод завершается ожидаемой ошибкой.
template <class F> void rejects(F call, const std::string& fragment) {
    try {
        call();
    } catch (const std::exception& e) {
        require(std::string(e.what()).find(fragment) != std::string::npos, e.what());
        return;
    }
    throw std::runtime_error("expected error containing " + fragment);
}

// Удерживает первый кадр в обработке. Проверяет, что занятая им квота защищена
// и по числу кадров, и по байтам, даже когда очередь ожидающих заданий уже пуста.
void bounded_output(std::size_t frames, std::size_t bytes) {
    OutputQueue queue(frames, bytes);
    std::promise<void> started, release, preparing;
    auto gate = release.get_future();
    OutputSlot(&queue, 2, 1).write([&] { started.set_value(); gate.wait(); });
    started.get_future().wait();
    auto next = std::async(std::launch::async, [&] {
        preparing.set_value();
        return OutputSlot(&queue, 2, 1).background();
    });
    preparing.get_future().wait();
    const auto waiting = next.wait_for(std::chrono::milliseconds(30));
    release.set_value();
    require(next.get() && waiting == std::future_status::timeout, "active output counts toward the limit");
    const OutputSlot oversized(&queue, bytes/8+1, 1);
    require(!oversized.background(), "oversized output bypasses the empty queue");
    queue.flush();
    OutputSlot(&queue, 1, 1).write([] { throw std::runtime_error("writer failed"); });
    rejects([&] { queue.flush(); }, "writer failed");
    rejects([&] { OutputSlot slot(&queue, 1, 1); }, "writer failed");
}

// Временная постановка для проверки чтения и валидации настроек.
struct CaseFiles {
    // Каталог входов тестовой постановки.
    std::string dir;
    // Создаёт временный каталог и исходные файлы тестовой постановки.
    CaseFiles() {
        const auto stamp = std::chrono::high_resolution_clock::now().time_since_epoch().count();
        for (unsigned n = 0;; ++n) {
            dir = "build/settings-test-" + std::to_string(stamp) + "-" + std::to_string(n);
#ifdef _WIN32
            if (_mkdir(dir.c_str()) == 0)
                break;
#else
            if (mkdir(dir.c_str(), 0700) == 0)
                break;
#endif
            require(errno == EEXIST, "cannot create test directory");
        }
    }
    // Удаляет временные файлы и каталоги, созданные объектом.
    ~CaseFiles() {
        for (const char* name :
             {"main.txt", "bc.txt", "inlet.dat", "init.txt", "cuda.txt", "gpu.txt", "gas.txt", "scheme.txt", "implicit.txt", "linear.txt", "turbulence.txt", "test.fields", "output.txt",
              "p_000001.plt", "p_000001.vtk", "latest.fields", "latest.plt", "latest.vtk", "p_000001.fields", "p_000002.fields", "p_000003.fields"})
            std::remove((dir + "/" + name).c_str());
#ifdef _WIN32
        _rmdir(dir.c_str());
#else
        rmdir(dir.c_str());
#endif
    }
    // Записывает исходный файл тестовой постановки.
    void write(const std::string& name, const std::string& content) const {
        std::ofstream out((dir + "/" + name).c_str(), std::ios::binary);
        out << content;
        out.close();
        require(bool(out), "cannot write " + name);
    }
    // Читает подготовленную тестовую постановку и возвращает разобранные настройки.
    RunSettings load() const { return read_run_settings({dir, "./results"}); }
};

// Проверяет разбор аргументов запуска и переопределений настроек.
void arguments() {
    const char* args[] = {"aero", "--output=out dir", "--input=./params"};
    const auto dirs = parse_run_arguments(3, args);
    require(dirs.input == "./params" && dirs.output == "out dir", "CLI directories");
    rejects([&] { parse_run_arguments(2, args); }, "--input");
    args[2] = "--output=x";
    rejects([&] { parse_run_arguments(3, args); }, "duplicate");
    args[2] = "--input=";
    rejects([&] { parse_run_arguments(3, args); }, "directory");
    args[2] = "--wrong=1";
    rejects([&] { parse_run_arguments(3, args); }, "unknown argument");
    const char* edit[] = {"aero", "--interactive", "--input=in", "--output=out", "--interactive"};
    require(parse_run_arguments(4, edit).interactive, "interactive flag");
    rejects([&] { parse_run_arguments(5, edit); }, "duplicate --interactive");
    const char* automatic[] = {"aero", "--recover", "--input=in", "--output=out"};
    const auto selected = parse_run_arguments(4, automatic);
    require(selected.recover && selected.recovery_slot == -1, "automatic recovery");
    const char* restart[] = {"aero", "--input=in", "--output=out", "--recover", "0"};
    require(parse_run_arguments(5, restart).recovery_slot == 0, "recovery slot 0");
    restart[3] = "--recover=1";
    require(parse_run_arguments(4, restart).recovery_slot == 1, "recovery slot 1");
    restart[4] = "--recover";
    rejects([&] { parse_run_arguments(5, restart); }, "duplicate --recover");
    for (const char* bad : {"--recover=", "--recover=2", "--recover=-1"}) {
        restart[3] = bad;
        rejects([&] { parse_run_arguments(4, restart); }, "expects 0 or 1");
    }
    restart[3] = "--recover";
    restart[4] = "2";
    rejects([&] { parse_run_arguments(5, restart); }, "expects 0 or 1");
}

// Загружаем поставляемые с проектом шаблоны тем же путём, которым пользуется солвер.
void templates_case() {
    // Берём сетку с периодикой x и четырьмя метками, входящую в штатный комплект QA.
    const char* args[] = {"aero", "--input=templates", "--output=./results", "main:mesh=../qa/cases/momentum_2d/grid.mesh"};
    const auto run = read_run_settings(parse_run_arguments(4, args));
    require(run.output_zones.size() == 2 && run.output_zones[0].every_steps == 100 &&
                run.output_zones[1].every_time == 0.05 && run.output_zones[1].numbered(),
            "template output zones");
    require(!run.use_cuda && run.devices.empty() && run.reconstruction == "ebr3" &&
                run.euler_solver == "roe" && run.time_scheme == "ssprk3" && run.cfl == 0.5 &&
                run.final_time == 2 && run.omp_threads == 8 && run.report_every == 100,
            "template settings");
    const Mesh mesh = Mesh::read(run.mesh_path);
    const auto boundary = read_case_boundaries(run.boundary_path, mesh.data());
    require(boundary.periodic_pairs.size() == 1, "template seam count");
    require(boundary.patches.free_rules.size() == 1, "only the free patch owns flow rules");
    for (std::size_t i = 0; i < mesh.data().patch_names.size(); ++i) {
        const std::string& name = mesh.data().patch_names[i];
        const auto& patch = boundary.patches.by_patch.at(i);
        const auto* rules = patch.rules(boundary.patches.free_rules.data());
        if (name == "ymin")
            require(patch.type() == BoundaryType::Wall && !rules, "template wall");
        else if (name == "ymax")
            require(patch.type() == BoundaryType::Free && rules && rules->superin.use_initial &&
                        rules->inflow.source == BoundarySource::Current &&
                        rules->inflow.mode == BoundaryMode::Pressure &&
                        rules->outflow.source == BoundarySource::Current &&
                        rules->outflow.mode == BoundaryMode::NormalVelocity,
                    "template free");
        else
            require(patch.type() == BoundaryType::Periodic && !rules, "template periodic");
    }
    PeriodicDomain domain(mesh, boundary.periodic_pairs);
    const auto grid = domain.view();
    require(run.gamma == 1.4 && run.reconstruction_variables == "characteristic",
            "gas and reconstruction variables");
    const auto initial = read_initial_file(mesh, run.gamma, run.initial_path, &grid);
    require(grid.node_count < mesh.view().node_count && initial.size() == grid.node_count * 4 &&
                initial[0] == 1 && std::abs(initial[1] - 0.3) < 1e-12,
            "template initial state");
}

// Проверяет настройки полей, имён и расписаний зон вывода.
void output_zones(const CaseFiles& files) {
    const std::string latest =
        "[latest]\nfile=latest.fields\nevery_steps=2\nvariables=E, ux, rho, uy\nformat=text\n";
    const std::string series =
        "[history]\nfile=p.fields\nevery_time=0.1\nmulti=1\nvariables=p\nformat=lzma\n";
    const auto path = files.dir + "/output.txt";
    require(read_output_zones(path).empty(), "absent output.txt");
    // Написание пути к поверхности не меняет режим по умолчанию или имя файла.
    const std::string panel = "[panel]\nfile=panel.fields\nevery_steps=1\nvariables=p\n";
    for (const std::string geometry : {"surface=wall.mesh\n", "submesh=cut.submesh\n"}) {
        for (const std::string mode : {"", "multi=0", "multi=1", "multi=2"}) {
            files.write("output.txt", panel + geometry + mode);
            const auto zone = read_output_zones(path).at(0);
            require(zone.numbered() == (mode == "multi=1") && zone.appends_history() == (mode == "multi=2"),
                    "surface file mode: " + geometry + mode);
            require(output_filename(zone, 7) == (zone.numbered() ? "panel_000007.fields" : "panel.fields"),
                    "surface file name: " + geometry + mode);
        }
    }
    const std::string history_zone = panel + "surface=wall.mesh\nmulti=2\n";
    // Проверяем конфликты пути истории с обычным снимком и с одним из имён серии.
    const std::string same_path = "[other]\nfile=panel.fields\nevery_steps=1\nvariables=p\n";
    const std::string numbered_path = "[other]\nfile=p_000003.fields\nsurface=wall.mesh\nmulti=2\nevery_steps=1\nvariables=p\n";
    for (const auto& invalid : std::vector<std::string>{
             panel + "multi=2", panel + "surface=wall.mesh\nmulti=3", latest + "zip=2", latest + "zip=yes",
             panel + "zip=zstd", panel + "submesh=cut.submesh\nmulti=1\nformat=zstd",
             history_zone + "format=lzma\nzip=zstd", history_zone + "zip=lzma\nformat=zstd",
             history_zone + "zip=zstd\nformat=text", history_zone + "format=zstd\nvisualization=vtk",
             history_zone + "format=text", history_zone + "visualization=vtk",
             history_zone + same_path, same_path + history_zone, series + numbered_path, numbered_path + series,
             latest + "zone=avg", latest + "zone=bad", latest + "int=1", latest + "every_steps=3", latest + "multi=2", latest + latest,
             latest + "visualization=", latest + "visualization=vtk, vtk", latest + "visualization=unknown",
             latest + "visualization=vtk,",
             latest + "tmin=-1", latest + "tmin=2\ntmax=1", latest + "tmax=nan",
             latest + "location=cell", latest + "surface=wall.mesh\nlocation=face",
             latest + "surface=wall.mesh\nsubmesh=cut.submesh", latest + "append=1",
             series + "surface=slice.mesh\nappend=1",
             series + "visualization=vtk\n[alias]\nfile=p_000003.vtk\nevery_steps=1\nvariables=E",
             latest + "oops=0", "file=f", "[s]\nvariables=p\nevery_steps=1",
             "[s]\nfile=x\nevery_steps=0\nvariables=p", "[s]\nfile=x\nevery_time=nan\nvariables=p",
             "[s]\nfile=x\nevery_steps=-1\nvariables=p", "[s]\nfile=x\nevery_steps=2\nvariables=p,p",
             "[s]\nfile=x\nevery_steps=2\nvariables=q", "[s]\nfile=../x\nevery_steps=2\nvariables=p",
             "[s]\nfile=x\nevery_steps=1\nvariables=p\nlayout=other",
             "[s]\nfile=x\nevery_steps=1\nvariables=p\nlayout=global\nformat=lzma",
             "[s]\nfile=recovery-1.bin\nevery_steps=1\nvariables=p\nlayout=global",
             series + "[alias]\nfile=p_000003.fields\nevery_steps=2\nvariables=E"}) {
        files.write("output.txt", invalid);
        rejects([&] { read_output_zones(path); }, "output.txt");
    }
    files.write("output.txt", latest + "zip=1\n" + history_zone + "zip=0\n");
    const auto zipped = read_output_zones(path);
    require(zipped[0].zip && !zipped[1].zip, "per-zone zip");
    const auto check_history = [&](const std::string& options, FieldFormat format, bool queued) {
        files.write("output.txt", history_zone + options);
        const auto zone = read_output_zones(path).at(0);
        require(zone.history_format() == format && zone.zip == queued, "history encoding: " + options);
    };
    check_history("zip=0", FieldFormat::Binary, false);
    check_history("zip=1", FieldFormat::Lzma, true);
    check_history("zip=LZMA", FieldFormat::Lzma, true);
    check_history("format=lzma\nzip=0", FieldFormat::Lzma, false);
    check_history("zip=zstd\nformat=binary", FieldFormat::Zstd, true);
    check_history("format=zstd", FieldFormat::Zstd, false);
    check_history("format=zstd\nzip=0", FieldFormat::Zstd, false);
    check_history("format=zstd\nzip=1", FieldFormat::Zstd, true);
    check_history("format=Zstd\nzip=ZSTD", FieldFormat::Zstd, true);
    files.write("output.txt", latest + "visualization=tecplot, vtk\n" + series + "every_steps=2\n");
    const auto zones = files.load().output_zones;
    require(!zones[0].zip && !zones[1].zip, "zip defaults to zero");
    require(output_filename(zones[1], 1000000) == "p_1000000.fields", "wide step number");
    const auto mesh = Mesh::read("qa/cases/momentum_2d/grid.mesh");
    const auto bounds = read_case_boundaries("templates/bc.txt", mesh.data());
    PeriodicDomain domain(mesh, bounds.periodic_pairs);
    const auto grid = domain.view();
    std::vector<MeshIndex> map(grid.node_dof, grid.node_dof + grid.original_node_count);
    ScheduledOutput writer(zones, files.dir, mesh, 1.4, map);
    std::vector<double> state;
    for (MeshIndex i = 0; i < grid.node_count; ++i) {
        const double rho = 1 + static_cast<double>(i);
        state.insert(state.end(), {rho, 2 * rho, -rho, 2.5 * rho + 5});
    }
    require(!writer.due(0, 0) && !writer.due(1, 0.09) && writer.limit_dt(0, 1) == 0.1, "initial deadline");
    rejects([&] { writer.due(1, 0.11); }, "missed");
    writer.write(1, 0.1, state);
    const auto first = FieldSnapshot::read(files.dir + "/p_000001.fields");
    first.check_mesh(mesh);
    require(first.step == 1 && first.time == 0.1 && first.fields.size() == 1 && first.fields[0].name == "p" &&
                std::abs(first.fields[0].values[0] - 2) < 1e-12,
            "first pressure snapshot");
    // Проверяем, что существующая история сохранилась: результат первой зоны уже опубликован.
    files.write("p_000002.fields", "existing");
    rejects([&] { writer.write(2, 0.2, state); }, "publish");
    require(std::remove((files.dir + "/p_000002.fields").c_str()) == 0, "release conflicting file");
    auto changed = state;
    changed[3] += 1;
    writer.write(2, 0.2, changed);
    // Два представления возникают только у первой зоны, вместе с её штатным снимком.
    std::ifstream plt(files.dir + "/latest.plt", std::ios::binary), vtk(files.dir + "/latest.vtk", std::ios::binary);
    std::string signature(8, '\0'), header;
    plt.read(&signature[0], 8);
    std::getline(vtk, header);
    require(signature == "#!TDV112" && header == "# vtk DataFile Version 4.2", "scheduled visualization files");
    plt.close();
    vtk.close();
    const auto current = FieldSnapshot::read(files.dir + "/latest.fields");
    current.check_mesh(mesh);
    require(current.step == 2 && current.fields.size() == 4 && current.fields[0].name == "E" &&
                current.fields[1].name == "ux" && current.fields[2].name == "rho" &&
                current.fields[3].name == "uy",
            "simultaneous zones and variable order");
    for (std::size_t i = 0; i < map.size(); ++i)
        require(current.fields[2].values[i] == state[4 * map[i]] &&
                    current.fields[0].values[i] == state[4 * map[i] + 3] &&
                    std::abs(current.fields[1].values[i] - 2) < 1e-14 &&
                    std::abs(current.fields[3].values[i] + 1) < 1e-14,
                "periodic node field at " + std::to_string(i));
    writer.write(3, 0.3, changed);
    require(!writer.due(3, 0.3) && writer.due(4, 0.31), "accepted step schedule");
    writer.write(4, 0.31, changed);
    require(FieldSnapshot::read(files.dir + "/latest.fields").step == 4 &&
                FieldSnapshot::read(files.dir + "/p_000001.fields").step == 1,
            "overwrite and history");
    require(FieldSnapshot::read(files.dir + "/p_000003.fields").time == 0.3, "rounded deadline");
    auto clock = zones.front();
    clock.every_steps = 0;
    clock.every_time = 0.3;
    auto fast = zones.back();
    fast.multi = OutputFileMode::Replace;
    fast.file = "p_000001.fields";
    ScheduledOutput clocks({clock, fast}, files.dir, mesh, 1.4, map);
    require(clocks.limit_dt(0, 0.7) == 0.1, "nearest of two time clocks");
    clocks.write(1, 0.1, state);
    clocks.write(2, 0.2, state);
    const double accepted = 0.2 + clocks.limit_dt(0.2, 0.7);
    clocks.write(3, accepted, state);
    require(FieldSnapshot::read(files.dir + "/latest.fields").time == accepted &&
                FieldSnapshot::read(files.dir + "/p_000001.fields").time == accepted &&
                clocks.limit_dt(accepted, 0.01) == 0.01,
            "coincident physical deadlines");
    // Коллизия второго представления в серии не должна оставлять первый файл
    // и препятствовать повтору записи того же шага после устранения причины.
    auto history = zones[1];
    history.tecplot = history.vtk = true;
    ScheduledOutput retry({history}, files.dir, mesh, 1.4, map);
    files.write("p_000001.vtk", "existing");
    rejects([&] { retry.write(1, 0.1, state); }, "publish");
    require(!std::ifstream(files.dir + "/p_000001.plt"), "rolled back partial history");
    std::remove((files.dir + "/p_000001.vtk").c_str());
    std::remove((files.dir + "/p_000001.fields").c_str());
    retry.write(1, 0.1, state);
    require(bool(std::ifstream(files.dir + "/p_000001.plt")) && bool(std::ifstream(files.dir + "/p_000001.vtk")),
            "retried visualization history");

    auto invalid_zone = zones[1];
    invalid_zone.variables = {"uz"};
    rejects([&] { ScheduledOutput bad({invalid_zone}, files.dir, mesh, 1.4); }, "dimension");
    for (unsigned d : {1u, 3u}) {
        const auto other = Mesh::read(d == 1 ? "qa/cases/pulse_1d/grid.mesh" : "qa/cases/wave_3d/grid.mesh");
        auto zone = zones.front();
        zone.variables = {d == 1 ? "ux" : "uz", "p"};
        zone.format = FieldFormat::Binary;
        ScheduledOutput plain({zone}, files.dir, other, 1.4);
        std::vector<double> q;
        for (MeshIndex i = 0; i < other.view().node_count; ++i) {
            q.push_back(2);
            for (unsigned j = 1; j <= d; ++j)
                q.push_back(2.0 * j);
            q.push_back(d == 1 ? 6 : 19);
        }
        plain.write(2, 0.09, q);
        const auto saved = FieldSnapshot::read(files.dir + "/latest.fields");
        saved.check_mesh(other);
        require(saved.fields[0].values.back() == d && std::abs(saved.fields[1].values.back() - 2) < 1e-12,
                "plain mesh output");
#ifdef AERO_TEST_OUTPUT_DEVICE
        const int devices = ExplicitIntegrator::cuda_device_count();
        require(devices > 0, "CUDA output test requires a device");
        std::vector<double> volumes(q.size() / (d + 2), 1.0);
        for (int device = 0; device < devices; ++device) {
            ExplicitIntegrator solver(volumes.size(), d + 2, volumes.data(), q.data(), ExplicitBackend::Cuda,
                                      device);
            ScheduledOutput gpu_writer({zone}, files.dir, other, 1.4);
            if (gpu_writer.due(2, 0.09))
                gpu_writer.write(2, 0.09, solver.state());
            const auto gpu = FieldSnapshot::read(files.dir + "/latest.fields");
            gpu.check_mesh(other);
            require(gpu.fields[0].values == saved.fields[0].values &&
                        gpu.fields[1].values == saved.fields[1].values,
                    "output using the CUDA integrator snapshot");
        }
        std::cout << "Verified " << d << "D disk output on " << devices << " CUDA devices.\n";
#endif
    }
}

// Оба закона используют одни опорные величины. Для Сазерленда проверяем и
// дополнительную константу, включая ноль — предел, совпадающий с законом normal.
#ifdef AERO_HAS_VISCOSITY
// Проверяет чтение и валидацию параметров вязкости.
void viscosity_settings(const CaseFiles& files) {
    files.write("main.txt", "mesh=grid.mesh\nreconstruction=first_order\nreconstruction_variables=characteristic\n"
                            "time_scheme=euler\ncfl=.5\neuler_solver=roe\nfinal_time=0\nbackend=cpu");
    const std::string gas = "gamma=1.4\n";
    const std::string reference = gas + "mach=0.5\nreynolds=1e6\nprandtl=0.72\nt_amb=273.15\n";
    files.write("gas.txt", gas);
    require(files.load().viscosity.law == "off", "default inviscid case");

    RunDirectories dirs(files.dir, "./results");
    dirs.overrides["main"]["viscosity"] = "NORMAL";
    for (const char* key : {"mach", "reynolds", "prandtl", "t_amb"}) {
        auto incomplete = reference;
        const auto start = incomplete.find(key);
        incomplete.erase(start, incomplete.find('\n', start) + 1 - start);
        files.write("gas.txt", incomplete);
        rejects([&] { read_run_settings(dirs); }, std::string("missing ") + key);
    }
    files.write("gas.txt", reference);
    const auto normal = read_run_settings(dirs).viscosity;
    require(normal.law == "normal" && normal.reynolds == 1e6 && normal.prandtl == 0.72 &&
            normal.t_amb == 273.15, "normal viscosity parameters");

    dirs.overrides["main"]["viscosity"] = "sutherland";
    rejects([&] { read_run_settings(dirs); }, "missing sutherland_s");
    files.write("gas.txt", reference + "sutherland_s=110.4");
    require(read_run_settings(dirs).viscosity.sutherland_s == 110.4, "Sutherland temperature");
    dirs.overrides["gas"]["sutherland_s"] = "0";
    require(read_run_settings(dirs).viscosity.sutherland_s == 0., "zero Sutherland temperature");
    for (const auto& invalid : RunDirectories::Parameters{{"reynolds","-1"}, {"prandtl","0"},
                                                        {"t_amb","nan"}, {"sutherland_s","-1"}}) {
        dirs.overrides["gas"] = {invalid};
        rejects([&] { read_run_settings(dirs); }, invalid.first);
    }
    dirs.overrides.clear();
    dirs.overrides["main"]["viscosity"] = "normal";
    require(read_run_settings(dirs).input_warnings.empty(), "shared gas file for both laws");
    dirs.overrides["main"]["viscosity"] = "unknown";
    rejects([&] { read_run_settings(dirs); }, "viscosity");
}

#endif
#ifdef AERO_HAS_TURBULENCE
// Проверяет чтение и согласованность параметров турбулентности.
void turbulence_settings(const CaseFiles& files) {
    files.write("main.txt","mesh=grid.mesh\nreconstruction=first_order\nreconstruction_variables=characteristic\n"
                           "backend=cpu\ntime_scheme=euler\ncfl=.5\neuler_solver=lf\nfinal_time=0\nviscosity=normal");
    files.write("gas.txt","gamma=1.4\nmach=.5\nreynolds=1000\nprandtl=.72\nt_amb=300");
    require(!files.load().turbulence.enabled,"turbulence defaults to Off");
    RunDirectories dirs(files.dir, "./results");
    dirs.overrides["main"]["Turbulence"]="On";
    rejects([&]{read_run_settings(dirs);},"turbulence.txt");
    files.write("turbulence.txt","model=RANS\nrans_eq=SA");
    rejects([&]{read_run_settings(dirs);},"nut_nu_amb");
    files.write("turbulence.txt","model=RANS\nrans_eq=SA\nnut_nu_amb=.21\n");
    const auto sa=read_run_settings(dirs).turbulence;
    require(sa.enabled && !sa.high_order && sa.prandtl==.9 && sa.nut_nu_amb==.21,"SA parameters");
    for(const auto& wrong:RunDirectories::Parameters{{"model","invalid"},{"rans_eq","SST"},{"nut_nu_amb","nan"},{"pr_t","0"},{"sa_high_order","yes"}}) {
        dirs.overrides["turbulence"]={wrong};
        rejects([&]{read_run_settings(dirs);},wrong.first);
    }
    dirs.overrides.erase("turbulence");
    files.write("turbulence.txt","model=LES\nles_eq=Sigma\nsubgridscale=SLA\n");
    const auto les=read_run_settings(dirs).turbulence;
    require(!les.uses_sa() && les.les.scale==turbulence::Scale::Sla && les.les.f_kh_lim==.1 &&
            les.les.switch_on_vtm && les.les.c_sigma==1.35,"LES defaults");
    for (const auto& wrong : RunDirectories::Parameters{{"F_KH_lim","1.1"},{"c_sigma","0"},
             {"subgridscale","invalid"},{"switch_on_vtm","1"},{"les_eq","invalid"}}) {
        dirs.overrides["turbulence"]={wrong};
        rejects([&]{read_run_settings(dirs);},wrong.first);
    }
    dirs.overrides.erase("turbulence");
    files.write("turbulence.txt","model=DDES\nrans_eq=SA\nnut_nu_amb=.21\nsubgridscale=vol\n");
    const auto ddes=read_run_settings(dirs).turbulence;
    require(ddes.uses_sa() && ddes.ddes && !ddes.uses_sigma() && ddes.c_des==.65,"DDES defaults");
    dirs.overrides["turbulence"]={{"sa_high_order","on"}};
    require(read_run_settings(dirs).turbulence.high_order,"DDES high-order convection");
    dirs.overrides["turbulence"]={{"c_des","0"}};
    rejects([&]{read_run_settings(dirs);},"c_des");
    dirs.overrides["main"]["Turbulence"]="Off";
    require(!read_run_settings(dirs).turbulence.enabled,"Off ignores turbulence.txt");
}
#endif
// Проверяет общие настройки запуска и выбор CUDA-устройств.
void main_and_cuda(const CaseFiles& files) {
    const std::string head = "\xef\xbb\xbf# test\r\nmesh = \"path #1/grid.mesh\" # relative\n";
    files.write("gas.txt", "gamma=1.67");
    const std::string common =
        "time_scheme=euler\ncfl=2e-1\neuler_solver=lf\nfinal_time=0\nreconstruction_variables=flux\n";
    const std::string base = head + common + "reconstruction=weno5\n";
    auto rejected = base;
    rejected.replace(rejected.find("=flux"), 5, "=conservative");
    files.write("main.txt", rejected + "backend=cpu\n");
    rejects([&] { files.load(); }, "unknown value conservative");
    files.write("main.txt", base + "backend=cpu\n");
    const char* override_args[] = {"aero", "main:reconstruction_variables=conservative"};
    auto override_dirs = parse_run_arguments(2, override_args);
    override_dirs.input = files.dir;
    rejects([&] { read_run_settings(override_dirs); }, "unknown value conservative");
    require(!files.load().background.active(), "old cases default to Euler");
    files.write("main.txt", base + "backend=cpu\nEquations=Linear\n");
    rejects([&] { files.load(); }, "linear.txt");
    files.write("linear.txt", "rho0=2\np0=3\nux0=-.7\nuy0=0\n");
    const auto linear = files.load();
    require(linear.background.active() && linear.background_velocities == 2 &&
            linear.background.velocity[0] == -.7 && linear.background.sound == std::sqrt(1.67*1.5),
            "signed mean velocity and sound speed");
    for (const char* bad : {"rho0=0\np0=3\nux0=0", "rho0=1\np0=-.1\nux0=0",
                            "rho0=1\np0=3\nux0=nan", "rho0=1\nux0=0"}) {
        files.write("linear.txt", bad);
        rejects([&] { files.load(); }, "linear.txt");
    }
    const std::string implicit_main = head + common.substr(common.find('\n') + 1)
                                      + "time_scheme=BDF1\nbackend=cpu\nreconstruction=first_order\n";
    files.write("main.txt", implicit_main);
    rejects([&] { files.load(); }, "implicit.txt");
    std::ifstream controls("templates/implicit.txt");
    std::ostringstream content;
    content << controls.rdbuf();
    files.write("implicit.txt", content.str());
    const char* args[] = {"aero", "implicit.txt:newton_tol=2e-7", "implicit:newton_max_iter=9"};
    auto directories = parse_run_arguments(3, args);
    directories.input = files.dir;
    const auto bdf = read_run_settings(directories);
    require(bdf.implicit_settings.linear_max_iterations == 200, "default BiCGSTAB limit");
    require(bdf.implicit_settings.sa_max_corrections == 1, "SA correction limit in the template");
    files.write("implicit.txt", content.str() + "\nsolver_max_iter=17\n");
    require(read_run_settings(directories).implicit_settings.linear_max_iterations == 17, "custom BiCGSTAB limit");
    require(!bdf.implicit_settings.simplified_jacobian, "full LF derivative is the default");
    require(!bdf.implicit_settings.compact_jacobian, "full viscous stencil is the default");
    require(!bdf.implicit_settings.damp_correction,"gas correction filter defaults to off");
    directories.overrides["implicit"]["solver_damp_correction"]="on";
    require(read_run_settings(directories).implicit_settings.damp_correction,"gas correction filter enabled");
    directories.overrides["implicit"].erase("solver_damp_correction");
    require(!bdf.implicit_settings.without_predictor, "Newton predictor is enabled by default");
    directories.overrides["implicit"]["newton_without_predictor"] = "on";
    require(read_run_settings(directories).implicit_settings.without_predictor, "disable every Newton predictor");
    directories.overrides["implicit"].erase("newton_without_predictor");
    directories.overrides["implicit"]["compact_jacobian"] = "on";
    require(read_run_settings(directories).implicit_settings.compact_jacobian, "compact viscous stencil");
    directories.overrides["implicit"]["simplified_jacobian"] = "on";
    require(read_run_settings(directories).implicit_settings.simplified_jacobian, "simplified LF derivative");
    require(bdf.uses_implicit_time() && bdf.implicit_settings.newton_relative == 2e-7 &&
            bdf.implicit_settings.max_iterations == 9 && bdf.implicit_settings.linear_relative == 1e-8,
            "BDF1 settings and overrides");
    directories.overrides["main"]["time_scheme"]="BDF2";
    directories.overrides["implicit"]["sa_max_corrections"] = "3";
    directories.overrides["implicit"]["jacobian_flux"]="Roe";
    directories.overrides["implicit"]["preconditioner"]="CSGS";
    const auto second=read_run_settings(directories).implicit_settings;
    require(second.sa_max_corrections == 3 && second.max_iterations == 9, "independent SA and outer Newton limits");
    directories.overrides["implicit"].erase("sa_max_corrections");
    require(second.second_order && second.roe && second.csgs && second.simplified_jacobian,"BDF2 controls");
    directories.overrides["implicit"]["steady_multigrid"] = "on";
    rejects([&] { read_run_settings(directories); }, "requires time_scheme=steady");
    directories.overrides["implicit"].erase("steady_multigrid");
    directories.overrides["implicit"]["local_time_step"] = "on";
    rejects([&] { read_run_settings(directories); }, "local_time_step");
    directories.overrides["implicit"]["local_time_step"] = "auto";
    rejects([&] { read_run_settings(directories); }, "local_time_step");
    directories.overrides["implicit"]["local_time_step"] = "on";
    directories.overrides["main"]["time_scheme"] = "steady";
    require(read_run_settings(directories).local_time_step == LocalStepMode::On, "local time stepping in steady");
    require(read_run_settings(directories).local_time_step_max_ratio == 0., "template disables the global step limit");
    files.write("implicit.txt", "# Use defaults for local step limits.\nsolver=BiCGSTAB\njacobian_flux=LF\npreconditioner=BJ\nsolver_tol=1e-8\nnewton_tol=1e-6\nnewton_max_iter=20\n");
    require(read_run_settings(directories).local_time_step_max_ratio == 0., "omitted global step limit");
    const auto steady_defaults = read_run_settings(directories);
    require(steady_defaults.implicit_settings.sa_max_corrections == 1, "SA correction limit for old input files");
    const auto& step_defaults = steady_defaults.adaptive_step;
    require(step_defaults.density==.01 && step_defaults.pressure==.01 && step_defaults.velocity==.01 &&
            step_defaults.sa==.05 && step_defaults.min_factor==.5 && step_defaults.max_factor==1.25, "omitted auto step targets");
    files.write("implicit.txt", content.str());
    require(read_run_settings(directories).local_time_step_neighbor_ratio == 0., "edge step limit is optional");
    directories.overrides["implicit"]["local_time_step_neighbor_ratio"] = "2.5";
    require(read_run_settings(directories).local_time_step_neighbor_ratio == 2.5, "edge step limit");
    directories.overrides["implicit"].erase("local_time_step_neighbor_ratio");
    directories.overrides["implicit"]["local_time_step"] = "auto";
    require(read_run_settings(directories).local_time_step == LocalStepMode::Auto, "adaptive steady step");
    const auto default_feedback = read_run_settings(directories);
    auto& options = directories.overrides["implicit"];
    options["local_time_step_density_change"]="0.02"; options["local_time_step_pressure_change"]="0.03";
    options["local_time_step_velocity_change"]="0.04"; options["local_time_step_sa_change"]="0.1";
    options["local_time_step_min_factor"]="0.25"; options["local_time_step_max_factor"]="2";
    const auto custom = read_run_settings(directories).adaptive_step;
    require(custom.density==.02 && custom.pressure==.03 && custom.velocity==.04 &&
            custom.sa==.1 && custom.min_factor==.25 && custom.max_factor==2., "read auto step targets");
    require(default_feedback.local_time_step_residual_limit == ResidualLimit::Off && default_feedback.local_time_step_probe_node == ~std::uint64_t(0),
            "residual limit and probe are optional");
    directories.overrides["implicit"]["local_time_step_residual_limit"] = "on";
    directories.overrides["implicit"]["local_time_step_probe_node"] = "0";
    const auto observed = read_run_settings(directories);
    require(observed.local_time_step_residual_limit == ResidualLimit::Node && observed.local_time_step_probe_node == 0,
            "enabled residual limit and probe at first node");
    directories.overrides["implicit"]["local_time_step_residual_limit"] = "stencil";
    require(read_run_settings(directories).local_time_step_residual_limit == ResidualLimit::Stencil,
            "growth measured at stencil nodes");
    directories.overrides["implicit"]["local_time_step_residual_limit"] = "WORK";
    require(read_run_settings(directories).local_time_step_residual_limit == ResidualLimit::Work &&
            std::string(residual_limit_name(ResidualLimit::Work)) == "work", "global step range by linear work");
    directories.overrides["implicit"]["local_time_step_residual_limit"] = "CFL";
    require(read_run_settings(directories).local_time_step_residual_limit == ResidualLimit::Cfl &&
            std::string(residual_limit_name(ResidualLimit::Cfl)) == "cfl", "global step range with CFL scaling");
    directories.overrides["implicit"].erase("local_time_step_residual_limit");
    directories.overrides["implicit"].erase("local_time_step_probe_node");
    auto& ratio = directories.overrides["implicit"]["local_time_step_max_ratio"];
    ratio = "1";
    require(read_run_settings(directories).local_time_step_max_ratio == 1., "uniform local steps");
    ratio = "2.5";
    require(read_run_settings(directories).local_time_step_max_ratio == 2.5, "fractional local step ratio");
    ratio = "off";
    require(read_run_settings(directories).local_time_step_max_ratio == 0., "unrestricted local steps");
    directories.overrides["implicit"].erase("local_time_step_max_ratio");
    directories.overrides["implicit"].erase("local_time_step");
    directories.overrides["implicit"]["jacobian_update_every"] = "3";
    auto steady = read_run_settings(directories);
    require(steady.implicit_settings.simplified_newton(), "legacy positive interval enables simplified Newton");
    auto& newton_mode = directories.overrides["implicit"]["simplified_newton"];
    newton_mode = "off";
    require(read_run_settings(directories).implicit_settings.jacobian_update_every == 0, "explicit full Newton");
    newton_mode = "on";
    require(read_run_settings(directories).implicit_settings.jacobian_update_every == 3, "keep multistep Jacobian reuse");
    directories.overrides["implicit"]["jacobian_update_every"] = "0";
    require(read_run_settings(directories).implicit_settings.jacobian_update_every == 1, "one assembly in simplified Newton");
    directories.overrides["implicit"].erase("simplified_newton");
    require(steady.steady() && steady.uses_implicit_time() && !steady.implicit_settings.second_order &&
            steady.local_time_step == LocalStepMode::Off && !steady.steady_absolute && steady.steady_tol == 1.e-6 && steady.steady_max_steps == 10000 &&
            steady.implicit_settings.jacobian_update_every == 3, "steady default controls");
    directories.overrides["implicit"]["steady_criterion"] = "absolute";
    require(!steady.implicit_settings.steady_multigrid,"steady multigrid defaults to off");
    directories.overrides["implicit"]["steady_multigrid"] = "on";
#ifdef AERO_HAS_MULTIGRID
    require(read_run_settings(directories).implicit_settings.steady_multigrid,"enable steady multigrid");
#else
    rejects([&]{read_run_settings(directories);},"no source/multigrid");
#endif
    directories.overrides["implicit"].erase("steady_multigrid");
    directories.overrides["implicit"]["steady_multigrid"] = "sometimes";
    rejects([&]{read_run_settings(directories);},"steady_multigrid");
    directories.overrides["implicit"].erase("steady_multigrid");
    directories.overrides["implicit"]["steady_tol"] = "10";
    require(read_run_settings(directories).steady_tol == 10., "absolute steady tolerance has physical units");
    directories.overrides["implicit"].erase("steady_criterion");
    directories.overrides["implicit"].erase("steady_tol");
    for (const auto& bad : std::vector<std::pair<std::string, std::string>>{
         {"local_time_step","adaptive"}, {"local_time_step_residual_limit","maybe"}, {"local_time_step_probe_node","-1"}, {"local_time_step_max_ratio","0.9"}, {"local_time_step_max_ratio","nan"},
         {"local_time_step_density_change","0"}, {"local_time_step_pressure_change","nan"},
         {"local_time_step_velocity_change","-0.1"}, {"local_time_step_sa_change","inf"},
         {"local_time_step_min_factor","1.1"}, {"local_time_step_max_factor","0.9"},
         {"local_time_step_neighbor_ratio","0.75"}, {"local_time_step_neighbor_ratio","inf"}, {"steady_criterion","unknown"}, {"steady_tol","1"}, {"steady_max_steps","0"},
         {"predictor_history_order","7"}, {"newton_without_predictor","maybe"}, {"solver_damp_correction","maybe"}, {"jacobian_update_every","-2"}, {"simplified_newton","maybe"}, {"simplified_jacobian","maybe"}, {"compact_jacobian","maybe"}, {"solver","gmres"}, {"jacobian_flux","unknown"}, {"preconditioner","unknown"},
         {"sa_max_corrections","0"}, {"sa_max_corrections","-1"}, {"sa_max_corrections","1.5"},
         {"solver_max_iter","0"}, {"solver_max_iter","2.5"}, {"solver_max_iter","-1"}, {"solver_tol","0"}, {"newton_tol","1"}, {"newton_max_iter","0"}, {"newton_max_iter","2.5"}}) {
        directories.overrides["implicit"][bad.first] = bad.second;
        rejects([&] { read_run_settings(directories); }, bad.first);
        directories.overrides["implicit"].erase(bad.first);
    }
    files.write("implicit.txt", "invalid file ignored for explicit schemes");
    for (const char* scheme : {"first_order", "ebr3", "ebr5", "weno3", "weno5", "mp5", "MPWENO5"}) {
        files.write("main.txt", head + common + "backend=cpu\nreconstruction=" + scheme);
        const auto run = files.load();
        require(run.reconstruction == scheme && run.euler_solver == "lf" && run.time_scheme == "euler" &&
                    run.cfl == 0.2 && run.final_time == 0 && run.devices.empty() &&
                    run.mesh_path == files.dir + "/path #1/grid.mesh",
                "CPU main.txt");
    }
    require(files.load().mpweno_ad_corr && files.load().mp6_hybrid == 0, "optional scheme defaults");
    files.write("scheme.txt", "mpweno_ad_corr=off\nmp6_hybrid=0.4");
    require(!files.load().mpweno_ad_corr && files.load().mp6_hybrid == .4, "MP options");
    for (const char* bad : {"mpweno_ad_corr=2", "mp6_hybrid=-0.1", "mp6_hybrid=1.1"}) {
        files.write("scheme.txt",bad);
        rejects([&] { files.load(); }, "scheme.txt");
    }
    files.write("scheme.txt", "mpweno_ad_corr=on\nmp6_hybrid=1");
    files.write("main.txt", base + "backend=cuda");
    rejects([&] { files.load(); }, "cuda.txt");
    files.write("cuda.txt", "devices = 2, 0, 1");
    require(files.load().devices == std::vector<int>({2, 0, 1}), "device order");
    for (const char* list : {"1,1", "-1", "1,", "0,,2", "1.0", "99999999999999", "0 1"}) {
        files.write("cuda.txt", std::string("devices = ") + list);
        rejects([&] { files.load(); }, "cuda.txt:1");
    }
    files.write("main.txt", base + "backend=cpu");
    require(files.load().devices.empty(), "CPU ignores invalid cuda.txt");
    files.write("main.txt", base + "backend=cpu\nother=x");
    require(files.load().input_warnings.size() == 1, "unknown parameter warning");
    files.write("main.txt", base + "backend=gpu");
    rejects([&] { files.load(); }, "gpu.txt");
    files.write("gpu.txt", "devices=1,0");
    require(files.load().devices == std::vector<int>({1, 0}), "portable GPU selection");
    files.write("main.txt", base + "backend=hip");
#ifdef AERO_WITH_HIP
    require(files.load().devices == std::vector<int>({1, 0}), "HIP device selection");
#else
    rejects([&] { files.load(); }, "requires a HIP build");
#endif
    for (const char* extra : { "backend=cpu\ncfl=0.5", "backend=unknown"}) {
        files.write("main.txt", base + extra);
        rejects([&] { files.load(); }, "main.txt");
    }
    files.write("main.txt", base);
    rejects([&] { files.load(); }, "missing backend");
    const std::string valid = base + "backend=cpu";
    files.write("main.txt",
                valid + "\nomp_threads=3\nreport_every=17\ntrace_ratio_min=.5\ntrace_ratio_max=1.5"
                        "\nzip_queue_frames=4\nzip_queue_mib=96");
    const auto configured = files.load();
    require(configured.omp_threads == 3 && configured.report_every == 17, "explicit report settings");
    require(configured.zip_queue_frames == 4 && configured.zip_queue_mib == 96, "configured queue limits");
    require(configured.trace_ratio_min == .5 && configured.trace_ratio_max == 1.5, "trace ratio bounds");
#ifdef _OPENMP
    require(omp_get_max_threads() == 3, "configured OpenMP runtime");
#endif
    for (const char* entry :
         {"zip_queue_frames=0", "zip_queue_mib=0", "zip_queue_mib=-1", "zip_queue_mib=18446744073709551615",
          "omp_threads=-1", "omp_threads=1.5", "omp_threads=2147483648", "report_every=2x",
          "report_every=-1", "report_every=18446744073709551616", "trace_ratio_min=-.1",
          "trace_ratio_min=1", "trace_ratio_max=1", "trace_ratio_max=nan"}) {
        files.write("main.txt", valid + "\n" + entry);
        rejects([&] { files.load(); }, std::string(entry).substr(0, std::string(entry).find('=')));
    }
    files.write("main.txt", valid);
    const auto defaults = files.load();
    require(defaults.trace_ratio_min == 0 && defaults.trace_ratio_max == 1e16, "default trace ratio bounds");
    require(defaults.gamma == 1.67 && !defaults.omp_threads && !defaults.report_every, "case defaults");
    require(defaults.zip_queue_frames == 2 && defaults.zip_queue_mib == 128, "default queue limits");
    for (const auto& change :
         std::vector<std::pair<std::string, std::string>>{{"2e-1", "0"},
                                                          {"2e-1", "nan"},
                                                          {"final_time=0", "final_time=-1"},
                                                          {"weno5", "eno5"},
                                                          {"euler\n", "rk4\n"},
                                                          {"=lf", "=hll"},
                                                          {"=flux", "=other"}}) {
        std::string invalid = valid;
        invalid.replace(invalid.find(change.first), change.first.size(), change.second);
        files.write("main.txt", invalid);
        rejects([&] { files.load(); }, "main.txt");
    }
    files.write("main.txt", valid);
    for (const char* value : {"1", "0.9", "nan", "1e500", "2x"}) {
        files.write("gas.txt", std::string("gamma=") + value);
        rejects([&] { files.load(); }, "gas.txt");
    }
    files.write("gas.txt", "gamma=1.4");
}

// Проверяет привязку граничных секций к меткам сетки.
void boundaries(const CaseFiles& files) {
    MeshData data;
    data.dimension = 2;
    data.patch_names = {"top #2", "left", "right", "bottom #1"};
    const std::string physical =
        "[right]\nbc_type wall\n[left]\nbc_type free\nsuperin initial p=2\ninflow base_p\noutflow base_u\n";
    const std::string seam = "[\"bottom #1\"]\nbc_type periodic\npair \"top #2\"\ntranslation 0 1 0\n";
    const std::string path = files.dir + "/bc.txt";
    files.write("bc.txt", physical + seam);
    const auto bc = read_case_boundaries(path, data);
    const auto* left_rules = bc.patches.by_patch[1].rules(bc.patches.free_rules.data());
    require(left_rules && left_rules->superin.use_initial && left_rules->superin.primitive[1] == 2 &&
                bc.patches.by_patch[2].type() == BoundaryType::Wall &&
                bc.periodic_pairs[0].patch == "bottom #1" && bc.periodic_pairs[0].pair == "top #2" &&
                bc.periodic_pairs[0].translation[1] == 1,
            "patch order and labels");
    for (const std::string& invalid :
         std::vector<std::string>{physical, physical + seam + "[\"top #2\"]\nbc_type wall",
                                  physical + seam + "[wing]\nbc_type wall", physical + physical,
                                  "bc_type wall", "[left]\nbc_type free\ninflow base_p",
                                  "[right]\nbc_type periodic\npair right\ntranslation 0 1 0",
                                  "[right]\nbc_type periodic\npair nowhere\ntranslation 0 1 0"}) {
        files.write("bc.txt", invalid);
        rejects([&] { read_case_boundaries(path, data); }, "bc.txt");
    }
}

// Проверяет два независимых входа, переносимые параметры SEM и диагностику ошибок секции.
void synthetic_boundaries(const CaseFiles& files) {
    MeshData mesh;
    mesh.dimension = 3;
    mesh.patch_names = {"duct","port"};
    files.write("inlet.dat","R_yz ro u_x u_r p\n0 1 4 0 1\n3 1 1 0 1\n");
    const std::string rules = "bc_type free\nsuperin profile\ninflow in_char\noutflow base_p external\n";
    const std::string uniform = "[duct]\n"+rules+"profile_uniform = reference_state\n"
        "reference_state rho=1 p=1 ux=0 uy=3 uz=0\nprofile_axis = 0 2 0\n";
    const std::string port = "[port]\n"+rules+"profile_ref = inlet.dat\n";
    const std::string common = "synthetic_turbulence=on\nsynthetic_method SEM\nturb_rms .1 .2 .3\nturb_length 1 .2 .4\n";
    const std::string closed = "turb_geometry cylindrical\nturb_window 1 2 3\nturb_seed=27\n";
    // Активируем и канал предупреждений, чтобы опечатка не отключала генератор молча.
    const auto read = [&](const std::string& text) {
        files.write("bc.txt",text);
        std::vector<std::string> warnings;
        auto result = read_case_boundaries(files.dir+"/bc.txt",mesh,false,&warnings);
        require(warnings.empty(),"unexpected SEM parser warning");
        return result.patches;
    };
    const auto two = read(uniform+common+port+common+closed);
    const auto& a = *two.profiles.at(0).synthetic;
    const auto& b = *two.profiles.at(1).synthetic;
    require(a.period==0 && !a.windowed && a.convection==3. && b.period==31 &&
            b.convection==4. && b.seed==27 && b.rms[2]==.3,"SEM settings per section");
    const auto off = read(uniform+"synthetic_turbulence off\n"+port);
    require(!off.profiles[0].synthetic && !off.profiles[1].synthetic,"SEM off by default");
    for (const char* error : {"turb_window 0 1 1","turb_geometry spherical","turb_seed 1.5",
                                    "turb_seed -1","turb_convection_speed 0","turb_transverse 0 1 0",
                                    "turb_ramp_time -1","turb_rms 0 1 0","turb_unknown 0",
                                    "turb_geometry cylindrical","synthetic_method noise"})
        rejects([&] { read(uniform+common+error+"\n"+port); },"bc.txt");
    rejects([&] { read(uniform+"synthetic_turbulence on\n"+port); },"turb_rms");
    rejects([&] { read(uniform+common+port+common+closed+"turb_ramp_time nan\n"); },"finite");
    rejects([&] { read(uniform+common+port+common+"turb_geometry cylindrical\nturb_window 1 2 4"); },"window");
    files.write("inlet.dat","R_yz u_x\n0 1\n3 1\n");
    rejects([&] { read(uniform+port+"reference_state rho=1 p=1 ux=1 uy=0 uz=0\n"+common); },"ro u_x u_r p");
}

// Пропускаем параметры через оба штатных читателя. Проверяем состояние, которое получат ядра потоков.
void ambient_boundaries() {
    CaseFiles files;
    files.write("main.txt","mesh=grid.mesh\nreconstruction=first_order\nreconstruction_variables=characteristic\n"
                           "time_scheme=euler\neuler_solver=lf\ncfl=1\nbackend=cpu\nfinal_time=1\n");
    MeshData mesh;
    mesh.dimension=2;
    mesh.patch_names={"outer"};
    const std::string rules="[outer]\nbc_type free\nsuperin reference_state\ninflow reference_state\noutflow reference_state\n";
    const auto check=[&](const std::string& gas,const std::string& patch,double rho,double p,double ux,double uy) {
        files.write("gas.txt","gamma=1.4\nphi=90\n"+gas);
        files.write("bc.txt",rules+patch);
        const auto run=files.load();
        const BoundaryTemperature base{{run.gamma,run.mach,run.reference_phi,run.reference_theta},0.,0.,{}};
        const auto bc=read_case_boundaries(run.boundary_path,mesh,false,nullptr,base,run.ambient,run.mach_inf);
        const auto& q=bc.patches.free_rules.at(0).reference.primitive;
        require(std::abs(q[0]-rho)<1.e-13 && std::abs(q[1]-p)<1.e-13 &&
                std::abs(q[2]-ux)<1.e-13 && std::abs(q[3]-uy)<1.e-13,
                "automatic reference_state: "+gas+" "+patch);
    };
    const std::string ambient="rho_inf=1.4\np_inf=4\n"; // c_inf = 2.
    check(ambient+"mach=.8\nmach_inf=0.0\n","",1.4,4.,0.,0.);
    check(ambient+"mach=.8\n","",1.4,4.,0.,1.6);
    check(ambient+"mach=.8\nmach_inf=.25\n","",1.4,4.,0.,.5);
    check(ambient,"",1.4,4.,0.,0.);
    check("p_inf=3\nmach=.8\nmach_inf=0\n","",1.,3.,0.,0.);
    check("p_inf=3\nmach=.8\n","",1.,3.,0.,.8*std::sqrt(1.4*3.));
    check("p_inf=3\n","",1.,3.,0.,0.);
    check(ambient+"mach_inf=.25\n","",1.4,4.,0.,.5);
    check("mach=.5\n","",1.,1./.35,0.,1.);
    check("mach=.5\nmach_inf=0\n","",1.,1./.35,0.,0.);
    check("rho_inf=2.8\nmach=.5\nmach_inf=0\n","",2.8,8.,0.,0.);
    check("rho_inf=2.8\nmach=.5\nmach_inf=.25\n","",2.8,8.,0.,.5);
    check("rho_inf=2.8\nmach=.5\n","",2.8,8.,0.,1.);
    check(ambient+"mach=.8\nmach_inf=0\n","reference_state rho=3 p=5 ux=2 uy=1",3.,5.,2.,1.);
    files.write("gas.txt","gamma=1.4\nmach_inf=-0.1\n");
    rejects([&] { files.load(); },"gas.txt");
    files.write("gas.txt","gamma=1.4\nrho_inf=2.8\nmach_inf=.5\n");
    rejects([&] { files.load(); },"p_inf or mach > 0");
}

// Проверяем начальные поля из снимка вместе с привязкой к сетке.
void initial_snapshot(const CaseFiles& files) {
    files.write("main.txt", "mesh=../../qa/cases/pulse_1d/grid.mesh\nreconstruction=first_order\n"
                            "time_scheme=euler\ncfl=1\nbackend=cpu\neuler_solver=lf\nfinal_time="
                            "1\nreconstruction_variables=characteristic");
    files.write("init.txt", "initial_type file\npath test.fields\nfield U");
    const auto run = files.load();
    const Mesh mesh = Mesh::read(run.mesh_path);
    FieldSnapshot snap(mesh);
    Field u;
    u.name = "U";
    u.location = FieldLocation::Node;
    u.components = {"rho", "rho_ux", "E"};
    const auto n = static_cast<std::size_t>(mesh.view().node_count);
    u.values.assign(n, 1);
    u.values.insert(u.values.end(), n, 0.5);
    u.values.insert(u.values.end(), n, 3);
    snap.fields.push_back(u);
    snap.write(files.dir + "/test.fields", FieldFormat::Lzma);
    const auto state = read_initial_file(mesh, run.gamma, run.initial_path);
    require(state.size() == 3 * n && state[0] == 1 && state[1] == 0.5 && state[2] == 3,
            "snapshot relative to init.txt");
}
}

// Запускает проверки модуля и возвращает ненулевой код при ошибке.
int main() {
    try {
#ifdef _OPENMP
        const int original_threads = omp_get_max_threads();
#endif
        arguments();
        bounded_output(1, 128);
        bounded_output(8, 24);
        templates_case();
        CaseFiles files;
#ifdef AERO_HAS_VISCOSITY
        viscosity_settings(files);
#endif
#ifdef AERO_HAS_TURBULENCE
        turbulence_settings(files);
#endif
        main_and_cuda(files);
#ifdef _OPENMP
        require(omp_get_max_threads() == original_threads, "restore OpenMP runtime default");
#endif
        boundaries(files);
        synthetic_boundaries(files);
        ambient_boundaries();
        initial_snapshot(files);
        output_zones(files);
        std::cout
            << "Settings tests passed (CLI, templates, boundaries, initial snapshot and scheduled output).\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
