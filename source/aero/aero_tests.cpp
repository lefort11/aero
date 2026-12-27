#include "../parallel/backend.h"
#include "partition_kernels.h"
#include "mpi_balance.h"
#include "startup.h"
#include "../parallel/processes.h"
#include "../parallel/mpi_profile.h"
#include "../sponge/storage.h"
#include "steady_forecast.h"
#include "../../tests/test_checks.h"
#include "../mesh/mesh.h"
#include "../mesh/leaf_balance.h"
#include "../io/fields.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {
using aero_test::require;

// Проверяет на одном процессе world исходную нумерацию расчётного раздела
// и отсутствие лишних массивов при экспорте той же сетки без архива.
void check_case_mesh(const aero::Processes& world) {
    aero::RunSettings run{};
    run.mesh_path = "qa/cases/momentum_2d/grid.mesh";
    const auto part = aero::load_case_mesh(run, world, false, {});
    const auto mesh = part.mesh.view();
    require(part.global_counts == std::array<aero::MeshIndex, 3>{{mesh.node_count, mesh.face_count, mesh.cell_count}},
            "native mesh global counts");
    require(part.physical_patches == part.mesh.data().patch_names.size(), "native mesh boundary labels");
    require(part.nodes.size() == mesh.node_count && part.node_owners.size() == mesh.node_count,
            "native mesh node tables");
    for (aero::MeshIndex i = 0; i < mesh.node_count; ++i)
        require(part.nodes[i] == i && part.node_owners[i] == 0, "native mesh node numbering");
    require(part.boundary_order.size() == mesh.boundary_face_count, "native mesh boundary table");
    for (aero::MeshIndex i = 0; i < mesh.boundary_face_count; ++i)
        require(part.boundary_order[i] == i, "native mesh boundary numbering");

    run.directories.geometry_only = true;
    const auto geometry = aero::load_case_mesh(run, world, false, {});
    require(geometry.mesh.view().node_count == mesh.node_count && geometry.nodes.empty() &&
            geometry.node_owners.empty() && geometry.boundary_order.empty(), "geometry-only mesh tables");
}

// Проверяет прогноз шагов на известном экспоненциальном снижении невязки.
void check_steady_forecast() {
    aero::SteadyResidualTrend trend;
    // Известное решение: log(R)=-0.01*n достигает -1.5 на шаге 150.
    const double target = std::exp(-1.5);
    for (unsigned n=1; n<=96; ++n) trend.add(std::exp(-.01*n));
    require(std::abs(trend.remaining_steps(target)-54.) < 1.e-9, "steady forecast on exponential decay");
    require(trend.remaining_steps(1.e-12) < 0., "steady forecast beyond observed decay");
    trend.add(2.*std::exp(-.97)); // Одна неудачная нелинейная поправка.
    const double after_spike = trend.remaining_steps(target);
    require(after_spike > 47. && after_spike < 59., "steady forecast with isolated spike");
    for (unsigned n=0; n<24; ++n) trend.add(.4);
    require(trend.remaining_steps(target) < 0., "steady forecast on plateau");
    for (unsigned n=0; n<24; ++n) trend.add(.4+.01*n);
    require(trend.remaining_steps(target) < 0., "steady forecast on increasing residual");
    trend.add(0.);
    require(trend.remaining_steps(target) < 0., "steady forecast begins a fresh history");
}
// Сверяет непрерывный участок, готовый эталон и разрозненные строки
// при пересечении границы буфера. Порядок задаётся списком узлов слоя.
void check_sponge_reference() {
    using namespace aero;
    sponge::Storage layer;
    layer.slots={1,2,3};
    layer.index_rows(5,false);
    std::vector<double> initial(15,1.);
    layer.reference_chunks(initial,3,[&](MeshIndex at,const double* data,MeshIndex size) {
        require(!at && size==9 && data==initial.data()+3,"sponge contiguous reference");
    });
    // Без отдельной таблицы проверяем оба конца участка, соседние
    // неактивные узлы и сдвиг очередной части относительно начала слоя.
    const auto compact=layer.rows();
    require(!compact.slots && compact.index(0)==3 && compact.index(1)==0 && compact.index(3)==2 &&
            compact.index(4)==3,"sponge contiguous indices");
    layer.reference.assign(9,2.);
    layer.reference_chunks(initial,3,[&](MeshIndex at,const double* data,MeshIndex size) {
        require(!at && size==9 && data==layer.reference.data(),"sponge external reference");
    });
    sponge::Storage selected=layer;
    selected.bind_host(initial);
    sponge::Update part{};
    part.width=3;
    selected.select_rows(part,1);
    require(selected.slots.empty() && !part.slots && part.node_at(1)==3 &&
            part.field.reference==selected.reference.data()+3,"sponge contiguous slice");
    layer.reference.clear();
    const MeshIndex nodes=30001;
    layer.slots.resize(nodes);
    initial.resize(nodes*5);
    for (MeshIndex i=0;i<nodes;++i) {
        layer.slots[i]=nodes-1-i;
        for (unsigned k=0;k<5;++k) initial[5*i+k]=double(i*5+k);
    }
    layer.index_rows(nodes,false);
    MeshIndex copied=0,parts=0;
    layer.reference_chunks(initial,5,[&](MeshIndex at,const double* data,MeshIndex size) {
        require(at==copied && size && size%5==0 && size*sizeof(double)<=1024*1024,"sponge chunk bounds");
        for (MeshIndex j=0;j<size;++j)
            require(data[j]==initial[5*layer.slots[(at+j)/5]+j%5],"sponge reference order");
        copied+=size;
        ++parts;
    });
    require(copied==initial.size() && parts>1,"sponge complete transfer");
}

// Проверяет края 32-битных блоков, пустой промежуток и отказ от маски,
// если она оказалась бы дороже списка активных строк.
void check_sponge_rows() {
    check_sponge_reference();
    using namespace aero;
    sponge::Storage layer;
    layer.slots = {0, 3, 31, 32, 63, 96, 98};
    layer.index_rows(99,true);
    require(layer.blocks.size()==4 && !layer.blocks[2].mask, "empty sponge block");
    for (MeshIndex i=0;i<layer.count;++i) {
        const auto node=layer.slots[i];
        const auto bit=std::uint32_t(1)<<(node%32);
        const auto& block=layer.blocks[node/32];
        require((block.mask & bit) && block.row(node,bit)==i, "compact sponge index");
    }
    const sponge::Rows rows={{{layer.blocks.data()},{}},nullptr,layer.count,0};
    require(rows.index(31)==2 && rows.index(32)==3 && rows.index(67)==layer.count,"steady sponge masks");
    sponge::Storage sparse;
    sparse.slots={1};
    sparse.index_rows(33,true);
    require(sparse.blocks.empty(), "sparse sponge uses smaller list");

    // У достаточно сильного слоя эталон мог бы скрыть отрицательное давление.
    // Проверка обязана остановить стадию до смешивания даже при наличии кэша.
    const double rates[]={1000.}, ref[]={1.,0.,3.};
    const sponge::Stage stage{layer.blocks.data(),{rates,ref,true}};
    double invalid[]={1.,4.,1.};
    require(!stage.prepare(3,0,1.).finish(3,1.4,false,true,invalid) && invalid[1]==4.,
            "sponge does not mask an invalid gas state");
    require(stage.prepare(3,0,1.).finish(3,1.4,true,false,invalid) && invalid[1]==0.,
            "linear perturbations do not require positive pressure");
    // Узел вне маски не обращается к скорости и эталону. Для укороченного
    // шага вес пересчитывается, даже если активная строка не поменялась.
    require(!stage.prepare(3,1,1.).ref && stage.prepare(3,0,.0001).weights.small!=
            stage.prepare(3,0,.0002).weights.small,"sponge weight follows time step");
    // У второй активной строки собственное смещение в компактном эталоне.
    // Компоненту следующего узла нельзя менять даже на короткой строке.
    for (unsigned width=3;width<=5;++width) {
        double reference[10]={},state[6]={};
        for (unsigned j=0;j<width;++j) reference[width+j]=2.+j;
        const double damping[]={0.,1000.};
        const sponge::Stage active{layer.blocks.data(),{damping,reference,true}};
        state[width]=-1.;
        require(active.prepare(width,3,1.).finish(width,1.4,true,false,state),"sponge runtime width");
        require(std::equal(state,state+width,reference+width) && state[width]==-1.,
                "sponge compact stride and write bounds");

        // Для неподвижного профиля сверяем сокращённый пакет с полным
        // обновлением. Контрольная компонента за строкой остаётся нетронутой.
        const MeshIndex node=0;
        const double rate=.35;
        double input[6]={1.},other[6]={1.},target[5]={2.};
        input[width-1]=other[width-1]=3.;
        input[width]=other[width]=-1.;
        target[width-1]=5.;
        EulerState gas[2]{};
        sponge::Update job{};
        job.slots=&node;
        job.field={&rate,target,true};
        job.dt=.2;
        job.width=width;
        job.gamma=1.4;
        job.state=input;
        job.gas=gas;
        require(job.stationary(),"sponge fixed reference");
        static_cast<const sponge::StaticLayer&>(job)(0);
        job.state=other;
        job.gas=gas+1;
        job(0);
        require(input[0]>1. && input[width]==-1. && std::equal(input,input+width+1,other) &&
                gas[0].density==input[0] && gas[1].pressure==gas[0].pressure && gas[0].pressure>0.,
                "sponge static layer and gas cache");
#ifdef AERO_HAS_ROTATION
        job.verify=true;
        require(!job.stationary(),"sponge verification needs full update");
        job.verify=false;
        job.motion.projection.cosine=-1.;
        require(!job.stationary(),"sponge half turn needs full update");
#endif
    }
}
// Проверяет сборку и обновление поля ядрами подобласти.
void check_partition_kernels() {
    using namespace aero;
    const residual_detail::Index offsets[] = {0, 1, 2};
    using residual_detail::OrientedFace;
    const OrientedFace incidence[] = {OrientedFace::outward(0), OrientedFace::inward(0)};
    partition_detail::Grid phase{};
    auto& grid = phase.geometry;
    grid.dim = 1;
    grid.offsets = offsets;
    grid.incidence = incidence;
    const MeshIndex owned[] = {1};
    const double volumes[] = {1, 2};
    EulerFluxResult flux{};
    flux.flux[0] = 2;
    flux.flux[1] = 4;
    flux.flux[2] = 6;
    flux.max_wave_speed = 9;
    double state[] = {10, 11, 12, 20, 21, 22}, original[3] = {};
    phase.flux = &flux;
    phase.volumes = volumes;
    phase.owned = owned;
    phase.state = state;
    phase.original = original;
    require(partition_detail::update_node(phase, 0, {0, 0, 1}, .5, true), "owned update");
    for (unsigned v = 0; v < 3; ++v) {
        require(state[v] == 10 + v && original[v] == 20 + v, "halo untouched and compact original saved");
        require(state[3 + v] == 20 + v + .5 * (v + 1), "signed flux divided by owned volume");
    }
    require(partition_detail::update_node(phase, 0, {1, .75, .25}, .5, false),
            "SSPRK blend");
    for (unsigned v = 0; v < 3; ++v)
        require(state[3 + v] == 20 + v + .25 * (v + 1), "compact start-of-step indexing");
    phase.owned = nullptr;
    phase.original = nullptr;
    require(partition_detail::update_node(phase, 0, {0, 0, 1}, .5, false), "dense Euler update");
    for (unsigned v = 0; v < 3; ++v)
        require(state[v] == 10 + v - (v + 1), "dense node uses outgoing flux");

    double record[4] = {0, 0, 0, -1};
    partition_detail::RecordField{3, state, nullptr}.copy_record(1, 0, nullptr, record);
    partition_detail::RecordField{3, state, nullptr}.copy_record(0, 0, record, nullptr);
    require(std::equal(state, state + 3, state + 3) && record[3] == -1, "state halo record width");
    EulerFluxResult received{};
    partition_detail::RecordField{3, nullptr, &flux}.copy_record(0, 0, nullptr, record);
    partition_detail::RecordField{3, nullptr, &received}.copy_record(0, 0, record, nullptr);
    require(std::equal(flux.flux, flux.flux + 3, received.flux) && received.max_wave_speed == 9,
            "flux halo includes speed");
}
// Вложенный обмен не должен перезаписать внешний таймер. Самопересылка
// не увеличивает сетевой трафик. Вне интервала измерения профиль отключён.
void check_mpi_profile() {
    using aero::MpiProfile;
    require(!MpiProfile::current(),"MPI profile started unexpectedly");
    MpiProfile profile(1);
    {
        MpiProfile::Scope work(MpiProfile::Local);
        MpiProfile::Scope pack(MpiProfile::Pack);
        MpiProfile::Scope copy(MpiProfile::ToHost,64);
        profile.message(true,1,13);
        profile.message(true,0,48);
        profile.message(false,0,24);
    }
    profile.finish();
    require(!MpiProfile::current() && profile[MpiProfile::Local].calls==1 &&
            profile[MpiProfile::Pack].calls==1 && profile[MpiProfile::ToHost].bytes==64 &&
            profile.sent.calls==1 && profile.sent.bytes==48 && profile.received.bytes==24,
            "MPI nested scopes or peer byte counts");
}

// Восемь одинаковых листьев с добавочной работой на первом должны
// сдвинуть границу к началу, не изменяя оценки памяти CPU и GPU.
void check_boundary_work() {
    using namespace aero;
    const BoundaryWork work={{0,4},{7,6}};
    require(!boundary_prefix(work,0) && boundary_prefix(work,1)==4 &&
            boundary_prefix(work,7)==4 && boundary_prefix(work,8)==6,"boundary work prefix");
    const auto prefix=[&](MeshIndex end) {
        LeafCost cost(end,2*end);
        cost.work+=boundary_prefix(work,end);
        return cost;
    };
    const std::vector<CpuNodeShare> nodes={{{0,1},16}};
    const std::vector<MeshIndex> cuts={0,3,8};
    require(balance_leaves(8,prefix,nodes,{1,1}).cuts==cuts,"boundary CPU cut");
    require(balance_gpu_leaves(8,prefix,nodes,{1,1},{{3,{}},{5,{}}}).cuts==cuts,
            "boundary cost must not consume GPU memory");
}

// Проверяет распределение листьев по памяти и производительности процессов.
void check_leaf_balance() {
    using namespace aero;
    // Задаёт равномерную накопленную работу и память для проверки балансировки.
    const auto uniform = [](MeshIndex i) -> LeafCost { return {10 * i, 100 * i}; };
    const std::vector<CpuNodeShare> groups = {{{0, 2}, 500}, {{1, 3}, 1100}};
    const auto plan = balance_leaves(16, uniform, groups, {1, 1, 3, 1});
    require(plan.ranks == std::vector<int>({0, 2, 1, 3}) &&
                plan.cuts == std::vector<MeshIndex>({0, 1, 5, 10, 16}),
            "shared node caps and interleaved ranks");
    const auto tiny = balance_leaves(1, uniform, {{{0, 1, 2}, 100}}, {1, 4, 2});
    require(tiny.cuts == std::vector<MeshIndex>({0, 0, 1, 1}), "fast rank owns the only leaf");
    const auto empty = balance_leaves(0, uniform, groups, {1, 1, 1, 1});
    require(empty.cuts == std::vector<MeshIndex>(5, 0), "empty archive layout");

    // Процессы одного вычислительного узла делят оперативную память. Ёмкость каждой видеокарты учитывается отдельно.
    const std::vector<GpuRankCapacity> cards = {{10, {}}, {20, {}}, {30, {}}, {100, {}}};
    const auto devices =
        balance_gpu_leaves(16, uniform, {{{0, 2}, 500}, {{1, 3}, 1200}}, {1, 1, 1, 1}, cards);
    require(devices.ranks == std::vector<int>({0, 2, 1, 3}) &&
                devices.cuts == std::vector<MeshIndex>({0, 1, 4, 6, 16}),
            "GPU caps and shared RAM");
    const auto fallback = balance_gpu_leaves(1, uniform, {{{0, 1}, 100}}, {4, 1}, {{0, {{0, 1}}}, {0, {}}});
    require(fallback.cuts == std::vector<MeshIndex>({0, 0, 1}),
            "try the remaining GPU despite a pessimistic estimate");

    // На неоднородной сетке перебираем допустимые пары разрезов и сверяем лучший результат с планировщиком.
    const LeafCost costs[] = {{0, 0}, {8, 20}, {10, 32}, {20, 40}, {42, 67}, {57, 72}, {61, 90}};
    // Возвращает накопленные ресурсы архива до указанной границы листьев.
    const auto prefix = [&](MeshIndex i) { return costs[i]; };
    const std::vector<long double> speeds = {1, 3, 2};
    for (int cap = 10; cap <= 80; cap += 5) {
        const std::vector<CpuNodeShare> nodes = {{{0}, 30}, {{1}, static_cast<long double>(cap)}, {{2}, 35}};
        long double best = 1e9L;
        for (unsigned a = 0; a <= 6; ++a)
            for (unsigned b = a; b <= 6; ++b) {
                if (costs[a].bytes > 30 || costs[b].bytes - costs[a].bytes > static_cast<unsigned>(cap) ||
                    costs[6].bytes - costs[b].bytes > 35)
                    continue;
                best = std::min(
                    best, std::max({costs[a].work / speeds[0], (costs[b].work - costs[a].work) / speeds[1],
                                    (costs[6].work - costs[b].work) / speeds[2]}));
            }
        try {
            const auto cuts = balance_leaves(6, prefix, nodes, speeds).cuts;
            require(best < 1e9L && cuts.front() == 0 && cuts.back() == 6, "infeasible cut accepted");
            for (unsigned i = 0; i < 3; ++i) {
                const auto a = prefix(cuts[i]), b = prefix(cuts[i + 1]);
                require(b.bytes - a.bytes <= nodes[i].mesh_bytes &&
                            (b.work - a.work) / speeds[i] <= best + 1e-8L,
                        "partition lost feasible memory or CPU balance");
            }
        } catch (const MeshError&) {
            require(best == 1e9L, "feasible cuts rejected");
        }
    }
}
// Читает содержимое тестового файла для проверки результата.
std::string read(const std::string& path) {
    std::ifstream in(path.c_str());
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}
// Записывает исходный файл тестовой постановки.
void write(const std::string& path, const std::string& text) {
    std::ofstream out(path.c_str());
    out << text;
    out.close();
    require(bool(out), "Cannot write " + path);
}
// Удаляет пустой временный каталог проверки средствами текущей ОС.
void remove_dir(const std::string& path) {
#ifdef _WIN32
    _rmdir(path.c_str());
#else
    rmdir(path.c_str());
#endif
}
// Запускает отдельную тестовую постановку решателя и проверяет ожидаемый результат.
std::string run_case(const std::string& program, const std::string& device, bool interactive,
                     bool expect_fallback, bool implicit = false) {
    const auto stamp = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    const std::string dir = "build/aero-test-" + std::to_string(stamp), out = dir + "/out",
                      log = dir + "/run.log";
#ifdef _WIN32
    require(_mkdir(dir.c_str()) == 0, "Cannot create " + dir);
    const std::string command = "call \"" + program + "\"";
#else
    require(mkdir(dir.c_str(), 0700) == 0, "Cannot create " + dir);
    const std::string command = "\"" + program + "\"";
#endif
    const std::string backend = device.empty() ? "cpu" : "cuda";
    write(dir + "/main.txt",
          "mesh=../../qa/cases/sod_1d/grid.mesh\nreconstruction=first_order\n"
          "cfl=.35\nomp_threads=2\nreport_every=1\nfinal_time=.008\nbackend=" +
              backend +
              (interactive
                   ? "\ntime_scheme=ssprk3\nriemann_solver=roe\nreconstruction_variables=characteristic\n"
                   : "\ntime_scheme=euler\nriemann_solver=lf\nreconstruction_variables=flux\n"));
    write(dir + "/gas.txt", "gamma=1.4\n");
    write(dir + "/init.txt", "initial_type formula\nrho=1+0.1*x\nux=0\np=1+0.1*x\n");
    if (!device.empty())
        write(dir + "/cuda.txt", "devices=" + device + "\n");
    write(dir + "/output.txt",
          "[latest]\nfile=state.fields\nevery_steps=1\nvariables=rho,ux,p\n"
          "[clock]\nfile=history/p.fields\nevery_time=.004\nmulti=1\nvariables=p\nformat=lzma\n");
    if (implicit) write(dir + "/implicit.txt", read("templates/implicit.txt"));
    const std::string launch = command + " --input=" + dir + " --output=" + out +
        (implicit ? " main:time_scheme=BDF1" : "");
    const auto mesh = aero::Mesh::read("qa/cases/sod_1d/grid.mesh");
    std::string rules;
    for (const auto& name : mesh.data().patch_names)
        rules += "[" + name + "]\nbc_type wall\n";
    const std::string redirect = " > " + log + " 2>&1";
    if (interactive) {
#ifdef _WIN32
        std::FILE* pipe = _popen((launch + " --interactive" + redirect).c_str(), "w");
#else
        std::FILE* pipe = popen((launch + " --interactive" + redirect).c_str(), "w");
#endif
        require(pipe != nullptr, "Cannot launch interactive aero");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (read(log).find("press Enter") == std::string::npos &&
               std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const auto generated = read(dir + "/bc.txt");
        write(dir + "/bc.txt", rules);
        std::fputs("\n", pipe);
#ifdef _WIN32
        const int rc = _pclose(pipe);
#else
        const int rc = pclose(pipe);
#endif
        require(rc == 0, read(log));
        for (const auto& name : mesh.data().patch_names)
            require(generated.find("[" + name + "]") != std::string::npos, "missing generated section");
    } else {
        require(std::system((launch + redirect).c_str()) != 0, "missing bc must pause the batch calculation");
        require(read(log).find("Created ") != std::string::npos &&
                    read(log).find("Starting time") == std::string::npos,
                "missing BC workflow");
        write(dir + "/bc.txt", rules);
        require(std::system((launch + redirect).c_str()) == 0, "aero failed; see " + log);
    }
    const auto trace = read(log);
    if (expect_fallback)
        require(trace.find(std::string(aero::gpu_backend_label) + " unavailable; running on CPU.") != std::string::npos, "missing CPU fallback");
    std::string expected = device.empty() || expect_fallback ? "CPU" : std::string(aero::gpu_backend_label) + " device " + device;
    for (const auto& key : std::vector<std::string>{"Reading mesh... done", "Active backend = " + expected, "Boundary label",
                                                    interactive ? "riemann_solver = roe" : "riemann_solver = lf",
                                                    "Preparing flux surfaces... done",
                                                    "STEP 1  |", "Final time = 0.008"})
        require(trace.find(key) != std::string::npos, "missing " + key + " in " + log);
    require(trace.find("Building reconstruction stencils") == std::string::npos,
            "first-order run reported a reconstruction stencil build");
    require(read(dir + "/bc.txt") == rules, "existing boundary settings must be preserved");
    for (const auto& name : mesh.data().patch_names)
        require(trace.find(name + "\t1\n") != std::string::npos, "boundary face count for " + name);
    const auto final = aero::FieldSnapshot::read(out + "/state.fields");
    final.check_mesh(mesh);
    require(final.time == 0.008 && final.step >= 2 && final.fields.size() == 3, "final step and fields");
    // Отчёт содержит достигнутую невязку каждого принятого неявного шага.
    const std::string marker =  "Newton         ";
    if (implicit) {
        for (std::uint64_t step = 1; step <= final.step; ++step) {
            const auto header = trace.find("STEP " + std::to_string(step) + "  |");
            const std::string label = "relative residual = ";
            const auto pos = trace.find(label, header);
            require(pos != std::string::npos && pos < trace.find("\nField", header), "missing Newton residual for an accepted step");
            const double residual = std::stod(trace.substr(pos + label.size()));
            require(residual >= 0. && residual <= 1.e-6, "reported Newton residual exceeds tolerance");
        }
    } else {
        require(trace.find(marker) == std::string::npos, "Newton report on an explicit step");
    }
    bool evolved = false;
    for (double u : final.fields[1].values)
        if (std::abs(u) > 1e-8)
            evolved = true;
    require(evolved, "the computed velocity must evolve");
    unsigned records = 0;
    for (std::uint64_t step = 1; step <= final.step; ++step) {
        const auto digits = std::to_string(step);
        const auto path = out + "/history/p_" + std::string(6 - digits.size(), '0') + digits + ".fields";
        if (!std::ifstream(path.c_str()))
            continue;
        const auto snap = aero::FieldSnapshot::read(path);
        snap.check_mesh(mesh);
        ++records;
        require(snap.step == step && snap.time == records * 0.004 && snap.fields.size() == 1 &&
                    snap.fields[0].name == "p",
                "clock history");
        std::remove(path.c_str());
    }
    require(records == 2, "two scheduled times");
    require(bool(std::ifstream(out + "/recovery-0.bin", std::ios::binary)), "missing final recovery");
    std::remove((out + "/recovery-0.bin").c_str());
    std::remove((out + "/recovery.lock").c_str());
    std::remove((out + "/control.txt").c_str());
    std::remove((out + "/aero.log").c_str());
    std::remove((out + "/state.fields").c_str());
    remove_dir(out + "/history");
    remove_dir(out);
    for (const char* name :
         {"main.txt", "gas.txt", "bc.txt", "init.txt", "cuda.txt", "implicit.txt", "output.txt", "run.log"})
        std::remove((dir + "/" + name).c_str());
    remove_dir(dir);
    return expected;
}
}
// Запускает проверки модуля и возвращает ненулевой код при ошибке.
int main(int argc, char** argv) {
    try {
        require(argc == 2 || argc == 3,
                "usage: aero_tests <aero executable> [CUDA ordinal | --expect-cpu-fallback]");
        const bool fallback = argc == 3 && std::string(argv[2]) == "--expect-cpu-fallback";
        const std::string device = fallback ? "0" : (argc == 3 ? argv[2] : "");
        check_steady_forecast();
        check_partition_kernels();
        check_sponge_rows();
        check_mpi_profile();
        check_boundary_work();
        check_leaf_balance();
        const auto backend = run_case(argv[1], device, false, fallback);
        run_case(argv[1], device, true, fallback);
        run_case(argv[1], device, false, fallback, true);
        // Инициализируем MPI в тесте после всех запусков дочернего решателя.
        aero::Processes world(argc, argv);
        check_case_mesh(world);
        std::cout << "Aero end-to-end tests passed (" << backend
                  << ", Euler, SSPRK3, BDF1, interactive BC, reports and fields).\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
