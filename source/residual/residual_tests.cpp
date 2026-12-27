#include "../timestep/local_rate_limit.h"
#include "../timestep/steady_step_spread.h"
#include "../../tests/test_mesh.h"
#include "split_flux.h"
#include "../aero/compact_slopes.h"
#include "../reconstruction/device_stencil.h"
#include "../parallel/upload_compact.h"
#include "flux_cfl.h"
#include "../../tests/test_checks.h"
#include "../riemannsolver/roe.h"
#include "../riemannsolver/lax_friedrichs.h"
#ifndef AERO_RESIDUAL_NO_TIME_TEST
#include "../timestep/timestep.h"
#include "../explicit/explicit.h"
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef AERO_WITH_KOKKOS_GPU
#include "../../tests/device_test_buffer.h"
#include "../../tests/device_cases.h"
#include "../parallel/device_scope.h"
#include "../parallel/device_arrays.h"
#include "../parallel/device_memory.h"
#endif

using namespace aero;
namespace {
using Values = std::vector<double>;
using aero_test::require;
// Проверяет совпадение чисел в пределах заданного допуска.
void near(double a, double b) {
    if (!(std::abs(a - b) <= 3e-11 * (1 + std::abs(b)))) {
        std::ostringstream message;
        message.precision(17);
        message << "numerical mismatch: " << a << " versus " << b;
        throw std::runtime_error(message.str());
    }
}
// Сохраняет узловую невязку и потоки площадок тестового расчёта.
struct Result {
    // Проверяемые значения остатка и внутренних и граничных потоков.
    Values r, edge, bc;
    // Выделяет тестовые массивы узловой невязки и потоков внутренних и внешних площадок.
    Result(size_t n, size_t e, size_t b) : r(n), edge(e), bc(b) {}
};
#ifdef AERO_WITH_KOKKOS_GPU
using aero::gpu::checked;
#endif
// Собирает тестовую невязку и сохраняет потоки внутренних и граничных площадок.
void evaluate(int device, SpatialResidual& op, const Values& u, Result& output) {
    if (device < 0) {
        op.assemble(u.data(), u.data(), output.r.data(), output.edge.data(), output.bc.data());
        return;
    }
#ifdef AERO_WITH_KOKKOS_GPU
    checked(aero::gpu::select(device));
    aero_test::DeviceBuffer<double> state(u.size()), r(u.size()), edge(output.edge.size()),
        bc(output.bc.size());
    aero::gpu::Stream stream;
    checked(aero::gpu::create_stream(&stream, true));
    try {
        checked(
            aero::gpu::copy_async(state.data, u.data(), u.size() * sizeof(double), aero::gpu::Copy::ToDevice, stream));
        op.assemble(state.data, state.data, r.data, edge.data, bc.data, stream);
        r.download(output.r.data(), output.r.size());
        edge.download(output.edge.data(), output.edge.size());
        bc.download(output.bc.data(), output.bc.size());
    } catch (...) {
        aero::gpu::destroy_stream(stream);
        throw;
    }
    checked(aero::gpu::destroy_stream(stream));
#endif
}
// Сравнивает результаты двух реализаций или представлений с заданным допуском.
void compare(const Values& a, const Values& b) {
    require(a.size() == b.size(), "array extent");
    for (size_t i = 0; i < a.size(); ++i)
        near(a[i], b[i]);
}
// Сравнивает результаты двух реализаций или представлений с заданным допуском.
void compare(const Result& a, const Result& b) {
    compare(a.r, b.r);
    compare(a.edge, b.edge);
    compare(a.bc, b.bc);
}
// Создаёт набор свободных границ для теста пространственного оператора.
BoundaryPatches free_patches(const Mesh& mesh) {
    BoundaryPatches patches;
    const auto open = patches.add_free(FreeBoundaryRules{});
    patches.by_patch.assign(mesh.data().patch_names.size(), open);
    return patches;
}
constexpr double gamma_gas = 1.57;
// Проверяем путь уже вычисленного потока в обе строки невязки, независимо от решателя Римана.
void signed_surface_balance() {
    using namespace residual_detail;
    std::vector<Surface> surfaces(3);
    surfaces[0].begin = 0;
    surfaces[0].end = 1; // Ребро между двумя контрольными объёмами.
    surfaces[1].begin = 1;
    surfaces[1].end = 1;   // Периодическая петля возвращается в тот же узел.
    surfaces[2].begin = 0; // Одна наружная площадка первого узла.
    std::vector<Index> offsets;
    std::vector<OrientedFace> entries;
    build_incidence(2, 2, surfaces, offsets, entries);
    require(offsets == std::vector<Index>{0, 2, 5}, "edge, loop and boundary incidence counts");
    Geometry grid{};
    grid.dim = 1;
    grid.offsets = offsets.data();
    grid.incidence = entries.data();
    EulerFluxResult flux[3] = {};
    for (unsigned c = 0; c < 3; ++c) {
        flux[0].flux[c] = 3 * (c + 1);
        flux[1].flux[c] = 7 * (c + 1);
        flux[2].flux[c] = -2.0 * (c + 1);
    }
    Values residual(6);
    for (Index node = 0; node < 2; ++node)
        require(assemble_node_residual(grid, node, flux, grid.node_row(residual.data(), node)),
                "node balance");
    // На узле 0: +3−2=1. На узле 1: −3+7−7=−3. Сумма по сетке равна внешнему потоку −2.
    compare(residual, {1, 2, 3, -3, -6, -9});
}

// В списке подобласти сначала стоит стенка, затем внутреннее ребро.
// Проверяем номера записей, знак давления у стенки и пропуск площадки вне списка.
void mixed_face_list(int device) {
    using namespace residual_detail;
    const Surface surfaces[] = {
        {0, 1, 0, {2, 0, 0}, 2, 1, 0,0},  // Ребро входит в список.
        {0, 1, 0, {1, 0, 0}, 1, 1, 0,0},  // Ребро пропускаем.
        {0, 0, 0, {-3, 0, 0}, 3, 1, 0,0}  // Нормаль стенки направлена против оси x.
    };
    const MeshIndex selected[] = {2, 0};
    const BoundaryConfig wall;
    const double state[] = {1, 0, 2.5, 1, 0, 2.5}; // Газ в покое, давление равно единице.
    EulerFluxResult flux[3]{};
    flux[1].flux[1] = 123.; // Этого ребра нет в списке данного процесса.

    FaceBatch batch{};
    auto& g = batch.geometry;
    g.dim = 1;
    g.nodes = g.edges = 2;
    g.faces = 3;
    g.options = residual_options("characteristic", "lf", 1.4);
    g.surfaces = surfaces;
    g.patches = {&wall, nullptr, 1, 0, nullptr, 0};
    batch.count = 2;
    batch.indices = selected;
    batch.state = state;
    batch.flux = flux;
    if (device < 0) cpu_face_fluxes(batch);
#ifdef AERO_WITH_KOKKOS_GPU
    else {
        checked(gpu::select(device));
        gpu::DeviceArrays arrays;
        arrays.device = device;
        g.surfaces = arrays.allocate(3, surfaces);
        g.patches.by_patch = arrays.allocate(1, &wall);
        batch.indices = arrays.allocate(2, selected);
        batch.state = arrays.allocate(6, state);
        batch.flux = arrays.allocate(3, flux);
        Index bad = g.faces;
        Index* device_bad = arrays.allocate(1, &bad);
        gpu_face_fluxes(batch, device_bad, nullptr);
        checked(gpu::copy(&bad, device_bad, sizeof(bad), gpu::Copy::ToHost));
        require(bad == g.faces, "mixed face list rejected valid state");
        checked(gpu::copy(flux, batch.flux, sizeof(flux), gpu::Copy::ToHost));
    }
#endif
    near(flux[0].flux[1], 2.);
    near(flux[1].flux[1], 123.);
    near(flux[2].flux[1], -3.);
}

// Проверяет оценку разброса стационарных локальных шагов.
void steady_step_spread_test() {
    SteadyStepSpread spread;
    spread.start(100.);
    // Проверяет структуру или содержимое одного упакованного блока теста.
    const auto observe_block = [&](double first, double second, unsigned linear_work) {
        for (unsigned n = 0; n < 32; ++n) spread.accepted(n < 16 ? first : second,linear_work);
    };
    for (unsigned n = 0; n < 31; ++n) spread.accepted(n < 16 ? 50. : 25.,1);
    near(spread.limit(),1.); // Первая половина наблюдений сама по себе не меняет шаг.
    spread.accepted(25.,1);
    near(spread.limit(),4.);
    observe_block(20.,10.,3); // Каждый шаг стал вдвое дороже: разрешённый рост равен sqrt(4).
    near(spread.limit(),8.);
    near(spread.limit(3.),3.);
    observe_block(20.,10.,0);
    near(spread.limit(),10.); // Дополнительная граница равна R_start/R_last.
    observe_block(10.,11.,3);
    near(spread.limit(),std::sqrt(10.));
    observe_block(10.,10.,3);
    near(spread.limit(),std::sqrt(std::sqrt(10.)));

    spread.reset();
    spread.start(DBL_MAX);
    observe_block(DBL_MAX,std::numeric_limits<double>::denorm_min(),std::numeric_limits<unsigned>::max());
    require(spread.limit() == DBL_MAX, "local step range must remain finite");
    std::ostringstream saved;
    spread.write(saved);
    std::istringstream extreme(saved.str());
    spread.read(extreme);
    observe_block(std::numeric_limits<double>::denorm_min(),DBL_MAX,0);
    near(spread.limit(),std::sqrt(DBL_MAX));

    // Продолжаем тот же шаг после каждой возможной позиции внутри блока.
    spread.reset();
    spread.start(7.);
    SteadyStepSpread resumed = spread;
    for (unsigned step = 0; step < 100; ++step) {
        std::ostringstream out;
        resumed.write(out);
        std::istringstream in(out.str()+" next_key");
        resumed.reset();
        resumed.read(in);
        std::string key;
        require(bool(in >> key) && key == "next_key", "recovery consumed next setting");
        const double norm = 7.*std::exp(-.025*step + .15*std::sin(.17*step));
        spread.accepted(norm,step%31);
        resumed.accepted(norm,step%31);
        require(resumed.limit() == spread.limit() && resumed.samples() == spread.samples(),
                "checkpoint changed local step decisions");
    }
    // Старый формат хранит только исходную норму данной реконструкции.
    std::istringstream legacy("7.125 next_key");
    resumed.read(legacy);
    resumed.start(3.);
    std::string next;
    require(bool(legacy >> next) && next == "next_key" && resumed.reference() == 7.125 &&
            resumed.last() == 3. && resumed.limit() == 1. && resumed.samples() == 0, "legacy step range");
    for (const char* bad : {"7oops", "work1 1 1 4 32 0 0 0 0", "work1 1 1 4 8 0 0 0 0"}) {
        bool rejected = false;
        std::istringstream invalid(bad);
        try { resumed.read(invalid); } catch (const std::runtime_error&) { rejected = true; }
        require(rejected && resumed.reference() == 7.125, "corrupt range overwrote accepted history");
    }
    resumed.reset();
    resumed.start(0.);
    resumed.accepted(0.,0);
    resumed.accepted(std::numeric_limits<double>::quiet_NaN(),0);
    require(resumed.samples() == 0 && resumed.last() == 0., "invalid or zero observation consumed a step");
}

// Проверяет перенос ограничений шага по опорам реконструкции.
void stencil_rates_test() {
    using namespace residual_detail;
    Surface face{};
    face.begin=0; face.end=1;
    const ReconstructionIndex offsets[]{0,2,4}, nodes[]{0,2,1,3};
    const double weights[]{-1.,1.,-1.,1.};
    ReconstructionStencilView stencil{};
    stencil.edge_count=1; stencil.owner_edges=&face;
    stencil.offsets=offsets; stencil.nodes=nodes; stencil.weights=weights;
    double input[]{.1,.2, .3,.4, 1.2,1.4, 1.6,1.8, 2.,2.}, maximum[4]{};
    EulerFluxResult flux{};
    StencilRates work{stencil,&face,nullptr,nullptr,nullptr,nullptr,1,{},
                      &flux,input,maximum,false,true,1.,0.,StencilRates::Edges,0,0};
    // Проверяет ожидаемое свойство текущего тестового результата.
    const auto check = [&](double gas, double sa) { work(0); near(maximum[0],gas); near(maximum[1],sa); };
    flux.flux[0]=1.; check(1.6,1.4);
    flux.flux[0]=-1.; check(1.6,1.8);
    face.use_nodal_traces=4; check(1.2,.4);
    work.upwind=.5; check(1.6,.4);
    face.use_nodal_traces=0; work.high_order_sa=false; check(1.6,.4);
    work.first_order=true; check(.3,.4);

    // Узел 2 из левой строки имеет рост газа, узел 3 из правой — рост SA.
    // Узел 4 тоже растёт, но не принадлежит ни одной строке.
    const unsigned count = 5;
    double history[count*LocalRateLimit::Width]{}, diagnostic[4*count]{};
    double gas[]{100.,0.,20.,0.,100.}, sa[]{0.,0.,.001,10.,10.};
    for (unsigned row=0; row<count; ++row) {
        history[row*LocalRateLimit::Width + LocalRateLimit::GasMean] = gas[row];
        history[row*LocalRateLimit::Width + LocalRateLimit::SaMean] = sa[row];
    }
    gas[2] *= 2.; gas[4] *= 2.;
    sa[3] *= -2.; sa[4] *= 2.; // Производная SA может иметь отрицательный знак.
    work.feedback = {history,gas,sa,200.,20.,0.,true,nullptr,4};
    work.first_order = false; work.high_order_sa = true; work.upwind = 1.;
    work.pass = StencilRates::NodeGrowth;
    work.ranks = 2; work.rank = 1; work.nodes = diagnostic;
    for (unsigned row=0; row<count; ++row) work(row);
    work.pass = StencilRates::Edges;
    flux.flux[0] = 1.; check(1.,0.); near(maximum[2],6.); near(maximum[3],0.);
    flux.flux[0] = -1.; check(1.,1.); near(maximum[2],6.); near(maximum[3],8.);
    work.first_order = true; check(0.,0.); near(maximum[2],0.); near(maximum[3],0.);

    // Каждый примыкающий контрольный объём получает оценку со всего действующего шаблона.
    work.first_order = false; check(1.,1.);
    const Index volume_offsets[]{0,1,2};
    const OrientedFace incidence[]{OrientedFace::outward(0),OrientedFace::inward(0)};
    work.offsets = volume_offsets; work.incidence = incidence; work.pass = StencilRates::Volumes;
    for (unsigned node=0; node<2; ++node) {
        work(node);
        for (unsigned k=0; k<4; ++k) near(diagnostic[4*node+k],maximum[k]);
    }
}

// Рост газа и рост SA ограничивают каждый свой узел; затухание позволяет шагу восстановиться.
void local_rate_limit_test() {
    double history[6]{}, gas[]{1., 1.}, sa[]{1., 1.};
    LocalRateLimit feedback{history,gas,sa,1.,1.,.01,true,nullptr,0};
    for (unsigned i=0;i<2;++i) near(feedback.limit(i,i,2.,1.,1.,true),1.);
    gas[0] = 1.2;
    near(feedback.limit(0,0,2.,1.,1.,false),.75);
    near(feedback.limit(1,1,2.,1.,1.,false),1.);
    sa[1] = 1.3;
    near(feedback.limit(1,1,2.,1.,1.,false),.75);
    sa[1] = .5;
    near(feedback.limit(1,1,2.,.75,1.,false),.9375);
    require(!LocalRateLimit::rising(.001,0.,1.), "ignore weak residuals");

    // Та же формула для роста по шаблону. На узле 0 превышение обнаружено соседом:
    // его собственное среднее и невязка остаются равны.
    double signals[]{0.,1., 0.,0.};
    feedback.stencil_growth = signals;
    feedback.stencil_stride = 2;
    for (unsigned i=0;i<2;++i) near(feedback.limit(i,i,2.,1.,1.,true),1.);
    near(feedback.limit(0,0,2.,1.,1.,false),.75);
    near(feedback.limit(1,1,2.,1.,1.,false),1.);
    signals[1] = 0.;
    near(feedback.limit(0,0,2.,.75,1.,false),.9375);
}

// У пустого раздела шаг не ограничен. Ошибка в первой собственной строке
// должна указывать на её глобальный узел, в том числе после редукции на карте.
void partition_cfl_result(int device) {
    using namespace residual_detail;
    const MeshIndex ids[] = {21, 87}, owned[] = {1};
    const Index offsets[] = {0, 0, 0};
    const double volumes[] = {1., 1.}, rates[] = {0., -1.};
    Geometry grid{};
    grid.offsets = offsets;
    FluxCfl cfl(grid,nullptr,volumes,owned,0,rates);
#ifdef AERO_WITH_KOKKOS_GPU
    gpu::DeviceScope scope(device);
    checked(scope.status);
    gpu::DeviceArrays arrays;
    if (device >= 0) {
        arrays.device = device;
        cfl.offsets = arrays.allocate(3,offsets);
        cfl.volumes = arrays.allocate(2,volumes);
        cfl.owned = arrays.allocate(1,owned);
        cfl.sa_rate = arrays.allocate(2,rates);
    }
#else
    (void)device;
#endif
    const auto reduce = [&] {
#ifdef AERO_WITH_KOKKOS_GPU
        if (device >= 0) return gpu_flux_cfl(cfl,1.,nullptr,ids);
#endif
        return cpu_flux_cfl(cfl,1.,ids);
    };
    require(reduce() == std::numeric_limits<double>::infinity(), "empty partition CFL");
    cfl.count = 1;
    try { reduce(); }
    catch (const std::domain_error& error) {
        require(std::string(error.what()) == "Invalid CFL at node 87", error.what());
        return;
    }
    throw std::runtime_error("invalid partition CFL accepted");
}

// Разные объёмы и обратная нумерация владельцев. Проверяем общий шаг газа и SA.
void local_steady_cfl() {
    using namespace residual_detail;
    Surface faces[2]{};
    faces[0].measure = faces[1].measure = 1.;
    EulerFluxResult flux[2]{};
    flux[0].max_wave_speed = flux[1].max_wave_speed = 2.;
    const Index offsets[] = {0,1,2};
    const OrientedFace incidence[] = {OrientedFace::outward(0),OrientedFace::outward(1)};
    Geometry grid{};
    grid.offsets = offsets; grid.incidence = incidence; grid.surfaces = faces;
    const double volumes[] = {1.,4.}, sa_rate[] = {0.,4.};
    const MeshIndex owned[] = {1,0};
    double dt[2]{};
    double expected_gas = 1.;
    viscosity::Row diffusion[2]{};
    diffusion[0].cfl_rate = 2.;
    grid.options.diffusion = diffusion;
    expected_gas = .5;
    const FluxCfl coupled(grid,flux,volumes,owned,2,sa_rate);
    LocalSteadySteps steps{coupled,1.,{},dt,{},false};
    StepRange range;
    steps.init(range);
    steps(0,range);
    steps(1,range);
    require(dt[0] == expected_gas && dt[1] == .25 &&
            range.minimum == dt[1] && range.maximum == dt[0], "per-node gas and SA step limits");
    require(cpu_flux_cfl(coupled,1.) == range.minimum, "global CFL includes the SA limit");
    const LimitLocalSteps limit{owned,dt,.375};
    limit(0); // Первая собственная строка относится к узлу 1: его шаг уже меньше предела.
    require(dt[0] == expected_gas && dt[1] == .25, "cap respects ownership");
    limit(1);
    require(dt[0] == .375 && dt[1] == .25, "cap only shortens excessive local steps");

    // Самый быстрый узел и наименьшая высота находятся в разных местах.
    // Первый узел ограничивает газ, второй — SA; нумерация владельцев обратная.
    grid.dim = 2;
    EulerState gas[2]{};
    gas[0].density = gas[1].density = 1.;
    gas[0].velocity[0] = 3.; gas[0].velocity[1] = 4.;
    gas[0].sound_speed = gas[1].sound_speed = 1.;
    grid.packed.gas = gas;
    const double heights[] = {4., 1.};
    const FluxCfl height_cfl(grid,flux,volumes,owned,2,sa_rate,heights);
    const double convective_rate = 6. / heights[0];
    const double viscous_rate = 1. / expected_gas - 1.;
    near(height_cfl.local(1, .5).dt, .5 / (convective_rate + viscous_rate));
    near(cpu_flux_cfl(height_cfl,.5), .125);

    // На тесном GPU тот же CFL должен получиться без отдельной таблицы EulerState.
    grid.options.gamma=1.4;
    grid.packed.gas=nullptr;
    const double thermal=1./(grid.options.gamma*(grid.options.gamma-1.));
    const double conserved[]={1.,3.,4.,12.5+thermal,1.,0.,0.,thermal};
    const FluxCfl without_cache(grid,flux,volumes,owned,2,sa_rate,heights,conserved);
    near(without_cache.local(1,.5).dt,height_cfl.local(1,.5).dt);
    near(without_cache.local(0,.5).dt,height_cfl.local(0,.5).dt);
    // На принятом слое газ не изменился, поэтому auto предлагает рост на 25 %.
    // История Ньютона идёт в порядке owned, поле газа и шаги — по номерам узлов.
    double previous[8];
    std::copy_n(conserved+4,4,previous);
    std::copy_n(conserved,4,previous+4);
    AdaptiveStepChange change{};
    change.field=conserved; change.old_field=previous; change.dim=2; change.gamma=grid.options.gamma;
    change.fraction=1.; change.ceiling=1.25;
    double history[]={1.,1.};
    const LocalSteadySteps adaptive{without_cache,.5,change,history,{},false};
    adaptive.init(range);
    adaptive(0,range);
    adaptive(1,range);
    near(history[1],.125); // Для узла 1 верхнюю границу задаёт SA.
    near(history[0],height_cfl.local(1,.5).dt);
    history[0]=.01;
    near(adaptive.proposed_step(1,0,without_cache.local(1,.5).dt),.0125); // Меньший шаг из истории сохраняем.
    const LocalSteadySteps spectral{coupled,.5,change,history,{},false};
    near(spectral.proposed_step(0,1,coupled.local(0,.5).dt),.125); // Шаг газа в узле 1 ограничивает перенос SA.
    near(spectral.proposed_step(1,0,coupled.local(1,.5).dt),.0125); // Здесь auto предлагает меньше спектрального предела.
    history[0]=1.;
    near(spectral.proposed_step(1,0,coupled.local(1,.5).dt),.5*expected_gas);
    // Ускорение распространения на грани должно сразу уменьшить шаг узла 0.
    flux[0].max_wave_speed += 2.;
    near(spectral.proposed_step(1,0,coupled.local(1,.5).dt),.5/(1./expected_gas + 1.));
    // Для Linear скорость распространения определяется фоном при любых пульсациях.
    grid.packed.gas = nullptr;
    grid.options.background.rho = 1.;
    grid.options.background.velocity[1] = -3.;
    grid.options.background.sound = 2.;
    const FluxCfl linear(grid,flux,volumes,owned,2,nullptr,heights);
    near(linear.local(0,.5).dt, .1);
}
// Старый газ хранится по номерам строк, новый — по номерам узлов сетки.
// Берём строку 0 для узла 1: перепутанные индексы меняют и давление, и шаг.
void adaptive_steady_step() {
    double before[] = {1.,0.,0.,2.};
    double after[] = {0.,0.,0.,0.,1.,0.,0.,2.};
    AdaptiveStepChange step{};
    step.old_field = before; step.field = after;
    step.dim = 2; step.gamma = 2.; step.ceiling = 1.25; step.fraction = 1.;
    // Проверяет ожидаемое свойство текущего тестового результата.
    const auto expect = [&](double target, const char* message) {
        require(std::abs(step.next(0,1,2.)-target)<1.e-12,message);
    };
    expect(2.5,"rest allows bounded local growth");
    // Каждая цель независимо задаёт поправку, если меняется только одно поле.
    step.targets.density=.02; step.targets.pressure=.03; step.targets.velocity=.04; step.targets.sa=.1;
    step.targets.min_factor=.2; step.ceiling=1.8;
    near(step.growth(.08,0.,0.,0.),.5);
    near(step.growth(0.,.12,0.,0.),.5);
    near(step.growth(0.,0.,.16,0.),.5);
    near(step.growth(0.,0.,0.,.4),.5);
    near(step.growth(2.,0.,0.,0.),.2);
    expect(3.6,"configured upper factor");
    step.targets=AdaptiveStepSettings{}; step.ceiling=step.targets.max_factor;
    after[7] = 2.08;
    expect(1.,"pressure change restricts local pseudo-time");
    after[7] = 2.; after[4] = 1.04;
    expect(1.,"density change restricts local pseudo-time");
    after[4] = 1.; after[5] = .024; after[6] = .032; after[7] = 2.+.5*.04*.04;
    expect(2./std::sqrt(2.),"velocity change is scaled by sound speed");
    after[5] = after[6] = 0.; after[7] = 2.;
    double old_sa[] = {0.,0.}, new_sa[] = {0.,.02};
    turbulence::View::Material material[2]{};
    material[1].nu = .1;
    step.old_sa = old_sa; step.sa = new_sa; step.material = material;
    expect(1.,"SA uses molecular viscosity at zero working viscosity");
    step.sa = nullptr;
    step.ceiling = 1.; step.fraction = .5;
    expect(1.,"after retry the accepted shortened step is retained");
    // У линеаризованных уравнений нулевые пульсации допустимы. Масштабы задаёт фон.
    step.background.rho = 1.; step.background.p = 2.; step.background.sound = 2.;
    before[0] = before[3] = after[4] = 0.; after[7] = .08;
    expect(.5,"linear pressure perturbation is measured against background");
}
// Проверяет ограничение восстановленных следов по физической допустимости.
void trace_limiter_test() {
    // При γ = 2 в узле ρ = 2, u = (1,0), p = 4. Кандидат имеет ρ = 4, u = (3,2), p = 12.
    // Давление ограничивает коэффициент до 1/4, тогда как плотность допускает 1/2.
    const double node[] = {2, 2, 0, 5}, normal[] = {1, 0};
    auto options = residual_options("characteristic", "roe", 2, .5, 1.5);
    double state[] = {4, 12, 8, 38};
    double flux[] = {6, 10, 8, 17};
    require(residual_detail::limit_trace(2, options, node, state, normal, flux), "limited trace");
    compare(Values(state, state + 4), {2.5, 3.75, 1.25, 9.125});
    compare(Values(flux, flux + 4), {3, 7, 2, 11});

    double low[] = {.5, .5, 0, 4.25};
    require(residual_detail::limit_trace(2, options, node, low, normal, nullptr), "low density trace");
    compare(Values(low, low + 4), {1, 1, 0, 4.5});
    for (double lower : {0.0, 0.5}) {
        auto bounds = residual_options("characteristic", "roe", 2, lower, 1.5);
        double trace[] = {2, 4, 0, 1}; // p = -3
        EulerState gas;
        require(residual_detail::limit_trace(2, bounds, node, trace, normal, nullptr, nullptr, &gas),
                "recover negative pressure");
        const double target = 4 * (lower > 0 ? lower : 0.01);
        near(gas.pressure, target);
        near(gas.velocity[0], 1 + (4 - target) / 7);
    }
    {
        Values trace = {-1, 1, 0, 5};
        require(residual_detail::limit_trace(2, options, node, trace.data(), normal, flux),
                "zero-order fallback");
        compare(trace, {2, 2, 0, 5});
        compare(Values(flux, flux + 4), {2, 6, 0, 9});
    }
    double nan_trace[] = {2, 2, NAN, 5};
    require(!residual_detail::limit_trace(2, options, node, nan_trace, normal, nullptr),
            "nonfinite trace accepted");
}
// Незадействованные оси сохраняют исходное значение. При ошибке размерности
// буфер назначения должен остаться целиком нетронутым.
void face_normal_dimensions() {
    const double source[3] = {.36, -.48, .8};
    for (unsigned dim : {0u, 1u, 2u, 3u, 4u}) {
        double target[3] = {7., 7., 7.};
        const bool valid = dim >= 1 && dim <= 3;
        require(residual_detail::copy_face_normal(dim, source, target) == valid, "normal dimension check");
        for (unsigned k = 0; k < 3; ++k)
            require(target[k] == (valid && k < dim ? source[k] : 7.), "normal component overwritten");
    }
}

// Расчёт с меткой должен давать тот же поток, что и явная подстановка
// узлового состояния с выбранной стороны. По отдельности проверяем оба конца.
void first_order_side_flux() {
    using namespace residual_detail;
    Geometry g{};
    g.dim = 2;
    g.options = residual_options("characteristic", "roe", 1.4);
    Surface face = {0, 1, 0, {1., 0., 0.}, 1., 0, 0,0};
    const double u[] = {1., .2, .04, 3., 1.1, .15, -.05, 3.1};
    euler_detail::InterfaceGas base;
    require(edge_gas(g, 0, face, u, u+4, base), "valid nodal gas");
    const EdgeTraces high = {{.97, .23, .03, 2.8}, {1.2, .11, -.04, 3.05}};
    for (unsigned char mask : std::array<unsigned char, 3>{{2, 4, 6}}) {
        EdgeTraces expected = high, actual = high;
        if (mask & 2) std::copy_n(u, 4, expected.left);
        if (mask & 4) std::copy_n(u+4, 4, expected.right);
        EulerFluxResult reference{}, result{};
        face.use_nodal_traces = 0;
        require(finish_edge_flux(g, face, u, u+4, base, expected, nullptr, reference), "reference flux");
        face.use_nodal_traces = mask;
        require(finish_edge_flux(g, face, u, u+4, base, actual, nullptr, result), "marked flux");
        for (unsigned k = 0; k < 4; ++k) near(result.flux[k], reference.flux[k]);
        near(result.max_wave_speed, reference.max_wave_speed);
    }
}
// Проверяет преобразование потоков при смене базиса импульса.
void basis_test() {
    const double a[] = {1, .21, .32, .43, 4}, b[] = {1.5, .2, .3, .4, 5}, dir[] = {-.4, .8, .32};
    for (unsigned d = 1; d <= 3; ++d) {
        double left[5] = {1, .21, .32, .43, 4}, right[5] = {1.5, .2, .3, .4, 5};
        left[d + 1] = a[4];
        right[d + 1] = b[4];
        EulerRoeBasis basis;
        require(euler_roe_basis(d, left, right, dir, gamma_gas, &basis) == EulerStatus::Success, "basis");
        // Скачок на грани задаём отличным от узлового скачка. Готовый базис
        // и отдельное осреднение этих же узлов должны дать побитно одинаковый поток.
        residual_detail::Geometry grid{};
        grid.dim = d;
        grid.options = residual_options("characteristic","roe",gamma_gas);
        const residual_detail::Surface face{0,1,0,{dir[0],dir[1],dir[2]},1.,0,0,0};
        euler_detail::InterfaceGas nodal_gas;
        require(residual_detail::edge_gas(grid,0,face,left,right,nodal_gas),"nodal Roe state");
        residual_detail::EdgeTraces traces{};
        std::copy_n(left,d+2,traces.left);
        std::copy_n(right,d+2,traces.right);
        traces.left[0] += .05;
        traces.right[1] -= .02;
        auto cached_traces=traces;
        EulerFluxResult reference{},cached{};
        require(residual_detail::finish_edge_flux(grid,face,left,right,nodal_gas,traces,nullptr,reference),"uncached Roe flux");
        require(residual_detail::finish_edge_flux(grid,face,left,right,nodal_gas,cached_traces,nullptr,cached,&basis),"cached Roe flux");
        for (unsigned k=0;k<d+2;++k)
            require(double_bits(reference.flux[k])==double_bits(cached.flux[k]),"cached Roe flux bits");
        require(double_bits(reference.max_wave_speed)==double_bits(cached.max_wave_speed),"cached Roe speed bits");
        for (unsigned c = 0; c < d + 2; ++c) {
            double u[5], w[5];
            for (unsigned k = 0; k < d + 2; ++k)
                u[k] = basis.right[5 * k + c];
            require(conservative_to_characteristic(basis, dir, gamma_gas, u, w) == EulerStatus::Success,
                    "projection");
            for (unsigned k = 0; k < d + 2; ++k)
                near(w[k], c == k ? 1 : 0);
        }
    }
}

#ifdef AERO_WITH_KOKKOS_GPU
// Разные направления, плотности и следы обнаруживают изменение округления FMA на GPU.
void frozen_roe_flux_bits(int device) {
    gpu::DeviceScope scope(device);
    gpu::checked(scope.status);
    constexpr unsigned count=384;
    std::vector<device_tests::Case> cases(count);
    for(unsigned i=0;i<count;++i) {
        auto& c=cases[i];
        unsigned seed=7879*i+3u;
        // Целочисленная последовательность точно воспроизводит все тестовые состояния.
        const auto number=[&]() { seed=1664525u*seed+1013904223u; return double(seed)*2.3283064365386962890625e-10; };
        const unsigned d=c.dimension=1+i%3;
        c.gamma=1.4;
        c.direction[0]=.5+number(); c.direction[1]=number()-.5; c.direction[2]=number()-.5;
        c.left[0]=.5+number(); c.right[0]=.5+number(); c.aux_left[0]=.5+number(); c.aux_right[0]=.5+number();
        for(unsigned k=1;k<=d;++k) {
            c.left[k]=number()-.5; c.right[k]=number()-.5; c.aux_left[k]=number()-.5; c.aux_right[k]=number()-.5;
        }
        c.left[d+1]=3.+number(); c.right[d+1]=3.+number(); c.aux_left[d+1]=3.+number(); c.aux_right[d+1]=3.+number();
    }
    aero_test::DeviceBuffer<device_tests::Case> input(count);
    aero_test::DeviceBuffer<EulerFluxResult> output(count);
    input.upload(cases.data(),count);
    // Получаем результаты отдельных запусков в одном и том же порядке граней.
    const auto run=[&](bool reuse) {
        const char* error=device_tests::frozen_roe_batch(input.data,output.data,count,reuse);
        if (error) throw std::runtime_error(error);
        std::vector<EulerFluxResult> rows(count);
        output.download(rows.data(),count);
        return rows;
    };
    const auto reference=run(false),cached=run(true);
    for(unsigned i=0;i<count;++i) {
        const unsigned width=cases[i].dimension+2;
        require(reference[i].components==width && cached[i].components==width,"GPU frozen Roe valid trace");
        for(unsigned k=0;k<width;++k)
            require(double_bits(reference[i].flux[k])==double_bits(cached[i].flux[k]),"GPU frozen Roe flux bits");
        require(double_bits(reference[i].max_wave_speed)==double_bits(cached[i].max_wave_speed),"GPU frozen Roe speed bits");
    }
}
#endif

// Независимый эталон для малых 1D-тестов разносит потоки по узлам. Для каждого ребра
// преобразуются полные поля на всех узлах его шаблона.
Result reference(const Mesh& mesh, CvView cv, const ReconstructionStencil& stencil, ResidualOptions options,
                 const Values& u, const BoundaryPatches& bc) {
    const auto m = mesh.view();
    Result out(u.size(), cv.edge_count, cv.boundary_count);
    std::vector<bool> open_node(m.node_count, false);
    for (MeshIndex k = 0; k < cv.boundary_count; ++k) {
        const auto& b = cv.boundary[k];
        if (bc.by_patch[b.patch].type() != BoundaryType::Wall)
            open_node[b.node] = true;
    }
    for (MeshIndex e = 0; e < m.edge_count; ++e) {
        const auto i = m.edge_begin[e], j = m.edge_end[e];
        // Базис хранит размерность во время выполнения. Передаём нормаль в том же трёхкомпонентном буфере, что и солвер.
        const double normal[3] = {cv.edge_areas[e].x, 0, 0};
        EulerRoeBasis basis;
        require(euler_roe_basis(1, &u[i * 3], &u[j * 3], normal, options.gamma, &basis) == EulerStatus::Success,
                "reference basis");
        require(basis.dimension == 1, "reference requires a 1D Roe basis");
        Values q = u;
        for (MeshIndex k = 0; k < m.node_count; ++k) {
            double speed;
            if (options.variables == ResidualVariables::Characteristic)
                require(conservative_to_characteristic(basis, normal, options.gamma, &u[3 * k], &q[3 * k]) ==
                            EulerStatus::Success,
                        "project");
            if (options.variables == ResidualVariables::Flux)
                require(euler_flux(1, &u[3 * k], normal, options.gamma, &q[3 * k], &speed) ==
                            EulerStatus::Success,
                        "project flux");
        }
        // Вычисляет тестовые следы двух сторон одного ребра.
        auto pair = [&](const Values& field, double* left, double* right) {
            if (open_node[i] || open_node[j]) {
                std::copy_n(field.data() + 3 * i, 3, left);
                std::copy_n(field.data() + 3 * j, 3, right);
                return;
            }
            const ReconstructionFieldView read = {field.data(), 3, 1};
            double dl[3], dr[3];
            reconstruct_increment2(stencil.view(), e, ReconstructionSide::Left, &field[3*i], 3, read, dl);
            reconstruct_increment2(stencil.view(), e, ReconstructionSide::Right, &field[3*j], 3, read, dr);
            for (unsigned k = 0; k < 3; ++k) {
                const double a = field[3*i+k], b = field[3*j+k];
                // Независимый эталон смешивает именно приращения, до построения следов.
                const double w = options.upw_coeff;
                if (stencil.data().scheme == ReconstructionScheme::Ebr3 || stencil.data().scheme == ReconstructionScheme::Ebr5) {
                    const double lr = 0.5 * (dl[k] - dr[k]);
                    dl[k] = w * dl[k] + (1 - w) * ((b - a) + lr);
                    dr[k] = w * dr[k] + (1 - w) * ((b - a) - lr);
                }
                left[k] = a + .5 * dl[k];
                right[k] = b - .5 * dr[k];
            }
        };
        double ul[3], ur[3], fl[3], fr[3];
        pair(options.variables == ResidualVariables::Flux ? u : q, ul, ur);
        if (options.variables == ResidualVariables::Characteristic) {
            require(characteristic_to_conservative(basis, ul, ul) == EulerStatus::Success &&
                    characteristic_to_conservative(basis, ur, ur) == EulerStatus::Success,
                    "reference characteristic traces");
        }
        double speed_left, speed_right;
        require(euler_flux(1, ul, normal, options.gamma, fl, &speed_left) == EulerStatus::Success &&
                euler_flux(1, ur, normal, options.gamma, fr, &speed_right) == EulerStatus::Success,
                "reference trace flux and speed");
        if (options.variables == ResidualVariables::Flux)
            pair(q, fl, fr);
        double max_speed = std::max(speed_left, speed_right);
        double jump[3], dissipation[3];
        for (unsigned k = 0; k < 3; ++k)
            jump[k] = ur[k] - ul[k];
        if (options.solver == ResidualSolver::Roe) {
            // Формула (14): разложение скачка следов в базисе исходных узлов i и j.
            double waves[3];
            require(conservative_to_characteristic(basis, normal, options.gamma, jump, waves) == EulerStatus::Success,
                    "reference Roe projection");
            for (unsigned k = 0; k < 3; ++k) {
                const double modulus = std::abs(basis.eigenvalues[k]);
                waves[k] *= modulus;
                max_speed = std::max(max_speed, modulus);
            }
            require(characteristic_to_conservative(basis, waves, dissipation) == EulerStatus::Success,
                    "reference Roe dissipation");
        } else {
            for (unsigned k = 0; k < 3; ++k)
                dissipation[k] = max_speed * jump[k];
        }
        for (unsigned k = 0; k < 3; ++k) {
            const double flux = .5 * (fl[k] + fr[k] - options.upw_coeff * dissipation[k]);
            out.r[3 * i + k] += std::abs(normal[0]) * flux;
            out.r[3 * j + k] -= std::abs(normal[0]) * flux;
        }
        out.edge[e] = max_speed;
    }
    for (MeshIndex k = 0; k < cv.boundary_count; ++k) {
        const auto& piece = cv.boundary[k];
        EulerFluxResult f{};
        const double* state = &u[3 * piece.node];
        require(boundary_flux(1, bc.by_patch[piece.patch], bc.free_rules.data(), state, state, &piece.area.x,
                              options.gamma, &f) == BoundaryStatus::Success,
                "reference BC");
        for (unsigned c = 0; c < 3; ++c)
            out.r[3 * piece.node + c] += f.flux[c];
        out.bc[k] = f.max_wave_speed;
    }
    return out;
}
// Для MP5 в тестах используем характеристическую реконструкцию. MPWENO5
// и остальные схемы дополнительно проверяем с реконструкцией потоков.
std::vector<const char*> tested_variables(ReconstructionScheme scheme) {
    if (scheme == ReconstructionScheme::Mp5) return {"characteristic"};
    return {"characteristic", "flux"};
}

// Проверяет сочетания режимов реконструкции и потока на ребре.
void edge_modes(int device) {
    const Mesh mesh = aero_test::test_mesh(1);
    const auto m = mesh.view();
    MedianDual dual(mesh);
    const auto cv = dual.view();
    auto bc = free_patches(mesh);
    bc.by_patch[0] = BoundaryConfig{};
    Values u(3 * m.node_count);
    for (MeshIndex k = 0; k < m.node_count; ++k) {
        u[k * 3] = 1 + .15 * std::sin(9 * m.x[k]);
        u[k * 3 + 1] = .15 * std::cos(18 * m.x[k]);
        u[k * 3 + 2] = 2.8 + .26 * std::sin(15 * m.x[k]);
    }
    for (auto scheme :
         {ReconstructionScheme::FirstOrder, ReconstructionScheme::Ebr3, ReconstructionScheme::Ebr5,
          ReconstructionScheme::Weno3, ReconstructionScheme::Weno5, ReconstructionScheme::Mp5, ReconstructionScheme::MPWENO5}) {
        ReconstructionOptions opts;
        opts.scheme = scheme;
        auto stencil = prepare_reconstruction(mesh, opts);
        for (const char* vars : tested_variables(scheme))
            for (const char* solver : {"lf", "roe"}) {
                auto o = residual_options(vars, solver, gamma_gas);
                for (double weight : {0., .4, 1.}) {
                    o.upw_coeff = weight;
                    SpatialResidual op(m, cv, stencil, bc, o, device);
                    Result result(u.size(), cv.edge_count, cv.boundary_count);
                    evaluate(device, op, u, result);
                    try {
                        compare(result, reference(mesh, cv, stencil, o, u, bc));
                    } catch (const std::runtime_error& error) {
                        throw std::runtime_error(std::string(error.what()) + " in edge_modes, scheme=" +
                            std::to_string(static_cast<int>(scheme)) + ", " + vars + ", " + solver +
                            ", upw=" + std::to_string(weight) + ", device=" + std::to_string(device));
                    }
                    if (weight != 1. || (scheme != ReconstructionScheme::Mp5 &&
                                         scheme != ReconstructionScheme::MPWENO5))
                        continue;

                    // Проверяем, что параметр действительно доходит от невязки до полной пары
                    // следов. На непостоянном поле включение центральной части меняет невязку.
                    o.mp6_hybrid = 1.;
                    SpatialResidual hybrid(m, cv, stencil, bc, o, device);
                    Result corrected(u.size(), cv.edge_count, cv.boundary_count);
                    evaluate(device, hybrid, u, corrected);
                    require(corrected.r != result.r, "MP6 correction did not change residual");
                    if (device >= 0) {
                        SpatialResidual host(m, cv, stencil, bc, o);
                        evaluate(-1, host, u, result);
                        compare(corrected, result);
                    }
                }
            }
    }
}
// Плотности запрещён сдвиг 1. По правилу общего веса это может убрать
// не более единицы из нормальной поправки. Касательная поправка независима.
// Сравниваем один и тот же поток на наклонном ребре: пять общих строк и
// восемь строк, в которых центральная и обе ближние явно записаны дважды.
void shared_characteristic_mp5() {
    using namespace residual_detail;
    const Surface face{2,3,0,{1./3.,2./3.,2./3.},1.,0,0,0};
    const TwoNodeSlope shared[] = {{2,3,1.},{1,2,.8},{3,4,1.2},{0,1,.75},{4,5,.9}};
    const TwoNodeSlope separate[] = {shared[0],shared[1],shared[2],shared[3],
                                      shared[0],shared[2],shared[1],shared[4]};
    const ReconstructionIndex owner[] = {2,3};
    const double epsilon[] = {.01,.02};
    unsigned char orders[2] = {5,5};
    Geometry g{};
    g.dim=3; g.nodes=6; g.faces=g.edges=1; g.surfaces=&face;
    g.options=ResidualOptions(ResidualVariables::Characteristic,ResidualSolver::Roe,1.4);
    auto& s=g.stencil;
    s.node_count=g.nodes; s.edge_count=g.edges; s.row_owner=owner;
    s.weno_order=orders; s.weno_epsilon_scale=epsilon; s.mp5={true,false,false,4.};
    for (unsigned left : {5u,3u,0u}) for (unsigned right : {5u,3u,0u}) {
        orders[0]=static_cast<unsigned char>(left); orders[1]=static_cast<unsigned char>(right);
        for (unsigned sample=1; sample<=32; ++sample) {
            FixedMatrix<double,6,5> field;
            for (unsigned n=0;n<6;++n) for (unsigned k=0;k<5;++k)
                field(n,k)=(k==0 ? 1. : (k==4 ? 3. : 0.)) + .25*std::sin(.13*sample*(k+1)*(n+1));
            EulerFluxResult reference{}, result{};
            s.pairs=separate; s.shared_edge_slopes=false;
            require(integrated_edge_flux(g,0,field.values,reference),"separate characteristic slopes");
            s.pairs=shared; s.shared_edge_slopes=true;
            require(integrated_edge_flux(g,0,field.values,result),"shared characteristic slopes");
            for (unsigned k=0;k<5;++k)
                require(double_bits(reference.flux[k])==double_bits(result.flux[k]),"MP5 shared flux bits");
            require(reference.max_wave_speed==result.max_wave_speed,"MP5 shared wave speed");
        }
    }
}

// Считаем фактически собранные строки до применения ограничителя.
struct SlopeCountingReader : residual_detail::GasFieldReader {
    unsigned& count; // Число проекций в текущем вызове реконструкции.
    // Сохраняет базовый способ чтения газа и внешний счётчик проекций.
    SlopeCountingReader(const residual_detail::GasFieldReader& reader, unsigned& calls)
        : residual_detail::GasFieldReader(reader), count(calls) {}
};
// Учитывает очередную проекцию и передаёт наклон штатному обработчику.
bool project_slope(const SlopeCountingReader& r, bool characteristic, double* slope) {
    ++r.count;
    return residual_detail::project_slope(r,characteristic,slope);
}

// Сравнивает следы MPWENO при повторном использовании общих данных.
void shared_mpweno_traces() {
    using namespace residual_detail;
    const Surface face{2,3,0,{1.,.5,-.75},1.,0,0,0};
    // Дальняя левая строка использует три опоры, остальные — взвешенные двухузловые разности.
    const ReconstructionIndex owners[]={2,3}, offsets[]={0,2,4,6,9,11,13,15,17};
    const ReconstructionIndex nodes[]={2,3, 1,2, 3,4, 0,1,2, 2,3, 3,4, 1,2, 4,5};
    const double weights[]={-1.,1., -.8,.8, -1.2,1.2, -.75,.5,.25, -1.,1., -1.2,1.2, -.8,.8, -.9,.9};
    const double epsilon[]={.01,.02};
    const unsigned char active_orders[]={3,5};
    unsigned char orders[2];
    Geometry g{};
    g.nodes=6; g.faces=g.edges=1; g.surfaces=&face;
    auto& st=g.stencil;
    st.node_count=g.nodes; st.edge_count=1; st.row_owner=owners;
    st.slope_offsets=offsets; st.slope_nodes=nodes; st.slope_weights=weights;
    st.weno_order=orders; st.weno_epsilon_scale=epsilon;
    for (unsigned d : {1u,2u,3u}) {
        g.dim=d;
        const unsigned width=g.components();
        Values field(g.nodes*width);
        for (unsigned n=0;n<g.nodes;++n)
            for (unsigned k=0;k<width;++k)
                field[n*width+k]=(k==0 ? 1. : k==width-1 ? 3. : 0.)+.21*std::sin(.53*(n+1)*(k+1));
        g.options=ResidualOptions(ResidualVariables::Characteristic,ResidualSolver::Roe,1.4);
        euler_detail::InterfaceGas gas;
        EulerRoeBasis basis;
        require(edge_gas(g,0,face,field.data()+2*width,field.data()+3*width,gas) &&
                prepare_edge_basis(g,face,gas,basis),"MPWENO5 test basis");
        for (auto left : active_orders) for (auto right : active_orders) {
            orders[0]=left; orders[1]=right;
            for (auto vars : {ResidualVariables::Characteristic,ResidualVariables::Conservative,ResidualVariables::Flux})
            for (bool correction : {false,true}) {
                st.mp5={false,true,correction,4.};
                unsigned calls=0;
                SlopeCountingReader reader({g,field.data(),face,basis,gas.normal,vars},calls);
                EdgeTraces original,paired;
                st.matching_edge_slopes=false;
                require(reconstruct_edge_traces(reader,0,original),"MPWENO5 separate traces");
                require(calls==weno_slope_count(left)+weno_slope_count(right),"separate slope count");
                calls=0;
                st.matching_edge_slopes=true;
                require(reconstruct_edge_traces(reader,0,paired),"MPWENO5 paired traces");
                require(calls==3u+unsigned(left==5)+unsigned(right==5),"shared slope count");
                for (unsigned k=0;k<width;++k) {
                    near(paired.left[k],original.left[k]);
                    near(paired.right[k],original.right[k]);
                }
            }
        }
        // Сравниваем полный путь через поток ребра с независимым обходом обеих сторон.
        // Одна и та же длинная строка читается из CSR и из списка исключений компактного шаблона.
        orders[0]=orders[1]=5;
        st.matching_edge_slopes=false;
        const auto sparse=st;
        EulerFluxResult reference{};
        require(integrated_edge_flux(g,0,field.data(),reference),"separate MPWENO5 edge flux");
        CompactSlopes storage;
        storage.prepare(sparse);
        for (bool compact : {false,true}) {
            st=sparse;
            st.matching_edge_slopes=true;
            if (compact) require(storage.bind(st)==1,"one compact slope exception");
            EulerFluxResult result{};
            require(integrated_edge_flux(g,0,field.data(),result),"full MPWENO5 edge flux");
            for (unsigned k=0;k<width;++k) near(result.flux[k],reference.flux[k]);
            near(result.max_wave_speed,reference.max_wave_speed);
        }
        st=sparse;
    }
}

// CPU-владелец проверяет ту же загрузку компактных таблиц без зависимости от наличия CUDA.
struct StencilTestStorage {
    // Владеет буферами тестовых шаблонов.
    std::vector<std::shared_ptr<void>> arrays;
    // Суммарный размер выделенных тестом массивов.
    std::size_t bytes=0;
    // Сохраняет типизированную копию до завершения сверки строк.
    template<class T> T* allocate(std::size_t n,const T* source=nullptr) {
        if (!n) return nullptr;
        T* data=new T[n];
        arrays.emplace_back(data,[](void* p) { delete[] static_cast<T*>(p); });
        if (source) std::copy_n(source,n,data);
        bytes+=n*sizeof(T);
        return data;
    }
};

// Проверяет обе стороны объединённых строк, переход через границу плитки
// и сохранение узлов и коэффициентов для обычных потребителей геометрии.
void split_ebr_geometry() {
    using aero::ReconstructionIndex;
    std::vector<ReconstructionIndex> offsets{0},nodes;
    std::vector<double> weights;
    const unsigned edges=63;
    for (unsigned e=0;e<edges;++e) for (unsigned side=0;side<2;++side) {
        if (e!=7 || !side) {
            for (unsigned i=0;i<5;++i) {
                nodes.push_back(e+side+i);
                weights.push_back(i ? .25 : -1.);
            }
        }
        offsets.push_back(nodes.size());
    }
    aero::ReconstructionStencilView s{};
    s.node_count=edges+6; s.edge_count=edges; s.offsets=offsets.data();
    s.nodes=nodes.data(); s.weights=weights.data();
    StencilTestStorage storage;
    const auto packed=aero::upload_reconstruction_stencil(storage,s,0,true);
    require(packed.tiled_linear(),"eligible EBR geometry must use tiles");
    for (unsigned i=0;i<2*edges;++i) {
        const auto a=s.linear_row(i),b=packed.linear_row(i);
        require(a.count==b.count,"tiled EBR side length");
        for (ReconstructionIndex j=0;j<a.count;++j)
            require(a.node(j)==b.node(j) && a.weight(j)==b.weight(j),"tiled EBR side term");
    }
}

// Граница форматов проверяется на коротких таблицах с большими значениями:
// миллиарды элементов для проверки 64-битного пути выделять не требуется.
void compact_geometry_indices() {
    using namespace residual_detail;
    const MeshIndex last=UINT32_MAX;
    for (unsigned excess : {0u,1u}) {
        const MeshIndex value=last+excess;
        StencilTestStorage memory;
        const MeshIndex indices[]={0,last,value};
        const auto offsets=upload_indices(memory,3,indices);
        require(bool(offsets.narrow)==!excess,"offset width follows largest value");
        require(offsets[2]==value,"64-bit offset survives upload");
        const OrientedFace faces[]={{value}};
        const auto incidence=upload_records<OrientedFace32>(memory,1,faces);
        require(bool(incidence.narrow)==!excess && incidence[0].encoded==value,
                "oriented face includes orientation bit in width check");
        for (unsigned field=0;field<3;++field) {
            Surface surface{last,last,last,{-.0,.125,-2.75},3.125,3,1,2};
            (field==0 ? surface.begin : field==1 ? surface.end : surface.patch)=value;
            const auto table=upload_records<Surface32>(memory,1,&surface);
            const auto copy=table[0];
            require(bool(table.narrow)==!excess && copy.begin==surface.begin &&
                    copy.end==surface.end && copy.patch==surface.patch,"surface index width");
            for (unsigned d=0;d<3;++d)
                require(double_bits(copy.area[d])==double_bits(surface.area[d]),"packed surface area bits");
            require(double_bits(copy.measure)==double_bits(surface.measure) &&
                    copy.use_nodal_traces==surface.use_nodal_traces &&
                    copy.outside_zone==surface.outside_zone && copy.sector==surface.sector,"packed surface metadata");
        }
        for (unsigned field=0;field<3;++field) {
            viscosity::Cell cell{};
            cell.count=8; cell.inverse_count=.125;
            cell.first_pair=cell.first_vertex=last;
            for (unsigned i=0;i<8;++i) { cell.node[i]=last-i; cell.diffusion[i]=i ? i*.13 : -.0; }
            (field==0 ? cell.node[7] : field==1 ? cell.first_pair : cell.first_vertex)=value;
            const auto table=upload_records<viscosity::Cell32>(memory,1,&cell);
            const auto copy=table[0];
            require(bool(table.narrow)==!excess && copy.count==8 && copy.inverse_count==.125 &&
                    copy.first_pair==cell.first_pair && copy.first_vertex==cell.first_vertex,"cell index width");
            for (unsigned i=0;i<8;++i)
                require(copy.node[i]==cell.node[i] && double_bits(copy.diffusion[i])==double_bits(cell.diffusion[i]),
                        "packed cell retains nodes and coefficient bits");
            require(copy.pair_index(6,7)==cell.pair_index(6,7) && copy.pair_index(6,7)>last,
                    "pair address arithmetic widens before addition");
            viscosity::GradientSlice slice{last,last,last};
            (field==0 ? slice.node : field==1 ? slice.first : slice.end)=value;
            const auto slices=upload_records<viscosity::GradientSlice32>(memory,1,&slice);
            const auto decoded=slices[0];
            require(bool(slices.narrow)==!excess && decoded.node==slice.node &&
                    decoded.first==slice.first && decoded.end==slice.end,"gradient slice width");
        }
    }
    StencilTestStorage empty;
    require(!upload_indices(empty,0,static_cast<const MeshIndex*>(nullptr)) &&
            !upload_records<Surface32>(empty,0,static_cast<const Surface*>(nullptr)) && !empty.bytes,
            "empty compact tables allocate nothing");
}

// Проверяет точность EBR после упаковки индексов и сохранение больших номеров.
void compact_linear_indices() {
    const ReconstructionIndex starts[]={0,3,5}, nodes[]={0,2,3,1,4}, owners[]={0,1};
    const double weights[]={-.3,.1,.2,-.5,.5};
    for (bool wide : {false,true}) {
        ReconstructionStencilView original{};
        original.node_count=wide ? ReconstructionIndex(1)<<33 : 5;
        original.edge_count=1; original.offsets=starts; original.nodes=nodes;
        original.row_owner=owners; original.weights=weights;
        StencilTestStorage memory;
        const auto copy=upload_reconstruction_stencil(memory,original);
        require(bool(copy.linear_indices32)!=wide,"CSR index width follows mesh extent");
        for (ReconstructionIndex row=0;row<2;++row) {
            const auto a=original.linear_row(row), b=copy.linear_row(row);
            require(a.count==b.count,"compact EBR row size");
            for (ReconstructionIndex i=0;i<a.count;++i) {
                require(a.node(i)==b.node(i),"compact EBR node");
                require(double_bits(a.weight(i))==double_bits(b.weight(i)),"compact EBR weight bits");
            }
        }
        const auto index_bytes=(wide ? sizeof(ReconstructionIndex) : sizeof(unsigned));
        require(memory.bytes==8*index_bytes+sizeof(weights)+sizeof(owners),"CSR exact memory accounting");
    }
}

// Упаковка должна сохранять порядок опор, биты коэффициентов и результат суммирования,
// в том числе на границах и в разреженных исключениях неструктурированной сетки.
void compact_stencil_rows() {
    for (unsigned dim : {2u,3u}) for (auto scheme : {ReconstructionScheme::Weno3,ReconstructionScheme::Weno5}) {
        const auto mesh=aero_test::test_mesh(dim);
        ReconstructionOptions options;
        options.scheme=scheme;
        options.solver_rows_only=true;
        const auto stencil=prepare_reconstruction(mesh,options);
        const auto original=stencil.view();
        std::vector<residual_detail::Surface> edges(original.edge_count);
        const auto geometry=mesh.view();
        for (ReconstructionIndex e=0;e<original.edge_count;++e) {
            edges[e].begin=geometry.edge_begin[e]; edges[e].end=geometry.edge_end[e];
        }
        for (bool share : {false,true}) for (bool edge_data : {false,true}) {
            CompactSlopes storage;
            if (edge_data) storage.inspect_edges(original,edges.data());
            storage.prepare(original,share);
            auto packed=original;
            const auto exceptions=storage.bind(packed);
            storage.use_edge_data(packed,edges.data());
            StencilTestStorage memory;
            packed=upload_reconstruction_stencil(memory,packed,exceptions);
            require(packed.pair_count()>0,"test stencil must exercise compact slopes");
            if (scheme==ReconstructionScheme::Weno3)
                require(packed.short_slope_rows && packed.pair_count()<=4*packed.edge_count,"WENO3 omits unused rows");
            // Поле с разными знаками выявляет изменение порядка суммирования и нумерации.
            const auto read=[](ReconstructionIndex, ReconstructionIndex node, ReconstructionIndex component) {
                return std::sin(.31*double(node+1)*double(component+1));
            };
            for (ReconstructionIndex side=0;side<2*original.edge_count;++side) {
                require(original.owner(side)==packed.owner(side),"compact owner");
                require(double_bits(original.epsilon(side))==double_bits(packed.epsilon(side)),"compact epsilon bits");
                for (unsigned c=0;c<5;++c)
                    require(double_bits(evaluate_reconstruction_row(original.linear_row(side),side,c,read))==
                            double_bits(evaluate_reconstruction_row(packed.linear_row(side),side,c,read)),"compact fallback bits");
                const auto order=original.weno_order[side];
                for (unsigned k=0;k<(order ? weno_slope_count(order) : 0);++k) {
                    const auto a=original.slope_row(4*side+k), b=packed.slope_row(4*side+k);
                    require(a.count==b.count,"compact row length");
                    for (ReconstructionIndex i=0;i<a.count;++i) {
                        require(a.node(i)==b.node(i),"compact row node order");
                        if (i) require(double_bits(a.weight(i))==double_bits(b.weight(i)),"compact row weight bits");
                    }
                    for (unsigned c=0;c<5;++c)
                        require(double_bits(evaluate_reconstruction_row(a,side,c,read))==
                                double_bits(evaluate_reconstruction_row(b,side,c,read)),"compact sum bits");
                }
            }
        }
    }
}

// Периодическая нумерация даёт отрицательные относительные смещения. Проверяем
// обратное декодирование, пустую строку и исключение CSR на границах словарей.
void relative_stencil_rows() {
    using Id=ReconstructionIndex;
    const Id edges=8193, nodes=16384;
    std::vector<Id> owners(2*edges), offsets(8*edges+1), support;
    std::vector<double> weights;
    std::vector<unsigned char> orders(2*edges,5);
    for (Id e=0;e<edges;++e) {
        const Id anchor=(e*37)%nodes;
        owners[2*e]=anchor;
        owners[2*e+1]=(anchor+1)%nodes;
        for (unsigned k=0;k<8;++k) {
            const Id row=8*e+k;
            offsets[row]=support.size();
            const unsigned count=row==256 ? 0u : row%8191==255 ? 3u : 2u;
            for (unsigned i=0;i<count;++i) {
                support.push_back((anchor+nodes+k+i-3)%nodes);
                weights.push_back(i ? .125*double(k+1)+double(i)/3. : 0.);
            }
        }
    }
    offsets.back()=support.size();
    ReconstructionStencilView original{};
    original.edge_count=edges;
    original.node_count=nodes;
    original.row_owner=owners.data();
    original.weno_order=orders.data();
    original.slope_offsets=offsets.data();
    original.slope_nodes=support.data();
    original.slope_weights=weights.data();
    CompactSlopes storage;
    storage.prepare(original,false);
    auto packed=original;
    storage.bind(packed);
    require(packed.relative_pairs.codes!=nullptr,"expected a dictionary of node pairs");
    for (Id row=0;row<8*edges;++row) {
        const auto source=original.slope_row(row), restored=packed.slope_row(row);
        require(source.count==restored.count,"relative slope length");
        for (Id i=0;i<source.count;++i) {
            require(source.node(i)==restored.node(i),"relative slope node order");
            if (i) require(double_bits(source.weight(i))==double_bits(restored.weight(i)),"relative slope weight bits");
        }
    }
}

// Продлеваем одномерное поле на 2D и 3D. Вдоль оси x все три реконструкции
// должны совпасть: добавленные поперечные импульсы и потоки равны нулю.
void weno_flux_dimensions() {
    using namespace residual_detail;
    Surface face{2,3,0,{1.,0.,0.},1.,0,0,0};
    const TwoNodeSlope pairs[]={{2,3,1.},{1,2,.8},{3,4,1.2}};
    unsigned char orders[2]={3,3};
    const double epsilon[]={.01,.02};
    Geometry g{};
    g.nodes=6; g.faces=g.edges=1; g.surfaces=&face;
    g.options=ResidualOptions(ResidualVariables::Characteristic,ResidualSolver::Roe,1.4);
    auto& s=g.stencil;
    s.node_count=6; s.edge_count=1; s.owner_edges=&face;
    s.weno_order=orders; s.weno_epsilon_scale=epsilon;
    s.pairs=pairs; s.shared_edge_slopes=true; s.short_slope_rows=true;
    for (auto variables : {ResidualVariables::Characteristic,ResidualVariables::Conservative,ResidualVariables::Flux})
    for (unsigned left : {0u,3u}) for (unsigned right : {0u,3u}) for (unsigned mask : {0u,1u,2u,4u,6u}) {
        g.options.variables=variables;
        orders[0]=static_cast<unsigned char>(left); orders[1]=static_cast<unsigned char>(right);
        face.use_nodal_traces=static_cast<unsigned char>(mask);
        EulerFluxResult reference{};
        for (unsigned d=1; d<=3; ++d) {
            g.dim=d;
            const unsigned width=g.components();
            Values field(g.nodes*width,0.);
            for (unsigned node=0; node<g.nodes; ++node) {
                double* state=g.node_row(field.data(),node);
                state[0]=1.+.15*std::sin(.23*(node+1));
                state[1]=.15*std::sin(.46*(node+1));
                state[d+1]=3.+.15*std::sin(.69*(node+1));
            }
            EulerFluxResult result{};
            require(integrated_edge_flux(g,0,field.data(),result),"WENO flux");
            require(result.components==width,"active WENO components");
            if (d==1) reference=result;
            near(result.flux[0],reference.flux[0]);
            near(result.flux[1],reference.flux[1]);
            near(result.flux[d+1],reference.flux[2]);
            for (unsigned k=2; k<=d; ++k) near(result.flux[k],0.);
            near(result.max_wave_speed,reference.max_wave_speed);
        }
    }
}

// При u_n = 0 и равных давлениях весь скачок лежит в контактной и сдвиговой волнах.
// Маска обеих сторон обнуляет наклоны и оставляет обе ветви расщепления доступными.
void split_entropy_fix() {
    using namespace residual_detail;
    Surface face{0,1,0,{1.,0.,0.},1.,6,0,0};
    Geometry g{};
    g.dim=2; g.nodes=2; g.faces=g.edges=1; g.surfaces=&face;
    g.options=ResidualOptions(ResidualVariables::CharacteristicFlux,ResidualSolver::Roe,1.4);
    const double u[]={1.,0.,.25,2.53125, 2.,0.,-.5,2.5625};
    EulerRoeBasis basis;
    require(euler_roe_basis(2,u,u+4,face.area,g.options.gamma,&basis)==EulerStatus::Success,"split basis");
    const unsigned char orders[]={3,3};
    for (bool weno : {false,true}) for (double fix : {0.,.2}) {
        g.stencil.weno_order=weno ? orders : nullptr;
        g.options.entropy_fix=fix;
        EulerFluxResult result{};
        require(characteristic_flux(g,0,u,result),"split contact and shear");
        for (unsigned k=0;k<4;++k)
            near(result.flux[k],(k==1 ? 1. : 0.)-.25*fix*basis.sound_speed*(u[k+4]-u[k]));
    }
}

// На концах ребра газ покоится при p=1. Дальняя опора при p=4 удваивает
// спектральный радиус. При ошибочной подстановке βc в ограничитель вместо
// физической скорости поток будет урезан из-за отрицательной пробной плотности.
// Линейный наклон проходит через EBR и через укороченную строку WENO.
void turkel_split_support() {
    using namespace residual_detail;
    Surface face{0,1,0,{1.,0.,0.},1.,4,0,0};
    Geometry g{};
    g.dim=1; g.nodes=3; g.faces=g.edges=1; g.surfaces=&face;
    const ReconstructionIndex offsets[]={0,2,2},nodes[]={0,2};
    const double weights[]={-.05,.05},u[]={1.,0.,2.5, 1.,0.,2.5, 1.,0.,10.};
    const unsigned char orders[]={0,0};
    auto& st=g.stencil;
    st.node_count=3; st.edge_count=1; st.owner_edges=&face;
    st.offsets=offsets; st.nodes=nodes; st.weights=weights;
    const double beta=.1,c=std::sqrt(1.4),speed=2.*beta*c;
    for (bool nonlinear : {false,true}) for (bool roe : {false,true}) {
        st.weno_order=nonlinear ? orders : nullptr;
        g.options=ResidualOptions(ResidualVariables::CharacteristicFlux,
                                  roe ? ResidualSolver::Roe : ResidualSolver::LocalLF,1.4);
        g.options.turkel_min_mach=beta;
        EulerFluxResult result{};
        require(characteristic_flux(g,0,u,result),"Turkel split with remote donor");
        const double x=.25*weights[1]*3./(c*c);
        const double pressure=(roe ? c/beta : speed*(1./(beta*beta)-1.))*x;
        near(result.max_wave_speed,speed);
        near(result.flux[0],pressure);
        near(result.flux[1],1.+.25*weights[1]*3.);
        near(result.flux[2],3.5*pressure+(roe ? 0. : speed*.25*weights[1]*7.5));
    }
}

// Эталон полного шаблона до объединения размерностей. Строки содержат пять
// компонент потока (с дополнением нулями) и скорость волны на наклонном ребре.
void full_split_flux_dimensions() {
    const double expected[2][3][6]={
        {{.18286584170134088,1.3692643047873021,.82647805176069356,0.,0.,1.6153550431947781},
         {.13603356953703316,1.218896490314666,.58566108496517477,.62178610722397076,0.,1.5095197757808194},
         {-.022375485425093128,.95809209424017494,.47586438179568552,-.71758932063850611,-.07904300942310054,1.3550370616600886}},
        {{.19192412787797658,1.3730730901980912,.83372813675543289,0.,0.,1.6153550431947781},
         {.14001313764921314,1.2225700411982308,.59038386416648847,.60797997973940721,0.,1.5095197757808194},
         {-.018848970605502266,.95432311598915065,.47958549407087325,-.72157224286483634,-.0811328088325063,1.3550370616600886}}
    };
    using namespace residual_detail;
    Surface face{2,3,0,{1.,0.5,-0.75},1.,0,0,0};
    const TwoNodeSlope neighbours[]={{1,2,.8},{3,4,1.2},{0,1,.75},{4,5,.9}};
    const unsigned char orders[]={5,5};
    const double epsilon[]={.01,.02};
    Geometry g{};
    g.nodes=6; g.faces=g.edges=1; g.surfaces=&face;
    auto& stencil=g.stencil;
    stencil.node_count=6; stencil.edge_count=1; stencil.owner_edges=&face;
    stencil.weno_order=orders; stencil.weno_epsilon_scale=epsilon;
    stencil.pairs=neighbours; stencil.shared_edge_slopes=true; stencil.central_from_edges=true;
    for (unsigned mode=0; mode<2; ++mode) {
        g.options=ResidualOptions(ResidualVariables::CharacteristicFlux,
                                  mode ? ResidualSolver::Roe : ResidualSolver::LocalLF,1.4);
        stencil.mp5={mode==0,mode==1,true,4.};
        for (unsigned d=1; d<=3; ++d) {
            g.dim=d;
            std::vector<double> field(g.nodes*g.components());
            for (unsigned n=0; n<g.nodes; ++n) {
                double* state=g.node_row(field.data(),n);
                state[0]=1.+.037*n;
                for (unsigned k=1; k<=d; ++k)
                    state[k]=.053*(1+n)*(k%2 ? 1. : -.7)+.035*((k+n)%3);
                state[d+1]=3.+.16*n-.03*(n%2);
            }
            EulerFluxResult result{};
            require(characteristic_flux(g,0,field.data(),result),"full split flux");
            require(result.components==g.components(),"active split components");
            for (unsigned k=0; k<result.components; ++k)
                near(result.flux[k],expected[mode][d-1][k]);
            near(result.max_wave_speed,expected[mode][d-1][5]);
        }
    }
}

// Проверяет ограничение MP на наклонной площадке.
void oblique_mp_limit() {
    for (unsigned d : {2u, 3u}) {
        const double normal[3] = {d == 2 ? .6 : 2./3., d == 2 ? .8 : 1./3., d == 2 ? 0. : 2./3.};
        const double momentum[] = {1., 2., -1.};
        const residual_detail::FaceMomentumAxes axes(d, normal, normal);
        FixedMatrix<double,5,5> slopes = {};
        slopes(residual_detail::CentralSlope, 0) = 1.;
        for (unsigned i=0;i<5;++i) {
            double* row=slopes.row(i);
            for (unsigned j = 0; j < d; ++j)
                row[1+j] = momentum[j];
            row[d+1] = 1.;
        }
        for (bool weno : {false, true}) {
            double left[5] = {}, right[5] = {};
            const Mp5Settings settings = {!weno, weno, true, 1.};
            if (weno) residual_detail::correct_cartesian_pair<true>(axes, slopes, settings, 1., left, right);
            else residual_detail::correct_cartesian_pair<false>(axes, slopes, settings, 1., left, right);
            const double normal_part = euler_detail::dot(d, momentum, normal);
            const double shared = 1. - 1. / std::max(1., std::abs(normal_part));
            for (const double* side : {left, right}) {
                near(side[0], 0.);
                near(side[d+1], shared);
                for (unsigned j = 0; j < d; ++j)
                    near(side[1+j], momentum[j] - (1.-shared)*normal[j]*normal_part);
            }
        }
    }
}

// Поворачиваем сетку, чтобы ни один из плоских координатных импульсов
// нельзя было целиком принять за нормальный или касательный к ребру.
void cartesian_hybrid_limit(unsigned d, int device) {
    MeshData data = aero_test::test_mesh(d).data();
    for (size_t i = 0; i < data.x.size(); ++i) {
        const double x = data.x[i], y = data.y[i];
        data.x[i] = .8*x - .6*y;
        data.y[i] = .6*x + .8*y;
    }
    const Mesh mesh(std::move(data));
    const auto m = mesh.view();
    MedianDual dual(mesh);
    const auto cv = dual.view();
    const auto bc = free_patches(mesh);
    Values u((d+2)*m.node_count);
    for (MeshIndex i = 0; i < m.node_count; ++i) {
        double* node = &u[(d+2)*i];
        node[0] = 1. + .1*std::sin(3*m.x[i] + 4*m.y[i]);
        for (unsigned j = 0; j < d; ++j)
            node[1+j] = .12*std::cos((j+1)*m.x[i] - 5*m.y[i] + 2*m.z[i]);
        node[d+1] = 3. + .2*std::sin(7*m.x[i] + m.y[i]);
    }
    for (auto scheme : {ReconstructionScheme::Mp5, ReconstructionScheme::MPWENO5}) {
        ReconstructionOptions st;
        st.scheme = scheme;
        const auto stencil = prepare_reconstruction(mesh, st);
        for (const char* variables : tested_variables(scheme)) {
            auto options = residual_options(variables, "roe", gamma_gas);
            // Выполняет один вариант текущего численного теста.
            const auto run = [&](double h, int backend) {
                options.mp6_hybrid = h;
                SpatialResidual op(m, cv, stencil, bc, options, backend);
                Result result(u.size(), cv.edge_count, cv.boundary_count);
                evaluate(backend, op, u, result);
                return result;
            };
            const Result base = run(0., device);
            // При h=0 двумерный характеристический MPWENO5 использует на GPU очередь
            // для полных шаблонов. Сверяем результат с обычным обходом рёбер на CPU.
            if (device >= 0)
                compare(base, run(0., -1));
            // Малый положительный h проходит весь гибридный путь. Невязка и
            // скорости распространения должны сходиться к обычной схеме.
            try {
                compare(run(1.e-14, device), base);
            } catch (const std::runtime_error& error) {
                throw std::runtime_error(std::string(error.what()) + " at mp6_hybrid=1e-14, " +
                    std::to_string(d) + "D " + variables + ", scheme=" + std::to_string(static_cast<int>(scheme)));
            }
            const Result full = run(1., device);
            require(full.r != base.r, "No active MP6 correction on the rotated mesh");
            if (device >= 0)
                compare(full, run(1., -1));
        }
    }
}

// Проверяет сохранение однородного состояния пространственным оператором.
void constant_test(unsigned d, int device) {
    const Mesh mesh = aero_test::test_mesh(d);
    const auto m = mesh.view();
    MedianDual dual(mesh);
    const auto cv = dual.view();
    auto bc = free_patches(mesh);
    ReconstructionOptions opts;
    opts.scheme = ReconstructionScheme::Ebr3;
    auto stencil = prepare_reconstruction(mesh, opts);
    Values u((d + 2) * m.node_count);
    for (MeshIndex n = 0; n < m.node_count; ++n) {
        u[(d + 2) * n] = 1;
        u[(d + 2) * n + d + 1] = 3;
        for (unsigned k = 0; k < d; ++k)
            u[(d + 2) * n + 1 + k] = .1 * (k + 1);
    }
    for (const char* vars : {"characteristic", "flux"}) {
        SpatialResidual op(m, cv, stencil, bc, residual_options(vars, "roe", gamma_gas), device);
        Result out(u.size(), cv.edge_count, cv.boundary_count);
        evaluate(device, op, u, out);
        for (double v : out.r)
            near(v, 0);
        require(*std::min_element(out.edge.begin(), out.edge.end()) > 0, "edge speeds");
        require(*std::min_element(out.bc.begin(), out.bc.end()) > 0, "boundary speeds");
        Values varying = u;
        for (size_t i = 0; i < m.node_count; ++i) {
            varying[(d + 2) * i] += 0.15 * std::cos(4 * m.x[i] + 3 * m.y[i] + m.z[i]);
            varying[(d + 2) * i + 1] += 0.2 * std::sin(7 * m.y[i] - 3 * m.x[i]);
        }
        evaluate(device, op, varying, out);
        if (device >= 0) {
            SpatialResidual host(m, cv, stencil, bc, residual_options(vars, "roe", gamma_gas));
            Result expected = out;
            evaluate(-1, host, varying, expected);
            compare(out, expected);
        }
#ifdef _OPENMP
        if (device < 0) {
            const int threads = omp_get_max_threads();
            omp_set_num_threads(1);
            Result serial = out;
            evaluate(-1, op, varying, serial);
            omp_set_num_threads(threads);
            require(out.r == serial.r && out.edge == serial.edge && out.bc == serial.bc,
                    "OpenMP summation order");
        }
#endif
        Values invalid(varying.size(), 0);
        bool rejected = false;
        try {
            evaluate(device, op, invalid, out);
        } catch (const std::domain_error&) {
            rejected = true;
        }
        require(rejected, "invalid state accepted");
        evaluate(device, op, u, out);
        for (double v : out.r)
            near(v, 0);
    }
}
// Проверяет реконструкцию на рёбрах возле входных и выходных границ.
void inlet_outlet_edges(int device) {
    const Mesh mesh = aero_test::test_mesh(2);
    const auto m = mesh.view();
    MedianDual dual(mesh);
    const auto cv = dual.view();
    auto bc = free_patches(mesh);
    ReconstructionOptions opts;
    opts.scheme = ReconstructionScheme::Weno5;
    auto stencil = prepare_reconstruction(mesh, opts);
    for (size_t patch = 0; patch < bc.by_patch.size(); ++patch) {
        const auto& name = mesh.data().patch_names[patch];
        // Эта граница принимает сверхзвуковой поток из начального состояния.
        if (name == "xmin") {
            FreeBoundaryRules rules{};
            rules.superin.use_initial = true;
            bc.by_patch[patch] = bc.add_free(rules);
        }
    }
    Values u(4 * m.node_count);
    for (MeshIndex n = 0; n < m.node_count; ++n) {
        u[4 * n] = 1 + .1 * m.x[n];
        u[4 * n + 1] = u[4 * n] * (3 + .1 * m.y[n]);
        u[4 * n + 2] = .1 * m.x[n];
        u[4 * n + 3] = 2.5 + .3 * m.x[n] + .2 * m.y[n] + .5 * u[4 * n + 1] * u[4 * n + 1] / u[4 * n];
    }
    SpatialResidual op(m, cv, stencil, bc, residual_options("characteristic", "roe", gamma_gas), device);
    Result out(u.size(), cv.edge_count, cv.boundary_count);
    evaluate(device, op, u, out);
    std::vector<bool> boundary_node(m.node_count, false);
    for (MeshIndex i = 0; i < cv.boundary_count; ++i)
        boundary_node[cv.boundary[i].node] = true;
    size_t tangent_edges = 0, interior_to_boundary_edges = 0;
    for (MeshIndex e = 0; e < m.edge_count; ++e) {
        const auto i = m.edge_begin[e], j = m.edge_end[e];
        if (!boundary_node[i] && !boundary_node[j])
            continue;
        if (!stencil.data().weno_order[2 * e] && !stencil.data().weno_order[2 * e + 1])
            continue;
        const double area[] = {cv.edge_areas[e].x, cv.edge_areas[e].y};
        EulerFluxResult expected{};
        require(roe_conservative(2, &u[4 * i], &u[4 * j], area, gamma_gas, &expected) == EulerStatus::Success,
                "inlet/outlet reference flux");
        near(out.edge[e], expected.max_wave_speed);
        if (boundary_node[i] && boundary_node[j])
            ++tangent_edges;
        else
            ++interior_to_boundary_edges;
    }
    require(tangent_edges && interior_to_boundary_edges, "missing inlet/outlet edge coverage");
}
// Проверяет баланс потоков в периодическом кольце.
void ring_test(int device) {
    const Mesh mesh = aero_test::test_mesh(1);
    PeriodicDomain ring(mesh, {{"xmin", "xmax", {1, 0, 0}}});
    const auto g = ring.view();
    ReconstructionOptions opts;
    opts.scheme = ReconstructionScheme::Weno3;
    SpatialResidual op(1, g, ring.prepare(opts), {}, residual_options("characteristic", "roe", gamma_gas),
                       device);
    Values u(3 * g.node_count);
    for (size_t n = 0; n < g.node_count; ++n) {
        u[3 * n] = 1 + .1 * std::sin(6.28 * mesh.view().x[n]);
        u[3 * n + 1] = .4;
        u[3 * n + 2] = 3;
    }
    Result out(u.size(), g.edge_count, 0);
    evaluate(device, op, u, out);
    for (unsigned k = 0; k < 3; ++k) {
        double total = 0;
        for (size_t n = 0; n < g.node_count; ++n)
            total += out.r[3 * n + k];
        near(total, 0);
    }
}
#ifndef AERO_RESIDUAL_NO_TIME_TEST
// Проверяет один шаг задачи Сода с выбранным пространственным оператором.
void sod_step(int device) {
    Mesh mesh = aero_test::test_mesh(1);
    MedianDual dual(mesh);
    const auto cv = dual.view();
    const auto m = mesh.view();
    ReconstructionOptions opts;
    opts.scheme = ReconstructionScheme::FirstOrder;
    SpatialResidual op(m, cv, prepare_reconstruction(mesh, opts), free_patches(mesh),
                       residual_options("characteristic", "lf", 1.4), device);
    Values u(3 * m.node_count);
    for (size_t n = 0; n < m.node_count; ++n) {
        u[3 * n] = m.x[n] < .5 ? 1 : .125;
        u[3 * n + 2] = m.x[n] < .5 ? 2.5 : .25;
    }
    Result out(u.size(), cv.edge_count, cv.boundary_count);
    evaluate(device, op, u, out);
    CflTimestep cfl(m, cv);
    const auto dt = cfl.compute(.4, {out.edge.data(), out.edge.size(), out.bc.data(), out.bc.size()});
    ExplicitIntegrator step(m.node_count, 3, cv.volumes, u.data(),
                            device < 0 ? ExplicitBackend::Cpu : ExplicitBackend::Cuda,
                            device < 0 ? 0 : device);
    step.step(ExplicitScheme::Euler, 0, dt.dt, [&](double, const ExplicitField& f, double* r) {
        const double actual = op.assemble_cfl(f.values, f.values, r, f.volumes, .4, f.stream);
        require(actual == dt.dt, "Sod CFL differs from reduction of the exported speeds");
    });
    const auto next = step.state();
    require(next != u, "Sod jump must evolve");
    for (size_t i = 0; i < next.size(); ++i)
        near(next[i], u[i] - dt.dt * out.r[i] / cv.volumes[i / 3]);
}
#endif
}
// Запускает проверки модуля и возвращает ненулевой код при ошибке.
int main(int argc, char** argv) {
    try {
        local_rate_limit_test();
        stencil_rates_test();
        steady_step_spread_test();
        signed_surface_balance();
        local_steady_cfl();
        adaptive_steady_step();
        basis_test();
        face_normal_dimensions();
        first_order_side_flux();
        trace_limiter_test();
        shared_characteristic_mp5();
        shared_mpweno_traces();
        compact_linear_indices();
        compact_geometry_indices();
        split_ebr_geometry();
        compact_stencil_rows();
        relative_stencil_rows();
        weno_flux_dimensions();
        split_entropy_fix();
        turkel_split_support();
        full_split_flux_dimensions();
        oblique_mp_limit();
        const int devices = ReconstructionContext::cuda_device_count();
        if (argc > 1 && aero_test::require_gpu_argument(argv[1]))
            require(devices > 0, "GPU device required");
        for (int dev = -1; dev < devices; ++dev) {
#ifdef AERO_WITH_KOKKOS_GPU
            if (dev>=0) frozen_roe_flux_bits(dev);
#endif
            partition_cfl_result(dev);
#ifndef AERO_RESIDUAL_NO_TIME_TEST
            sod_step(dev);
#endif
            mixed_face_list(dev);
            edge_modes(dev);
            ring_test(dev);
            inlet_outlet_edges(dev);
            constant_test(2, dev);
            constant_test(3, dev);
            cartesian_hybrid_limit(2, dev);
            cartesian_hybrid_limit(3, dev);
            std::cout << "Residual tests passed: " << (dev < 0 ? "CPU" : "GPU " + std::to_string(dev))
                      << "\n";
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
