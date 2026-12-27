#include "../aero/partition_operator.h"
#include "bdf1_linear_system.h"
#ifdef AERO_HAS_ROTATION
#include "../rotation/sliding_operator.h"
#include "../reconstruction/stencil_builder.h"
#endif
#include "../../tests/test_field.h"
#include <cmath>
#include <iostream>

namespace {
using namespace aero;
using implicit::BdfLinearSystem;
using Vector = std::vector<double>;

#ifdef AERO_HAS_ROTATION
// Два треугольника делят сторону x+y=1. Только нулевой ранг задаёт
// запросы. На общей стороне должен победить удалённый треугольник
// с меньшим 64-битным номером, даже когда локальная ячейка найдена первой.
void check_ray_donors(const Processes& world,int device) {
    using namespace rotation::sliding;
    if (world.size<2) return;
    rotation::InputBlock block{};
    block.axis=axial;
    Grid g(block);
    g.device=device>=0;
    g.dim=2;
    g.omega={1.,0.};
    g.phase={0.,0.};
    std::vector<Layer> layers(2);
    auto& l=layers.front();
    layers.back().count=3;
    MeshPartition part;
    MeshData mesh;
    mesh.dimension=2;
    mesh.x=world.rank?Vector{1.,0.,1.}:Vector{0.,1.,0.};
    mesh.y=world.rank?Vector{1.,1.,0.}:Vector{0.,0.,1.};
    mesh.z.assign(3,0.);
    mesh.face_nodes.offsets={0,2,4,6};
    mesh.face_nodes.indices={0,1,1,2,2,0};
    mesh.cell_faces.offsets={0,3};
    mesh.cell_faces.indices={0,1,2};
    mesh.cell_face_orientation={1,1,1};
    mesh.boundary_faces={0,1,2};
    mesh.boundary_patch={0,0,0};
    mesh.patch_names={"outer"};
    g.nodes.resize(7);
    for (unsigned j=0;j<3;++j) g.nodes[j].x={{mesh.x[j],mesh.y[j],0.}};
    part.mesh=Mesh(std::move(mesh));
    part.node_owners.assign(3,world.rank?1:0);
    part.cells={(MeshIndex(1)<<35)+MeshIndex(!world.rank)};
    aero::detail::EdgeRays rays;
    layers.back().extend(g,block,part,true,rays,ReconstructionOptions{},world);
    if (!world.rank) {
        l.joins.push_back({{0,.125,1.,0.,period(),-1.,1.},1,1});
        l.selected={0,1,2,3};
        for (double a:{.25,.5,.75,2.}) {
            const auto j=l.samples.size();
            l.samples.push_back({{{a,a,0.}},0,0,3+j});
            l.choices.push_back({j,j+4,j,j+1});
        }
    }
    finish_rays(g,layers,world);
    // На четверти оборота все цели выходят за квадрат. После обратного
    // поворота должен восстановиться в том числе маршрут удалённых ответов.
    for (double t:{0.,period()/4.,0.}) {
        Usage stats;
        check_rays(g,layers,t,world,stats);
        world.local([&]{
            const unsigned good=world.rank || t!=0.?0u:3u;
            aero_test::require(stats.used==good && stats.fallback==l.choices.size()-good,
                               "Ray projection and fallback after a quarter turn");
        });
    }
    freeze_rays(g,layers,world);
    world.local([&]{
        if (!world.rank)
            aero_test::require(l.selected==std::vector<MeshIndex>({4,5,6,3}),
                               "Frozen selection after moving ray targets");
    });
    for (double scale:{1.,2.}) {
        Vector marks(7,0.);
        marks[0]=scale*(world.rank+1);
        marks[6]=-1.;
        ray_growth(g,layers,world,marks);
        world.local([&]{
            if (!world.rank)
                aero_test::require(marks[3]==scale && marks[4]==2.*scale && marks[5]==2.*scale &&
                                   marks[6]==-1.,"Ray ownership, missing donor and frozen route");
        });
    }
}

// Проверяет на исполнителе ранга смену связей, адреса за пределами 32 бит,
// несколько блоков с одинаковыми номерами и стабильность длинных списков.
void check_sliding_numbers(const Processes& world,int device) {
    using namespace rotation::sliding;
    if (world.size<2) return;
    const int peer=(world.rank+1)%world.size;
    const int previous=(world.rank+world.size-1)%world.size;
    const auto node=[](int owner,unsigned block,MeshIndex id)->Address {
        return {(MeshIndex(1)<<35)+10000*MeshIndex(owner)+id,block,owner};
    };
    std::vector<Address> nodes;
    for (MeshIndex i=0;i<320;++i) nodes.push_back(node(world.rank,0,i));
    nodes.push_back({0,0,-1});
    nodes.push_back(node(world.rank,1,1));
    nodes.push_back(node(peer,0,9));
    const auto fixed=nodes.size();
    ColumnIndex index;
    world.local([&]{index.bind(nodes,fixed,device>=0);});
    for (unsigned phase:{0u,1u,0u}) {
        world.local([&]{
            std::vector<Endpoints> pairs;
            std::vector<Position> local;
            for (MeshIndex i=0;i<1024;++i)
                pairs.push_back({node(world.rank,1,1),node(peer,0,10+(i+phase)%300)});
            pairs.push_back({node(world.rank,0,1),node(peer,0,9)});
            pairs.push_back({node(world.rank,0,1),node(peer,1,1)});
            index.number(world,pairs,local,nodes);
            aero_test::require(nodes.size()==fixed+301 && local.back().column==fixed+300 &&
                               local[1024].column==322,"Fixed and extra sliding columns");
            for (MeshIndex i=0;i<1024;++i) {
                const auto p=local[i];
                aero_test::require(p.row==321 && p.column==fixed+i%300 &&
                    same_node(nodes[p.column],pairs[i].column),"First occurrence of a sliding column");
            }
        });
        const auto plan=node_transfers(world,nodes,5,device>=0?5u:0u,&index);
        world.local([&]{
            const auto& in=plan.imports[peer];
            const auto& out=plan.exports[previous];
            aero_test::require(in.size()==302 && out.size()==302 && in[0]==322 &&
                               out[0]==9 && out.back()==321,"MPI sliding owner keys");
            for (MeshIndex k=0;k<300;++k)
                aero_test::require(in[k+1]==fixed+k && out[k+1]==10+(k+phase)%300,
                                   "Stable order of requests across tiles");
        });
    }
}
#endif

// Выборка из поля на цельной сетке, сначала в нумерацию раздела, затем в нумерацию его строк.
Vector select_nodes(const Vector& field, const std::vector<MeshIndex>& nodes, unsigned width) {
    Vector selected(nodes.size() * width);
    for (size_t k = 0; k < nodes.size(); ++k)
        std::copy_n(field.data() + nodes[k]*width, width, selected.data() + k*width);
    return selected;
}

// Прогоняет тот же план порций в обычной памяти. Настоящие вызовы MPI
// позволяют проверить разные границы порций без CUDA-aware библиотеки.
// Локальная работа должна выполняться один раз даже при нескольких соседях.
void check_exchange_windows(const Processes& world) {
    if (world.size<2) return;
    DoubleExchange plan(world.size);
    std::vector<int> peers;
    for (int p=0;p<world.size;++p) if (p!=world.rank) {
        peers.push_back(p);
        plan.send[p].count=1+(2*world.rank+p)%3;
        plan.receive[p].count=1+(2*p+world.rank)%3;
    }
    const auto value=[](int from,int to,std::size_t k){return double(from*1000+to*10+k);};
    for (unsigned round=0;round<2;++round) {
        std::vector<double> memory(3+(world.rank+round)%4);
        int calls=0;
        const auto compute=[&]{++calls;};
        ExchangeWork task(compute);
        bool correct=true;
        for (std::size_t first=0;first<2*peers.size();) {
            const auto part=plan.window(peers,world.rank,first,memory.data(),memory.size());
            const auto visit=[&](bool pack) {
                std::size_t pos=0;
                for (auto i=part.first;i<part.last;++i) {
                    const auto p=peers[i/2];
                    const auto send=part.sending(i,p);
                    const auto count=(send?plan.send:plan.receive)[p].count;
                    for (std::size_t j=0;j<count;++j,++pos) if (pack==send) {
                        if (pack) memory.at(pos)=value(world.rank,p,j);
                        else correct=correct && memory.at(pos)==value(p,world.rank,j);
                    }
                }
            };
            visit(true);
            plan.during(peers,part,task);
            visit(false);
            first=part.last;
        }
        task.check();
        world.local([&]{aero_test::require(correct && calls==1,"MPI windows and single overlap");});
    }
}

// Ранг с отказом не должен оставлять у соседа незакрытых запросов.
// Следующий обмен по тому же тегу проверяет отсутствие старых сообщений.
void check_exchange_failures(const Processes& world,int device) {
    if (world.size<2) return;
    const auto peer=(world.rank+1)%world.size;
    PartitionTransfers plan(world.size,1);
    plan.imports[peer]={1};
    plan.resolve<MeshIndex>(world,[](MeshIndex){return MeshIndex(0);},[](MeshIndex i){return i;});
    const bool gpu=device>=0;
    aero_test::TestField field(device,2);
    world.local([&]{
        plan.allocate(gpu);
#ifdef AERO_WITH_KOKKOS_GPU
        if (gpu) plan.prepare_gpu();
#endif
        field.set(Vector{double(world.rank),-1.});
    });
    const auto fail=[&]{if (world.rank==0) throw std::runtime_error("intentional overlap failure");};
    bool caught=false;
    try {plan.overlap(world,{1,field.data(),nullptr},gpu,fail);}
    catch (const std::runtime_error& e) {caught=std::string(e.what()).find("intentional overlap failure")!=std::string::npos;}
    world.local([&]{
        aero_test::require(caught,"MPI field overlap error propagation");
        field.set(Vector{double(world.rank+10),-1.});
    });
    plan.transfer(world,{1,field.data(),nullptr},gpu);
    world.local([&]{aero_test::require(field.read()[1]==peer+10,"MPI reuse after failure");});
    Processes::Messages packets(world.size);
    packets[peer]="old";
    ExchangeWork error(fail);
    caught=false;
    try {world.exchange(packets,&error);}
    catch (const std::runtime_error& e) {caught=std::string(e.what()).find("intentional overlap failure")!=std::string::npos;}
    world.local([&]{aero_test::require(caught,"MPI message overlap error propagation");});
    caught=false;
    try {world.pack_exchange([&](Processes::Messages& out){out[peer]="discard";fail();});}
    catch (const std::runtime_error& e) {caught=std::string(e.what()).find("intentional overlap failure")!=std::string::npos;}
    world.local([&]{aero_test::require(caught,"MPI packing failure before count exchange");});
    packets[peer]="new";
    const auto response=world.exchange(packets);
    const auto sender=(world.rank+world.size-1)%world.size;
    world.local([&]{aero_test::require(response[sender]=="new","MPI messages after failure");});
    int calls=0;
    const auto empty=[&]{++calls;};
    ExchangeWork idle(empty);
    world.exchange(Processes::Messages(world.size),&idle);
    world.local([&]{aero_test::require(calls==1,"Empty MPI exchange still runs local work");});
}

// Служебная запись для проверки обратного сбора и порядка повторных индексов.
struct Contributions {
    unsigned code; // Десятичные цифры в порядке поступления записей.
    // Дописывает цифру из входящего сообщения без перестановки слагаемых.
    void add(const Contributions& other,double,unsigned) {code=10*code+other.code;}
};

// Проверяет один план для газа, скаляра и обратных вкладов. При одностороннем
// обмене нулевой ранг только получает, первый только передаёт, остальные пусты.
void check_transfers(const Processes& world,int device,bool one_way) {
    const bool gpu=device>=0;
    const int peer=(world.rank+1)%world.size;
    const bool receive=!one_way || world.rank==0;
    const bool send=!one_way || world.rank==1;
    PartitionTransfers plan(world.size,5);
    if (receive) plan.imports[peer]={2,3,4,5};
    // Два узла владельца запрашиваются в порядке 1,0,1,0. В газе
    // пакет превышает 128 байт, скаляр проверяет короткую пересылку.
    plan.resolve<MeshIndex>(world,[](MeshIndex i){return (i+1)%2;},[](MeshIndex i){return i;});
    world.local([&]{
        plan.allocate(gpu);
#ifdef AERO_WITH_KOKKOS_GPU
        if (gpu) plan.prepare_gpu();
#endif
        const auto bytes=plan.bytes();
        aero_test::require(bytes.sent==(send?160u:0u) && bytes.received==(receive?160u:0u),
                           "MPI layout byte counts");
    });
    // Отказ владельца до упаковки не должен оставить получателя
    // в ожидании. На том же плане сразу повторяем штатную передачу.
    if (world.size>1) {
        aero_test::TestField field(device,6);
        field.set(Vector(6,1.));
        const auto fail=[&]{if (world.rank==1) throw std::runtime_error("export preparation failed");};
        const auto idle=[]{};
        PartitionTransfers::ExchangeStage stage(fail,idle);
        bool caught=false;
        try { plan.overlap(world,{1,field.data(),nullptr},gpu,idle,nullptr,false,{},&stage); }
        catch (const std::runtime_error& e) {
            caught=std::string(e.what()).find("export preparation failed")!=std::string::npos;
        }
        world.local([&]{aero_test::require(caught,"MPI export failure on every rank");});
    }
    for (unsigned width:{1u,5u,1u,5u}) {
        aero_test::TestField field(device,6*width);
        Vector initial(6*width,-1.);
        for (unsigned k=0;k<2*width;++k) initial[k]=world.rank*100+k;
        field.set(initial);
        unsigned calls=0;
        const auto prepare=[&]{calls=1;};
        const auto check=[&]{calls=10*calls+3;};
        PartitionTransfers::ExchangeStage stage(prepare,check);
        MpiProfile profile(world.rank);
        plan.overlap(world,{width,field.data(),nullptr},gpu,[&]{calls=10*calls+2;},
                     nullptr,false,{},&stage);
        profile.finish();
        world.local([&]{aero_test::require(profile[MpiProfile::Check].calls==1,"one check per halo exchange");});
        world.local([&]{aero_test::require(calls==123,"MPI stage order on every rank");});
        std::vector<Contributions> parts={{0},{0},{1},{2},{3},{4}};
        if (width==5) plan.collect(world,parts,3);
        world.local([&] {
            const auto& actual=field.read();
            for (unsigned i=0;i<6;++i) for (unsigned k=0;k<width;++k) {
                const double expected=i<2 || !receive?initial[i*width+k]:peer*100+((i+1)%2)*width+k;
                aero_test::require(actual[i*width+k]==expected,"MPI gas and scalar field reuse");
            }
            if (width==5) aero_test::require(parts[0].code==(send?24u:0u) && parts[1].code==(send?13u:0u),
                                              "MPI reverse contributions in request order");
        });
        std::vector<unsigned char> flags={9,7,0,0,0,0};
        plan.update(world,flags);
        world.local([&] {
            aero_test::require(flags[2]==(receive?7:0) && flags[5]==(receive?9:0),"MPI byte records");
        });
    }
}

// Исправная норма требует одной редукции. Проверяем, что при одновременном
// NaN и отказе на разных рангах все получают диагностику и продолжают обмен.
void check_reduction_failure(const Processes& world,const implicit::Partition& part) {
    MpiProfile profile(world.rank);
    const auto value=part.maximum_norm([&]{return double(world.rank);});
    profile.finish();
    world.local([&]{
        aero_test::require(value==world.size-1 && !profile[MpiProfile::Check].calls &&
            profile[MpiProfile::Collective].calls==1,"single MPI norm reduction");
    });
    bool caught=false;
    try {
        part.maximum_norm([&] {
            if (world.rank==1) throw std::runtime_error("local norm failed");
            return std::numeric_limits<double>::quiet_NaN();
        });
    } catch (const std::runtime_error& e) {
        caught=std::string(e.what()).find("rank 1: local norm failed")!=std::string::npos;
    }
    world.local([&]{aero_test::require(caught,"MPI norm error propagation");});
}

// Сравнивает результаты двух реализаций или представлений с заданным допуском.
void compare(const Processes& world, const char* mesh_path, const char* archive, const std::vector<int>& devices) {
    const bool gpu = !devices.empty();
    const auto part = load_partition(archive, world);
    const auto mesh = Mesh::read(mesh_path);
    MedianDual whole_dual(mesh), local_dual(part.mesh);
    const auto whole = whole_dual.view(), local = local_dual.view();
    const unsigned width = whole.dimension + 2;
    BoundaryPatches patches;
    patches.by_patch.resize(part.physical_patches);
    const auto physics = residual_options("characteristic", "lf", 1.4);
    ReconstructionOptions options;
    options.scheme = ReconstructionScheme::FirstOrder;
    SpatialResidual reference(mesh.view(), whole, prepare_reconstruction(mesh, options), patches, physics);
    BdfLinearSystem serial(reference);
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu) select_partition_gpu(world, devices);
#else
    if (gpu) throw std::invalid_argument("GPU matrix test requires a Kokkos GPU build");
#endif
    PartitionOperator op(part, local, nullptr, patches, physics, ResidualFrame{}, world, nullptr, gpu, false);
    op.connect(gpu, true);
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu) world.local([&] {
        GpuMemoryFit fit;
        fit.budget = std::numeric_limits<MeshIndex>::max();
        implicit::NewtonSettings settings;
        settings.csgs=true;
        op.reserve_gpu(false, fit, &settings);
        aero_test::require(!fit.failed, "GPU memory for matrix test");
        op.layout_gpu(false);
    });
#endif
    const auto grid = op.linear_grid();
    check_reduction_failure(world,grid.partition);
    check_exchange_windows(world);
    check_exchange_failures(world,grid.device);
    check_transfers(world,grid.device,false);
    check_transfers(world,grid.device,true);
#ifdef AERO_HAS_ROTATION
    check_sliding_numbers(world,grid.device);
    check_ray_donors(world,grid.device);
#endif
    BdfLinearSystem distributed(grid.host, grid.active, grid.device, grid.partition);
    Vector state(whole.node_count * width), direction(state.size()), product(state.size());
    for (MeshIndex i = 0; i < whole.node_count; ++i) {
        state[i*width] = i % 2 ? 1. : 1.4;
        state[i*width + 1] = .2;
        state[i*width + width-1] = 2.8;
    }
    for (MeshIndex k = 0; k < direction.size(); ++k) direction[k] = std::cos(.17 * static_cast<double>(k));
    const auto local_direction = select_nodes(direction, part.nodes, width);
    const auto expected_x = select_nodes(local_direction, op.owned, width);
    aero_test::TestField u(grid.device, local.node_count * width), v(grid.device, local.node_count),
                         x(grid.device, expected_x.size()), b(grid.device, expected_x.size());
    u.set(select_nodes(state, part.nodes, width));
    if (local.node_count) v.set(Vector(local.volumes, local.volumes + local.node_count));
    for (bool roe : {false,true}) for (bool simplified : {false, true}) {
        // Проверяем каждую собственную строку. Ошибка знака на стыке проявится даже тогда,
        // когда финальные поля скрывают её за счёт дополнительных итераций Ньютона.
        const double dt = .013;
        implicit::MatrixSettings settings;
        settings.roe = settings.csgs = roe;
        settings.simplified_jacobian = simplified;
        serial.assemble(state.data(), nullptr, whole.volumes, dt, settings);
        serial.apply(direction.data(), product.data());
        const auto expected_b = select_nodes(select_nodes(product, part.nodes, width), op.owned, width);
        distributed.assemble(u.data(), nullptr, v.data(), dt, settings);
        x.set(expected_x);
        distributed.apply(x.data(), b.data());
        double maximum = 0.;
        const auto& image = b.read();
        for (size_t k = 0; k < image.size(); ++k) maximum = std::max(maximum, std::abs(image[k] - expected_b[k]));
        maximum = world.reduce_double(maximum, true);
        aero_test::require(maximum < 1.e-12, "distributed A*x differs from the whole mesh");
        // Правая часть построена однопроцессной матрицей. Истинную невязку решения
        // проверяем дополнительным умножением после выхода из BiCGSTAB.
        b.set(expected_b);
        implicit::LinearTolerance tol;
        tol.relative = 1.e-11;
        const auto solved = distributed.solve(b.data(), x.data(), tol);
        aero_test::require(solved.status == implicit::LinearStatus::Converged, "distributed BiCGSTAB did not converge");
        distributed.apply(x.data(), b.data());
        const auto& ax = b.read();
        double error = 0.;
        for (size_t k = 0; k < ax.size(); ++k) error = std::max(error, std::abs(ax[k] - expected_b[k]));
        error = world.reduce_double(error, true);
        b.set(expected_b);
        const double scale = distributed.infinity_norm(b.data());
        aero_test::require(error <= tol.relative*scale && std::abs(error-solved.residual_norm) < 1.e-14*scale,
                           "incorrect true residual of the distributed system");
        if (!world.rank) std::cout << "MPI A*x max difference = " << maximum << ", linear relative residual = "
                                  << error/scale << ", Roe/CSGS = " << roe << ", simplified = " << simplified << '\n';
    }
}
}

// Запускает проверки модуля и возвращает ненулевой код при ошибке.
int main(int argc, char** argv) {
    aero::Processes world(argc, argv);
    try {
        if (argc < 3 || world.size < 2) throw std::invalid_argument("Expected mesh and MPI archive");
        std::vector<int> devices;
        for (int i = 3; i < argc; ++i) devices.push_back(std::stoi(argv[i]));
        compare(world, argv[1], argv[2], devices);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
