#include "../transport.h"
#include "../convection.h"
#include "sa_gradient_test.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../../../tests/device_cases.h"
#include "../../../tests/device_test_buffer.h"
#endif
#include "../../../tests/test_checks.h"
#include <cstring>
#include <iostream>
#include <vector>
using namespace aero::turbulence;
// На каждом исполнителе отдельными запусками считаем прежнюю и обновлённую строки.
// Сравниваем и знак нуля. Поля физического состояния меняются с номером примера.
void test_node_production_frequency(bool device) {
    using namespace aero::turbulence::test;
    constexpr unsigned samples=257;
    bool correct=true;
    const double GradientSample::*columns[]={&GradientSample::frequency,&GradientSample::grid_length,
        &GradientSample::gradient_norm,&GradientSample::rate,&GradientSample::diagonal};
    const char* names[]={"frequency","grid_length","gradient_norm","rate","diagonal"};
    for (unsigned dimension=1;dimension<=3;++dimension) {
        std::vector<GradientSample> previous(samples),current(samples);
        for (unsigned mode=0;mode<2;++mode) {
#ifdef AERO_WITH_KOKKOS_GPU
            if (device) {
                aero_test::DeviceBuffer<GradientSample> rows(samples);
                const char* error=aero::device_tests::sa_gradient_rows(mode,dimension,samples,rows.data);
                if (error) throw std::runtime_error(error);
                rows.download(current.data(),samples);
            } else
#else
            (void)device;
#endif
            for (unsigned k=0;k<samples;++k) current[k]=evaluate_gradient(mode,dimension,k);
            if (mode==0) {
                previous=current;
                if (dimension>1) aero_test::require(current.front().frequency!=0.,"DDES nonzero test frequency");
            } else for (unsigned column=0;column<5;++column) {
                unsigned different=0;
                for (unsigned k=0;k<samples;++k)
                    if (aero::double_bits(previous[k].*columns[column])!=aero::double_bits(current[k].*columns[column]))
                        ++different;
                if (different) {
                    correct=false;
                    std::cerr << "SA gradient bits, GPU=" << device << ", dimension=" << dimension
                              << ", mode=" << mode << ", " << names[column] << " differs in " << different << " rows\n";
                }
            }
        }
    }
    aero_test::require(correct,"DDES/SA gradient mismatch");
    // У неявной схемы предыдущий слой нужен BDF. При пропуске фильтра готовой частоты нет.
    aero::viscosity::Operator filter{};
    double previous=0.,reference=0.;
    DdesPoint point{};
    filter.c_des=1.;
    filter.sa.active=filter.node_scale.active=true;
    filter.sa.ddes=&point;
    filter.sa.previous=&previous;
    filter.sa.frequency=&reference;
    aero_test::require(!filter.explicit_ddes_frequency(),"DDES BDF history");
    filter.sa.frequency=nullptr;
    filter.skip_ddes_filter=true;
    aero_test::require(!filter.explicit_ddes_frequency(),"DDES skipped filter");
}
// Проверяет сборку одного узла по нескольким плиткам разной длины.
// Последняя содержит один элемент. Узел встречается дважды в каждом элементе
// с четырьмя и более вершинами, как при периодическом отождествлении.
void test_diffusion_tiles() {
    using namespace aero::viscosity;
    constexpr unsigned count=6, capacity=3;
    const unsigned sizes[count]={2,3,4,5,6,8};
    Cell cells[count]{};
    Cell32 packed[count]{};
    double heat[28*count]{},working[8]{},mean[count]{};
    aero::MeshIndex incidence[2*count]{},offsets[2]{};
    unsigned starts[count+1]{};
    for (unsigned e=0;e<count;++e) {
        auto& cell=cells[e];
        cell.count=sizes[e];
        cell.first_pair=28*e;
        mean[e]=.25*(e+1);
        for (unsigned j=0;j<cell.count;++j) {
            cell.node[j]=j==2 && cell.count>=4 ? 0u : j;
            if (!cell.node[j]) incidence[offsets[1]++]=8*e+j;
        }
        for (unsigned k=0;k<cell.count*(cell.count-1)/2;++k)
            heat[cell.first_pair+k]=.125*(static_cast<int>((k+e)%7)-3);
        starts[e+1]=static_cast<unsigned>(offsets[1]);
        packed[e]=Cell32::pack(cell);
    }
    aero::viscosity::Operator g{};
    Gradient scratch[8*capacity]{};
    double rate=0.,diagonal=0.,frequency=0.;
    g.gradient_cache=scratch;
    g.offsets=offsets;
    g.incidence=incidence;
    g.stencil.pair_heat=heat;
    g.sa.w=working;
    g.sa.rate=&rate;
    g.sa.diagonal=&diagonal;
    g.sa.diffusion.element_mean=mean;
    g.c_des=.65;
    g.node_scale.active=g.material_in_rows=g.sa.active=true;
    g.sa.previous=&frequency;
    g.gradient_tile_count=3;
    aero_test::require(g.stages_sa_diffusion(),"DDES tile eligibility");
    g.sa.frequency=&frequency;
    aero_test::require(!g.stages_sa_diffusion(),"implicit SA must keep its own history");
    g.sa.frequency=nullptr;
    g.gradient_tile_count=0;
    aero_test::require(!g.stages_sa_diffusion(),"SA without gradient tiles");
    g.gradient_tile_count=3;
    for (bool narrow : {false,true}) for (bool cfl : {true,false}) {
        g.cells=narrow ? CellTable(packed) : CellTable(cells);
        g.collect_cfl=cfl;
        Transport direct{};
        direct.cells=g.cells;
        direct.shared_geometry=g.stencil;
        direct.sa=g.sa;
        direct.filter=g.nodal_filter();
        direct.collect_cfl=cfl;
        direct.heat_to_diffusion=.5;
        // Повторная попытка меняет поле, а частичная сумма должна начаться заново.
        for (unsigned attempt=0;attempt<2;++attempt) {
            rate=diagonal=-99.;
            for (unsigned i=0;i<8;++i) working[i]=.125*(i+1)*(i+1+attempt);
            double reference=0.,limit=0.;
            direct.diffuse_from_aes(0,working[0],reference,limit);
            const unsigned boundary[]={0,3,5,6};
            for (unsigned t=0;t<3;++t) {
                const DiffusionTile tile{scratch,boundary[t]};
                for (unsigned k=0;k<8*(boundary[t+1]-boundary[t]);++k)
                    tile.prepare(g,k,direct.heat_to_diffusion);
                tile.accumulate(g,{0,starts[boundary[t]],starts[boundary[t+1]]});
            }
            aero_test::require(rate==reference && diagonal==limit,"tiled SA diffusion and CFL");
        }
    }
}

// Вершины 0 и 2 принадлежат одному периодическому узлу. Его собственная
// пара исключается, остальные связи имеют разные знаки или нулевой вес.
void test_shared_diffusion() {
    aero::viscosity::Cell cell{};
    cell.count=4;
    cell.node[1]=1;
    cell.node[3]=2;
    const double heat[]={-2.,17.,1.,0.,3.,-1.};
    const aero::MeshIndex offsets[]={0,2}, incidence[]={0,2};
    double w[]={2.,5.,8.}, mean=2.;
    Transport t{};
    t.cells=&cell;
    t.shared_geometry.pair_heat=heat;
    t.heat_to_diffusion=.5;
    t.filter.offsets=offsets;
    t.filter.incidence=incidence;
    t.sa.w=w;
    t.sa.diffusion.element_mean=&mean;
    double rate=0., diagonal=0.;
    t.add_volume_diffusion<false>(0,w[0],rate,diagonal);
    aero_test::require(rate==6. && diagonal==4.,"SA diffusion from signed AES coefficients");
    // Проверяем (А.3) при трёх разных плотностях, включая периодическую копию узла 0.
    aero::viscosity::Gas gas[3]{};
    gas[0].density=2.; gas[1].density=3.; gas[2].density=7.;
    t.gas_nodes=gas;
    cell.inverse_count=.25;
    double molecular=1., volume=3., inverse_wall=0., result=0., cfl=0.;
    View::Material material{1.,0.,0.};
    const aero::ReconstructionIndex empty[]={0,0};
    t.gas_faces.offsets=empty;
    t.volume=&volume;
    t.sa.inverse_distance=&inverse_wall;
    t.sa.rate=&result; t.sa.diagonal=&cfl;
    t.sa.nodal_material=&material;
    t.sa.diffusion.molecular_mean=&molecular;
    t.refresh_diffusivity(0);
    const double dynamic_mean=1.+(2.*2.+3.*5.+2.*2.+7.*8.)/4.;
    t.dim=1;
    t.assemble_sa_row<false,false,false,true>(0,false);
    aero_test::require(mean==dynamic_mean && std::abs(result-3.*dynamic_mean/(2.*3.))<1.e-14,
                       "SA diffusion: dynamic cell coefficient, inverse nodal density");
}
// У одного ребра задаём разные приращения слева и справа. Смена знака расхода
// должна выбрать другую сторону, в том числе при локальном понижении порядка.
void test_sa_convection() {
    using aero::ReconstructionIndex;
    const ReconstructionIndex offsets[] = {0,2,4}, nodes[] = {0,1,0,1}, owners[] = {0,1};
    const double weights[] = {-1,1,-.5,.5};
    aero::ReconstructionStencilView stencil{};
    stencil.edge_count = 1;
    stencil.node_count = 2;
    stencil.offsets = offsets;
    stencil.nodes = nodes;
    stencil.weights = weights;
    stencil.row_owner = owners;
    double w[] = {4,6};
    aero::residual_detail::Surface face{};
    face.end = 1;
    aero::EulerFluxResult gas{};
    double result = 0.;
    const SaEdgeConvection edge{stencil,&face,nullptr,&gas,w,&result,1.,0.,nullptr};
    // Вычисляет эталонный поток SA для проверки конвективного оператора.
    const auto flux = [&](double mass, unsigned char mask) {
        gas.flux[0] = mass;
        face.use_nodal_traces = mask;
        edge(0);
        return result;
    };
    aero_test::require(flux(2.,0)==2. && flux(-2.,0)==1., "SA upwind side and orientation");
    aero_test::require(flux(2.,2)==0. && flux(-2.,2)==1., "SA first order on the left");
    aero_test::require(flux(2.,4)==2. && flux(-2.,4)==0., "SA first order on the right");
    aero_test::require(flux(2.,1)==0. && flux(-2.,1)==0., "SA open boundary nodal stencil");
    // На пересекающем ребре EBR использует только донора даже при нулевом общем весе.
    face.outside_zone=1;
    face.use_nodal_traces=0;
    gas.flux[0]=2.;
    const SaEdgeConvection blended{stencil,&face,nullptr,&gas,w,&result,0.,0.,nullptr};
    blended(0);
    aero_test::require(result==2., "SA zone overrides EBR blending");
    face.outside_zone=0;
    w[0] = w[1];
    aero_test::require(flux(2.,0)==0. && flux(-2.,0)==0., "constant SA field");
    w[0] = 0.;
    aero_test::require(flux(2.,0)==0., "no SA outflow from an empty donor");
    w[0] = .125;
    aero_test::require(flux(2.,0)==.25, "bound on additional outflow");

    // Полный шаблон MP5 берёт дальний наклон со стороны донора.
    const ReconstructionIndex starts[]{0,2,4,6,8,10,12,14,16};
    const ReconstructionIndex anchors[]{2,1,3,0,2,3,1,4}, mp_owners[]{2,3};
    ReconstructionIndex support[16];
    double slope_weights[16];
    for (unsigned row=0; row<8; ++row) {
        support[2*row]=anchors[row];
        support[2*row+1]=anchors[row]+1;
        slope_weights[2*row]=-1.;
        slope_weights[2*row+1]=1.;
    }
    const unsigned char orders[]{5,5};
    const double epsilon[]{1.e-6,1.e-6}, profile[]{1.,1.2,1.45,1.8,2.4,3.1};
    face.begin=2; face.end=3; face.use_nodal_traces=0;
    stencil.node_count=6;
    stencil.row_owner=mp_owners;
    stencil.weno_order=orders;
    stencil.weno_epsilon_scale=epsilon;
    stencil.slope_offsets=starts;
    stencil.slope_nodes=support;
    stencil.slope_weights=slope_weights;
    stencil.mp5.enabled=true;
    stencil.mp5.alpha=4.;
    const SaEdgeConvection mp{stencil,&face,nullptr,&gas,profile,&result,1.,0.,nullptr};
    gas.flux[0]=2.;
    mp(0);
    aero_test::require(std::abs(result-aero::mp5::increment(.2,.25,.35,.6,4.))<1.e-14,"left MP5 SA flux");
    gas.flux[0]=-2.;
    mp(0);
    aero_test::require(std::abs(result-aero::mp5::increment(.7,.6,.35,.25,4.))<1.e-14,"right MP5 SA flux");
    // Проверяем высокопорядочный перенос SA на том же ребре при обоих знаках расхода.
    for (double mass : {-2.,2.}) {
        gas.flux[0]=mass;
        stencil.mp5.weno=true;
        stencil.mp5.correction=false;
        const SaEdgeConvection external{stencil,&face,nullptr,&gas,profile,&result,1.,0.,nullptr};
        external(0);
        const double reference=result;
        stencil.mp5.correction=true;
        face.outside_zone=1;
        const SaEdgeConvection hybrid{stencil,&face,nullptr,&gas,profile,&result,.3,.6,nullptr};
        hybrid(0);
        aero_test::require(reference==result, "SA zone overrides MP6 and MPWENO5 correction");
        face.outside_zone=0;
    }
}
// Проверяет историю фактически принятого изменения, проекцию на стенке и обе
// временные диагонали тем же вызовом, который выполняет внутренний решатель.
void test_filtered_sa_relaxation() {
    double w[] = {1., .125, 0.}, old[] = {1., .125, 0.}, rate[] = {1., -1., 1.};
    double diagonal[] = {1., 0., 0.}, saved[] = {99.,99.,99.};
    const double distance[] = {1., 1., -1.};
    Step step{};
    step.dt = step.leading = 1.;
    auto& sa = step.transport.sa;
    sa.w = w; sa.old = old; sa.rate = rate; sa.diagonal = diagonal;
    sa.inverse_distance = distance; sa.plain_update = saved;
    for (unsigned i=0;i<3;++i) step.apply(Operation::StartFiltered,i);
    const double first=.65/2.;
    aero_test::require(std::abs(w[0]-1.-first)<1.e-15 && saved[1]==-.125 && w[2]==0.,"SA filter start and projection");
    step.apply(Operation::Filtered,0);
    const double second=.65*(1.-first)/2.-.15*first;
    aero_test::require(std::abs(w[0]-(1.+first+second))<1.e-15,"SA filtered BDF update");
    double local_dt[] = {2.,1.,1.};
    step.local_steps = {local_dt};
    w[0]=old[0];
    step.apply(Operation::StartFiltered,0);
    aero_test::require(std::abs(w[0]-(1.+.65*2./3.))<1.e-15,"SA filtered local step");
}

// Проверяет принятие суммарной резервной поправки при общем и локальном шаге.
void test_deferred_sa_relaxation() {
    double w=1., old=1., rate=1., diagonal=1., saved=0.;
    const double distance=1.;
    Step step{};
    step.dt=step.leading=1.;
    auto& sa=step.transport.sa;
    sa.w=&w; sa.old=&old; sa.rate=&rate; sa.diagonal=&diagonal;
    sa.inverse_distance=&distance; sa.plain_update=&saved;
    for (double dt : {1.,2.}) {
        w=old;
        step.local_steps = {dt==1. ? nullptr : &dt};
        step.apply(Operation::StartDeferred,0);
        const double first=dt/(1.+dt);
        const double second=(dt-first)/(1.+dt);
        step.apply(Operation::FinishDeferred,0);
        aero_test::require(std::abs(w-(old+.4*(first+second)))<1.e-15 && saved==old,"SA frozen flux, two passes");
    }
}

// Несимметричный градиент с сингулярными числами 3, 2, 1; ось вихря совпадает с z.
void test_sigma() {
    FilterCell box{};
    box.volume=8.; box.vol_length=2.; box.min_edge=1.; box.max_edge=4.;
    for (unsigned i=0;i<8;++i)
        box.position[i]={{double(i&1),double(i&2),double(i&4)}};
    // Вычисляет физическую вихревую вязкость из тестового состояния SA.
    const auto viscosity=[&](Scale scale) {
        LesSettings settings;
        settings.scale=scale;
        settings.c_sigma=1.;
        VelocityGradient g={{0.,-2.,0.,3.,0.,0.,0.,0.,1.}};
        return evaluate_sigma(g,box,8,settings);
    };
    for (auto v : {std::make_pair(Scale::Max,16.),{Scale::Min,1.},{Scale::Vol,4.},
                  {Scale::Omega,2.},{Scale::OmegaTilde,5./3.},{Scale::Sla,5./3.}}) {
        const auto sample=viscosity(v.first);
        aero_test::require(std::abs(sample.value-v.second/9.)<1.e-14 && sample.tilt==0., "Sigma box filter");
    }
    VelocityGradient planar={{1.,2.,0.,4.,0.,0.,0.,0.,0.}};
    aero_test::require(sigma_rate(planar)==0., "Sigma planar limit");
    VelocityGradient rotated={{1.8,-2.4,0.,1.6,1.2,0.,0.,0.,1.}};
    aero_test::require(std::abs(sigma_rate(rotated)-1./9.)<1.e-14,"Sigma rotated basis");
    aero_test::require(kh_factor(.1,.2)==.2 && kh_factor(.4,.2)==1. &&
                       std::abs(kh_factor(.225,.2)-.6)<1.e-14,"SLA ramp");
}
// Вращаем диагональную матрицу слева и справа: исходные сингулярные числа
// известны и после обоих поворотов. Проверяем в том числе почти кратные корни.
void test_sigma_spectrum() {
    for (unsigned i=0;i<=32768;++i) {
        const double r=i/16384.-1.;
        const double expected=std::cos(std::acos(r)/3.);
        aero_test::require(std::abs(largest_root_cosine(r)-expected)<4.e-16,"Sigma largest root");
    }
    for (double middle : {1., 1.-1.e-9, .99, .7, .31, 1.e-3, 1.e-8}) {
        for (double ratio : {1., 1.-1.e-9, .999, .55, .04, 1.e-10, 0.}) {
            const double low=middle*ratio;
            const double expected=low*(1.-middle)*(middle-low);
            for (unsigned n=1;n<=12;++n) {
                VelocityGradient g={{1.,0.,0.,0.,middle,0.,0.,0.,low}};
                for (unsigned i=0;i<3;++i) {
                    const unsigned j=(i+1)%3;
                    const double c=std::cos(n+i*.7), s=std::sin(n+i*.7);
                    for (unsigned k=0;k<3;++k) {
                        const double a=g(i, k), b=g(j, k);
                        g(i, k)=c*a-s*b;
                        g(j, k)=s*a+c*b;
                    }
                    for (unsigned k=0;k<3;++k) {
                        const double a=g(k, i), b=g(k, j);
                        g(k, i)=c*a+s*b;
                        g(k, j)=c*b-s*a;
                    }
                }
                const double rate=sigma_rate(g);
                aero_test::require(rate>=0. && std::abs(rate-expected)<2.e-13,
                                   "Sigma rotated prescribed singular values");
            }
        }
    }
}

// У вытянутого наклонного гексаэдра сравниваем четыре диагонали со всеми 28
// парами вершин. У искажённого элемента должен сохраниться общий обход пар.
void test_sigma_filter_geometry() {
    FilterCell box{};
    box.volume=4.;
    for (unsigned i=0;i<8;++i) {
        const double x=i&1, y=(i>>1)&1, z=(i>>2)&1;
        box.position[i]={{4.*x+.25*y,.5*y+.125*z,2.*z}};
    }
    FilterCell compact=box;
    compact.prepare_geometry(8);
    aero_test::require(compact.diagonals==4,"Sigma symmetric filter geometry");
    for (unsigned i=1;i<20;++i) {
        aero::Coordinate axis{{std::sin(i),std::cos(i),.3}};
        const double norm=aero::coordinate_length(axis);
        for (double& v : axis) v/=norm;
        for (auto scale : {Scale::Omega,Scale::OmegaTilde,Scale::Sla}) {
            const double expected=box.length_squared(scale,8,axis);
            aero_test::require(std::abs(compact.length_squared(scale,8,axis)-expected)<3.e-14,
                               "Sigma projected diameter");
        }
    }
    for (double width : {1.,4.,1.e6}) {
        FilterCell rectangular{};
        rectangular.volume=2.*width;
        for (unsigned i=0;i<8;++i)
            rectangular.position[i]={{(i&1)*width,double((i>>1)&1),2.*((i>>2)&1)}};
        FilterCell reduced=rectangular;
        reduced.prepare_geometry(8);
        aero_test::require(reduced.rectangular_box,"rectangular hexahedron detection");
        // Смена местных номеров вершин и большая постоянная скорость не должны
        // менять производные линейного поля. Проверяем все девять компонент.
        struct Cell { unsigned node[8]; } cell{};
        // Тестовые компоненты скорости в вершинах элемента.
        struct Gas { double velocity[3]; } gas[8]{};
        const VelocityGradient linear={{1.,.5,-2.,.25,-3.,4.,-2.,2.,1.}};
        for (unsigned k=0;k<8;++k) {
            cell.node[k]=(3*k+1)%8;
            for (unsigned i=0;i<3;++i) {
                gas[cell.node[k]].velocity[i]=4096.;
                for (unsigned j=0;j<3;++j)
                    gas[cell.node[k]].velocity[i]+=linear(i, j)*rectangular.position[k][j];
            }
        }
        VelocityGradient gradient{};
        unsigned nodes[8];
        for (unsigned k=0;k<8;++k) nodes[k]=cell.node[reduced.corner_node[k]];
        const double speed=reduced.rectangular_gradient(nodes,1,gas,true,gradient);
        aero_test::require(speed>=4096.,"rectangular filter velocity scale");
        for (unsigned i=0;i<3;++i) for (unsigned j=0;j<3;++j)
            aero_test::require(std::abs(gradient(i, j)-linear(i, j))<1.e-14,"linear box gradient");
        for (aero::Coordinate axis : {aero::Coordinate{{1.,0.,0.}},aero::Coordinate{{-.2,.3,.4}}}) {
            for (auto scale : {Scale::Omega,Scale::OmegaTilde,Scale::Sla}) {
                const double ref=rectangular.length_squared(scale,8,axis);
                aero_test::require(std::abs(reduced.length_squared(scale,8,axis)-ref)<=1.e-14*ref,
                                   "rectangular filter versus all projected pairs");
            }
        }
    }
    box.position[6][1]+=.03125;
    const FilterCell all_pairs=box;
    box.prepare_geometry(8);
    const aero::MeshIndex shape_id=0;
    // Собираем таблицу в обеих раскладках. Ненулевой номер полосы на GPU
    // позволяет обнаружить ошибку в адресации компонент одной диагонали.
    for (unsigned lanes : {1u,32u}) {
        std::vector<double> coefficients(HexFilterData::Coefficients*lanes);
        double* column=coefficients.data()+lanes-1;
        column[HexFilterData::OtherDiameter*lanes]=box.remaining_length2;
        for (unsigned k=0; k<4; ++k) {
            const auto diagonal=box.long_diagonal(k);
            for (unsigned j=0; j<3; ++j) column[(HexFilterData::Diagonals+3*k+j)*lanes]=diagonal[j];
        }
        const HexFilter packed{column,lanes,&box,&shape_id,0,box.vol_length};
        unsigned shortcuts=0;
        for (unsigned k=1;k<193;++k) {
            aero::Coordinate axis{{std::sin(k),std::cos(.3*k),std::sin(1.3*k)}};
            const double expected=all_pairs.full_transverse_filter(8,axis);
            double filter2;
            if (try_transverse_filter(packed,axis,box.remaining_length2,filter2)) ++shortcuts;
            aero_test::require(packed.length_squared(Scale::Sla,8,axis)==expected,"packed diameter versus all pairs");
            aero_test::require(box.length_squared(Scale::OmegaTilde,8,axis)==expected,"bounded diameter versus all pairs");
        }
        aero_test::require(shortcuts>0 && shortcuts<192,"both projected diameter paths exercised");
    }
    aero_test::require(box.diagonals==0,"Sigma general filter geometry");
    // Вход при min/max имеет нулевую ось по определению. Сжатая таблица
    // должна вернуть выбранную длину ребра, даже когда она отлична от объёмного масштаба.
    box.min_edge=.5; box.max_edge=4.; box.vol_length=1.25;
    const HexFilter packed{nullptr,1,&box,&shape_id,0,box.vol_length};
    for (auto scale : {Scale::Min,Scale::Max,Scale::Vol}) {
        const double expected=box.length_squared(scale,8,aero::Coordinate{});
        aero_test::require(packed.length_squared(scale,8,aero::Coordinate{})==expected,"packed filter min/max/vol");
    }
}
// Сверяем защиту пограничного слоя с формулой Спаларта. При отсутствии стенки
// остаётся сеточный масштаб, при нулевом градиенте у стенки остаётся исходная SA.
void test_ddes() {
    DdesPoint p{.1,3.};
    aero_test::require(p.inverse_length(-1.,.02,kappa)<0.,"DDES no-slip wall");
    aero_test::require(p.inverse_length(0.,.02,kappa)==10.,"DDES no solid wall");
    aero_test::require(p.inverse_length(20.,.02,kappa)==20.,"DDES coarse mesh");
    for (double ratio : {0.,.001,.02,.08,.1,.25,1.,20.}) {
        const double wall=.7, nu=ratio*kappa*kappa*wall*wall*p.gradient_norm;
        const double fd=1.-std::tanh(std::pow(8.*ratio,3.));
        const double exact=1./(wall-fd*(wall-p.grid_length));
        aero_test::require(std::abs(p.inverse_length(1./wall,nu,kappa)-exact)<2.e-14,"DDES shielding");
    }
    FilterCell box{};
    box.volume=2.; box.vol_length=std::cbrt(2.);
    VelocityGradient strain={{1.,1.e-16,0.,0.,2.,0.,0.,0.,3.}};
    LesSettings scale;
    scale.scale=Scale::Sla;
    const auto uncertain=filter_scale(strain,box,0,scale,1.e-14);
    aero_test::require(uncertain.value==box.vol_length*box.vol_length && uncertain.tilt==0.,
                       "Roundoff in curl uses volumetric filter");
    p.gradient_norm=0.;
    aero_test::require(p.inverse_length(2.,.01,kappa)==2.,"DDES stagnant layer");
    p.grid_length=0.;
    aero_test::require(p.inverse_length(0.,.01,kappa)<0.,"DDES zero unshielded SLA scale");
}
// Три узла с разными локальными шагами. Подставляем найденные поправки
// в исходное трёхдиагональное уравнение; справа оставляем заданную невязку SA.
void test_sa_line() {
    const RowRange segments[] = {{0, 3}, {3, 4}};
    const LineVertex vertices[] = {{0,0.,2.}, {1,1.,2.}, {2,2.,0.}, {3,0.,0.}};
    double w[] = {1.,1.,1.,0.}, old[] = {1.,1.,1.,0.}, plain[4]{};
    double dt[] = {.5,1.,2.,.25}, rate[] = {1.,-.2,.3,5.}, diagonal[] = {3.,2.,4.,0.};
    const double volume[] = {1.,1.,1.,1.}, distance[] = {1.,1.,1.,-1.};
    View::Material material[4]{};
    Step step{};
    auto& sa = step.transport.sa;
    sa.lines = {vertices, segments, 2};
    sa.nodal_material = material;
    sa.w = w; sa.old = old; sa.rate = rate; sa.diagonal = diagonal;
    sa.plain_update = plain; sa.inverse_distance = distance;
    step.local_steps = {dt}; step.dt = step.leading = 1.;
    step.transport.volume = volume;
    step.relax_line(0);
    step.relax_line(1);
    for (unsigned i=0; i<3; ++i) {
        // Во второй строке сумма весов равна трём при диагонали два.
        const double scale = i==1 ? 2./3. : 1.;
        double balance = (1.+dt[i]*diagonal[i])*(w[i]-old[i]);
        if (i) balance -= dt[i]*scale*vertices[i].left*(w[i-1]-old[i-1]);
        if (i<2) balance -= dt[i]*scale*vertices[i].right*(w[i+1]-old[i+1]);
        aero_test::require(std::abs(balance - dt[i]*rate[i]) < 2.e-15, "SA line balance");
        aero_test::require(plain[i]==old[i]+dt[i]*rate[i]/(1.+dt[i]*diagonal[i]), "SA line fallback");
    }
    aero_test::require(w[3]==0. && plain[3]==0., "SA line wall");
}

// Проверяет сборку вектора и тензора из двух половин, затем проекцию
// на оси. Поворот на 180° сохраняет поперечную анизотропию, на 90° — нет.
void test_sector_moments() {
    const auto check=[](double actual,double expected) {
        aero_test::require(std::abs(actual-expected)<1.e-11,"SA sector gradient");
    };
    for (unsigned dim : {2u,3u}) {
        const auto index=(aero::MeshIndex(1)<<34)+7;
        aero::SectorNode row{0,0,1,aero::SectorNode::encode(index,1)};
        aero_test::require(row.compact()==index && row.step()==1,"sector row index");
        double buffer[28]{};
        Transport transport{};
        transport.dim=dim;
        transport.rotation={{{0.,0.,1.}},1.,0.};
        transport.seam=&row;
        transport.moments=buffer;
        auto* mate=buffer+aero::SectorNode::moments(dim)+2;
        mate[1]=5.;
        mate[dim]=2.;
        mate[dim+1]=3.;
        mate[dim+dim+1]=4.;
        if (dim==3) mate[2]=6.;
        double dw[3]{};
        VelocityGradient du{};
        transport.sector_gradients(0,dw,du);
        check(dw[0],5.);
        check(dw[1],0.);
        check(du(0,0),4.);
        check(du(1,0),-3.);
        check(du(0,1),0.);
        check(du(1,1),2.);
        row.position=aero::SectorNode::encode(0,0);
        row.mate=0;
        transport.moments=mate-2;
        for (unsigned copies : {4u,2u}) {
            transport.copies=copies;
            if (copies==2) transport.rotation={{{0.,0.,1.}},0.,-1.};
            double axial[3]{};
            VelocityGradient tensor{};
            transport.sector_gradients(0,axial,tensor);
            check(axial[0],0.);
            check(axial[1],0.);
            if (dim==3) check(axial[2],6.);
            check(tensor(0,0),copies==4?3.:2.);
            check(tensor(0,1),copies==4?1.5:3.);
            check(tensor(1,0),copies==4?-1.5:0.);
        }
    }
}

// Запускает проверки модуля и возвращает ненулевой код при ошибке.
int main() {
    try {
        test_sector_moments();
        // Для геометрической последовательности поправок получаем точную сумму.
        // Нарастающие поправки и отрицательное пробное значение оставляют обычный шаг.
        aero_test::require(extrapolated_viscosity(1.5,.5,1.)==2.,"implicit SA geometric corrections");
        aero_test::require(extrapolated_viscosity(1.,.75,1.)==1.,"implicit SA increasing extrapolation");
        aero_test::require(extrapolated_viscosity(.1,-.5,-1.)==.1,"implicit SA positive branch");
        test_sa_line();
        test_sa_convection();
        test_filtered_sa_relaxation();
        test_deferred_sa_relaxation();
        test_shared_diffusion();
        test_diffusion_tiles();
        test_node_production_frequency(false);
#ifdef AERO_WITH_KOKKOS_GPU
        int devices=0;
        char device_error[512]={};
        aero_test::require(!aero::gpu::available_devices(&devices,device_error,sizeof(device_error)),device_error);
        for (int gpu=0;gpu<devices;++gpu) {
            aero::gpu::checked(aero::gpu::select(gpu));
            test_node_production_frequency(true);
            std::cout << "SA gradient bits match on GPU " << gpu << '\n';
        }
#endif
        test_sigma();
        test_ddes();
        for (unsigned k=0;k<=20000;++k) {
            const double x=k/1000.;
            aero_test::require(std::abs(DdesPoint::shielding_fraction(x)-std::tanh(x))<=3.e-16,
                               "DDES protection versus hyperbolic tangent");
        }
        // Твердотельное вращение и простой сдвиг различают частоту (А.4) и модуль ротора.
        VelocityGradient rigid{};
        rigid(0,1)=2.; rigid(1,0)=-2.;
        aero_test::require(production_frequency(2,rigid,.5)==-2.,"SA solid rotation");
        rigid(1,0)=0.;
        aero_test::require(production_frequency(2,rigid,.5)==1.,"SA simple shear");
        test_sigma_spectrum();
        test_sigma_filter_geometry();
        // Половина демпфирования при chi=cv1 даёт независимую проверку обращения.
        aero_test::require(std::abs(ambient_chi(cv1 / 2.) - cv1) < 2.e-14, "SA midpoint viscosity");
        for (double ratio : {0., 1.e-150, .001, .21, 1., 100., 1.e15}) {
            const double chi = ambient_chi(ratio);
            aero_test::require(std::abs(chi * fv1(chi) - ratio) <= 2.e-14 * ratio,
                               "physical eddy viscosity ratio");
        }
        // При нулевой завихренности и бесконечном расстоянии до стенки источник равен нулю.
        aero_test::require(source_rate(.03, .01, 0., 0.) == 0., "uniform freestream");
        const double growth = .1335*2.;
        aero_test::require(std::abs(source_rate(.03, .01, 2., 0.) - growth) < 1.e-14, "free shear production");
        aero_test::require(source_rate(.001, .01, 0., 10.) < 0., "wall destruction");
        // Независимая формула с pow охватывает обе ветви и весь допустимый интервал r.
        // Густая сетка около g=2 проверяет область наибольшей ошибки начальной оценки.
        for (unsigned i = 0; i <= 12000; ++i) {
            const double r = 10. * i / 12000., g = .7 * r + .3 * std::pow(r, 6);
            const double exact = g * std::pow(65. / (64. + std::pow(g, 6)), 1. / 6.);
            aero_test::require(std::abs(wall_function(g) - exact) <= 2.e-15 * exact, "SA wall function");
        }
        std::cout << "SA sources, Sigma spectra and filter geometry, DDES shielding passed.\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
