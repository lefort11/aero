#include "jacobian.h"
#include "characteristic.h"
#include "../riemannsolver/characteristic.h"
#include "../riemannsolver/roe.h"
#include "../riemannsolver/lax_friedrichs.h"
#include "../../tests/test_checks.h"
#include "../multigrid/transfer.h"
#include <iostream>

namespace {
using namespace aero;
using aero_test::require;

// Сравнивает конечную величину x с эталоном y при смешанном допуске tol.
void close_value(double x,double y,double tol=1.e-12) {
    aero_test::require_close(x,y,tol,true);
}

// Вычисляет поток по паре состояний face для выбранного решателя roe,
// нижней границы limit и коэффициента сглаживания entropy.
EulerFluxResult flux(const euler_detail::FaceStates& face,bool roe,double limit,double entropy) {
    double l[5],r[5],speed;
    euler_detail::InterfaceGas gas{};
    euler_detail::RoeAverage mean{};
    require(euler_detail::interface_fluxes(face.dimension,face.left,face.right,face.direction,face.gamma,
            l,r,gas,speed)==EulerStatus::Success,"interface");
    require(euler_detail::average_roe_state(face.dimension,gas.left,gas.right,gas.normal,face.gamma,mean)
            ==EulerStatus::Success,"average");
    EulerFluxResult result{};
    require(turkel::combine(face,gas,mean,l,r,roe,limit,entropy,result),"Turkel flux");
    return result;
}

// Сверяет полный якобиан по обеим сторонам с центральной разностью,
// а единичную β с исходным решателем. d задаёт число пространственных осей.
void check_face(unsigned d,bool roe) {
    double l[5]={1.1,.035,-.013,.018},r[5]={.95,.064,.021,-.04};
    l[d+1]=2.51;
    r[d+1]=2.5;
    const double n[]={1.,-.7,.3};
    euler_detail::FaceStates face={d,l,r,n,1.4,1.};
    EulerFluxResult ordinary{};
    const auto status=roe ? roe_conservative(d,l,r,n,1.4,&ordinary) :
                           lax_friedrichs_conservative(d,l,r,n,1.4,&ordinary);
    require(status==EulerStatus::Success,"unmodified flux");
    const auto identity=flux(face,roe,1.,0.);
    for (unsigned k=0;k<d+2;++k) close_value(identity.flux[k],ordinary.flux[k]);
    close_value(identity.max_wave_speed,ordinary.max_wave_speed);
    face.upw_coeff=.8;
    for (double limit : {.01,.12}) {
        implicit::EdgeFluxJacobian matrix{};
        require(turkel::edge_jacobian(face,1.,roe,false,limit,.03,matrix),"analytic Jacobian");
        for (unsigned i=0;i<2;++i) for (unsigned j=0;j<d+2;++j) {
            double& v=i ? r[j] : l[j];
            const double original=v,h=1.e-6;
            v=original+h;
            const auto plus=flux(face,roe,limit,.03);
            v=original-h;
            const auto minus=flux(face,roe,limit,.03);
            v=original;
            for (unsigned k=0;k<d+2;++k)
                close_value((plus.flux[k]-minus.flux[k])/(2.*h),
                            (i ? matrix.right : matrix.left)[k*(d+2)+j],2.e-7);
        }
    }
}

// Сверяет расщепление с физическим якобианом A на наклонной грани.
// Для каждого единичного возмущения e проверяет L P A e = Λ L e,
// восстановление потока P⁻¹ R L P A e = A e и действие диссипации.
// d — размерность, limit — нижняя граница β, в том числе единичная.
void check_characteristics(unsigned d,double limit) {
    double u[5]={1.1,.035,-.013,.018};
    u[d+1]=2.51;
    const double area[]={-.6,.3,.7};
    const double gamma=1.4;
    const unsigned width=d+2;
    euler_detail::InterfaceGas gas{};
    require(euler_detail::read_interface_states(d,u,u,area,gamma,gas.left,gas.right,gas.normal)==EulerStatus::Success,
            "split gas");
    EulerRoeBasis basis{};
    require(euler_detail::build_roe_basis(d,gas.left,gas.right,area,gas.normal,gamma,&basis)==EulerStatus::Success,
            "split basis");
    turkel::CharacteristicSplit split{};
    require(split.prepare(basis,gas.normal,limit),"split acoustic basis");
    const double q=basis.transport_speed(),kinetic=basis.kinetic_energy();
    const double speed=turkel::side_speed(d,gas.left,gas.normal,limit);
    for (unsigned j=0;j<width;++j) {
        double e[5]{},f[5],w[5],z[5],restored[5];
        e[j]=1.;
        const implicit::edge_detail::PhysicalColumn column(j,d,gamma,gas.left,gas.normal,q,kinetic);
        for (unsigned k=0;k<width;++k) f[k]=column.flux(k,gas.left,gas.normal,q);
        require(euler_detail::project_characteristic(basis,gas.normal,gamma,kinetic,e,w)==EulerStatus::Success &&
                split.transform(width-1,false,w),"split state projection");
        require(euler_detail::project_characteristic(basis,gas.normal,gamma,kinetic,f,z)==EulerStatus::Success &&
                split.transform(width-1,true,z),"split flux projection");
        for (unsigned k=0;k<width;++k) close_value(z[k],basis.eigenvalues[k]*w[k]);
        require(euler_detail::expand_characteristic(width,basis,z,restored)==EulerStatus::Success,"split inverse");
        for (unsigned k=0;k<width;++k) close_value(restored[k],f[k]);
        for (bool roe : {false,true}) {
            double jump[5]{};
            jump[j]=1.;
            require(turkel::linear_dissipation(d,gas,gamma,roe,limit,.03,speed,jump),"linear split");
            for (unsigned k=0;k<width;++k)
                z[k]=w[k]*(roe ? euler_detail::harten_modulus(basis.eigenvalues[k],.03*basis.sound_speed) : speed);
            require(euler_detail::expand_characteristic(width,basis,z,restored)==EulerStatus::Success,"split damping");
            for (unsigned k=0;k<width;++k) close_value(restored[k],jump[k]);
        }
    }
}

// Проверяет действие P⁻¹ и P на произвольное приращение и отдельно
// сборку по частям блока, которую использует GPU при размерности d.
void check_time(unsigned d) {
    double u[5]={1.,.04,-.05,.03},x[5]={.3,-.2,.4,.7,-.1},v[5],block[25]{};
    u[d+1]=2.5;
    turkel::TimeBlock inverse,forward;
    require(inverse.prepare(d,u,1.4,.1,true) && forward.prepare(d,u,1.4,.1,false),"time matrix");
    for (unsigned i=0;i<d+2;++i) {
        v[i]=x[i];
        inverse.add_matrix(2.,i,1,block+i*(d+2));
    }
    inverse.apply(v);
    for (unsigned i=0;i<d+2;++i) {
        double product=2.*x[i];
        for (unsigned j=0;j<d+2;++j) product+=block[i*(d+2)+j]*x[j];
        close_value(product,2.*v[i]);
    }
    forward.apply(v);
    for (unsigned i=0;i<d+2;++i) close_value(v[i],x[i]);
}

// В покоящемся газе акустические коэффициенты Роу равны c/β и βc.
// Для LF к переносу со скоростью βc добавляется только поправка давления.
void check_rest() {
    double speed=.2;
    const auto roe=turkel::waves(true,0.,0.,2.,3.,4.,.1,0.,speed);
    close_value(roe.transport,0.);
    close_value(roe.pressure,60.);
    close_value(roe.momentum,.8);
    const auto lf=turkel::waves(false,0.,0.,2.,3.,4.,.1,0.,speed);
    close_value(lf.transport,.2);
    close_value(lf.pressure,59.4);
    close_value(lf.momentum,0.);
}

// Проверяет исключение временного блока в агрегате с разными шагами LTS.
// Переставленные слоты средних имитируют нумерацию PG. При β=1/2 и u=0
// P⁻¹z=(zρ+3zE/H, zm, 4zE), а V/dt в этих двух строках равно 2 и 4.
void check_transfer() {
    const MeshIndex offsets[]={0,2},members[]={0,1};
    const size_t slots[]={1,0};
    const double origin[]={1.,0.,5.,1.,0.,2.5},volumes[]={2.,3.};
    double steps[]={2.,1.5},fine[]={1.,2.,3.5,4.,5.,7.},coarse[3]{};
    double product[]={9.,6.,31.,32.,25.,118.},rhs[]={7.,8.,9.,10.,11.,12.};
    multigrid::Transfer t{};
    t.width=3;
    t.offsets=offsets;
    t.members=members;
    t.gamma=1.4;
    t.turkel_min_mach=.5;
    t.origin={origin,slots};
    t.volumes=volumes;
    t.steps.values=steps;
    t.dt=.5;
    t.fine=fine;
    t.product=product;
    t.coarse=coarse;
    t.smoother=rhs;
    t.operation=multigrid::Transfer::RestrictProduct;
    for (unsigned k=0;k<3;++k) t(k);
    for (unsigned k=0;k<3;++k) close_value(coarse[k],5.+2.*k);
    t.operation=multigrid::Transfer::SmoothingRhs;
    for (unsigned k=0;k<3;++k) t(k);
    for (double component : fine) close_value(component,6.);
}
}

// Запускает независимые проверки для размерностей сетки 1, 2 и 3.
int main() {
    try {
        close_value(aero::turkel::radius(0.,0.,2.,.01),.02);
        close_value(aero::turkel::radius(9.,-3.,2.,.01),5.);
        check_rest();
        check_transfer();
        for (unsigned d=1;d<=3;++d) {
            check_time(d);
            for (double limit : {.01,.1,1.}) check_characteristics(d,limit);
            check_face(d,true);
            check_face(d,false);
        }
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
    return 0;
}
