#pragma once
#include "flux.h"
#include "../implicit/edge_jacobian.h"

namespace aero {
namespace turkel {
// Одна направленная производная. Отдельных формул для диссипации
// матрицы Ньютона и потока нет. Размерность не входит в тип числа.
struct Tangent {
    double x; // Значение в точке линеаризации.
    double dx; // Производная по выбранной консервативной компоненте.

    // Создаёт пару из значения v и производной dv. Константы имеют dv=0.
    AERO_HOST_DEVICE Tangent(double v=0.,double dv=0.) : x(v),dx(dv) {}
};

// Возвращает значение a для сравнения без переноса производной.
AERO_HOST_DEVICE inline double value(Tangent a) { return a.x; }
// Возвращает сумму a,b с производной.
AERO_HOST_DEVICE inline Tangent operator+(Tangent a,Tangent b) { return {a.x+b.x,a.dx+b.dx}; }
// Возвращает разность a,b с производной.
AERO_HOST_DEVICE inline Tangent operator-(Tangent a,Tangent b) { return {a.x-b.x,a.dx-b.dx}; }
// Меняет знак обеих компонент a.
AERO_HOST_DEVICE inline Tangent operator-(Tangent a) { return {-a.x,-a.dx}; }
// Применяет правило произведения к a,b.
AERO_HOST_DEVICE inline Tangent operator*(Tangent a,Tangent b) { return {a.x*b.x,a.dx*b.x+a.x*b.dx}; }
// Возвращает частное a/b и его производную для ненулевого b.
AERO_HOST_DEVICE inline Tangent operator/(Tangent a,Tangent b) {
    const double ratio=a.x/b.x;
    return {ratio,(a.dx-ratio*b.dx)/b.x};
}
// Возвращает корень положительного a и его производную.
AERO_HOST_DEVICE inline Tangent root(Tangent a) {
    const double r=::sqrt(a.x);
    return {r,.5*a.dx/r};
}
// Дифференцирует модуль Хартена вместе с шириной w. В нуле при w=0
// используем симметричную производную, как у обычного потока Роу.
AERO_HOST_DEVICE inline Tangent modulus(Tangent a,Tangent w) {
    if (::fabs(a.x)<w.x) return .5*(w+a*(a/w));
    return a.x>0. ? a : a.x<0. ? -a : Tangent(0.);
}

// Производная радиуса LF по одному столбцу col узлового газа side.
// При совпадении радиусов обе стороны делят производную максимума.
AERO_HOST_DEVICE inline double speed_derivative(unsigned dim,const EulerState& side,double un,
        const implicit::edge_detail::PhysicalColumn& col,double limit,double other) {
    const double v2=euler_detail::dot(dim,side.velocity,side.velocity);
    const double dr=col.col==0 ? 1. : 0.;
    const double du=col.col>0 && col.col<=dim ? side.velocity[col.col-1] : 0.;
    const double dc=.5*side.sound_speed*(col.dp/side.pressure-dr/side.density);
    const Tangent speed=radius(Tangent(v2,2.*(du-dr*v2)/side.density),
        Tangent(un,col.rho_dun/side.density),Tangent(side.sound_speed,dc),limit);
    return speed.x>other ? speed.dx : speed.x==other ? .5*speed.dx : 0.;
}

// Заполняет два блока result производными потока face, умноженными
// на площадь area. Параметр roe относится к якобиану. При frozen
// фиксируется весь D, а производная скачка учитывается в обоих режимах.
// При недопустимом состоянии или переполнении возвращает false.
AERO_HOST_DEVICE inline bool edge_jacobian(const euler_detail::FaceStates& face,double area,
        bool roe,bool frozen,double limit,double entropy_fix,implicit::EdgeFluxJacobian& result) {
    const unsigned d=face.dimension,width=d+2;
    euler_detail::InterfaceGas gas;
    if (!implicit::edge_detail::read_states(face,area,gas)) return false;
    const auto* n=gas.normal;
    euler_detail::RoeAverage a{};
    if (euler_detail::average_roe_state(d,gas.left,gas.right,n,face.gamma,a)!=EulerStatus::Success) return false;
    const double sl=roe ? 0. : side_speed(d,gas.left,n,limit);
    const double sr=roe ? 0. : side_speed(d,gas.right,n,limit);
    result.width=width;
    for (unsigned side=0;side<2;++side) {
        const auto& g=side ? gas.right : gas.left;
        auto* block=side ? result.right : result.left;
        const double un=euler_detail::dot(d,g.velocity,n);
        const double kinetic=.5*euler_detail::dot(d,g.velocity,g.velocity);
        const double wr=frozen ? 0. : g.density_root/(gas.left.density_root+gas.right.density_root)/g.density;
        for (unsigned j=0;j<width;++j) {
            const implicit::edge_detail::PhysicalColumn col(j,d,face.gamma,g,n,un,kinetic);
            // Производная весов √ρ даёт половину суммы локальной и средней величин.
            const double half=j==0 ? .5 : 0.;
            Tangent jump[5],v[3];
            for (unsigned k=0;k<width;++k)
                jump[k]={face.right[k]-face.left[k],k==j ? (side ? 1. : -1.) : 0.};
            double dk=0.,dun=0.;
            for (unsigned k=0;k<d;++k) {
                v[k]={a.velocity[k],wr*((j==k+1 ? 1. : 0.)-half*(g.velocity[k]+a.velocity[k]))};
                dk+=a.velocity[k]*v[k].dx;
                dun+=n[k]*v[k].dx;
            }
            const double dh=wr*((j==d+1 ? 1. : 0.)+col.dp-half*(g.enthalpy+a.enthalpy));
            const Tangent c(a.sound_speed,.5*(face.gamma-1.)*(dh-dk)/a.sound_speed);
            const Tangent normal(a.normal_speed,dun);
            Tangent alpha(sl>sr ? sl : sr,roe || frozen ? 0. :
                          speed_derivative(d,g,un,col,limit,side ? sl : sr));
            const auto diss=project(d,face.gamma,n,jump,v,Tangent(a.kinetic,dk),normal,c,
                                    roe,limit,entropy_fix,alpha);
            for (unsigned k=0;k<width;++k) {
                const auto damp=diss.row(d,k,jump[k],v,normal,Tangent(a.enthalpy,dh),n);
                const double entry=.5*area*(col.flux(k,g,n,un)-face.upw_coeff*damp.dx);
                if (!euler_detail::finite(entry)) return false;
                block[k*width+j]=entry;
            }
        }
    }
    return true;
}
}
}
