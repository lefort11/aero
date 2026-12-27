#pragma once
#include "preconditioner.h"

namespace aero {
namespace turkel {
// Внешняя скорость диссипации LF и ограничение CFL по двум следам.
// Возвращает больший модуль волны в единичной нормали n для газа gas.
AERO_HOST_DEVICE inline double side_speed(unsigned dim,const EulerState& gas,const double* n,double limit) {
    return signal(dim,gas.velocity,euler_detail::dot(dim,gas.velocity,n),gas.sound_speed,limit);
}

// Модуль скорости x с шириной Хартена width, общей для всех волн.
AERO_HOST_DEVICE inline double modulus(double x,double width) {
    return euler_detail::harten_modulus(x,width);
}

// Представление D ΔU через перенос всех компонент и два акустических
// направления. T хранит значение либо значение вместе с производной.
template<class T>
struct Dissipation {
    T transport; // Коэффициент при полном скачке, в единицах скорости.
    T pressure;  // Поправка к потоку массы от акустической моды.
    T momentum;  // Поправка к нормальному потоку импульса, единицы давления.

    // Восстанавливает строку k консервативной диссипации по скачку jump,
    // средним скорости v, проекции un, энтальпии h и единичной нормали n.
    AERO_HOST_DEVICE T row(unsigned dim,unsigned k,T jump,const T* v,T un,T h,const double* n) const {
        const T normal=k==0 ? T(0.) : k==dim+1 ? un : T(n[k-1]);
        return transport*jump+pressure_direction(dim,k,v,h)*pressure+normal*momentum;
    }
};

// Вычисляет D ΔU для газа с кинетической энергией kinetic, нормальной
// скоростью un и звуком c. x=Δp/c², y=Δm_n−u_n Δρ. В этом базисе блок
// PA равен [[b u_n,b],[c²,u_n]]. Интерполяция модуля в двух собственных
// значениях даёт |PA| без матриц собственных векторов. Первую строку
// делим на b, затем вычитаем уже учтённый перенос. speed хранит предел
// по следам и при необходимости увеличивается по акустическим волнам Роу.
template<class T>
AERO_HOST_DEVICE inline Dissipation<T> waves(bool roe,T kinetic,T un,T c,T x,T y,
                                             double limit,double entropy_fix,T& speed) {
    const T b=beta_squared(2.*kinetic,c,limit);
    if (!roe) return {speed,speed*(1./b-1.)*x,T(0.)};
    const T gap=half_gap(b,un,c);
    const T mid=.5*(1.+b)*un;
    const T shift=.5*(1.-b)*un;
    const T width=entropy_fix*c;
    const T left=modulus(mid-gap,width),right=modulus(mid+gap,width);
    if (value(left)>value(speed)) speed=left;
    if (value(right)>value(speed)) speed=right;
    const T transport=modulus(un,width);
    const T mean=.5*(left+right),slope=.5*(right-left)/gap;
    return {transport,((mean-slope*shift)/b-transport)*x+slope*y,
                      slope*c*c*x+(mean+slope*shift-transport)*y};
}

// Проецирует консервативный скачок jump на давление и нормальный импульс.
// Скорости v, un, удельная энергия kinetic и звук c относятся к среднему
// Роу. Выбор roe задаёт D=P⁻¹|PA| или D=αP⁻¹. speed обновляется для CFL.
template<class T>
AERO_HOST_DEVICE inline Dissipation<T> project(unsigned dim,double gamma,const double* n,
        const T* jump,const T* v,T kinetic,T un,T c,bool roe,double limit,double entropy_fix,T& speed) {
    T dp=jump[dim+1]+kinetic*jump[0],y=-un*jump[0];
    for (unsigned j=0;j<dim;++j) {
        dp=dp-v[j]*jump[j+1];
        y=y+n[j]*jump[j+1];
    }
    const T x=(gamma-1.)*dp/(c*c);
    return waves(roe,kinetic,un,c,x,y,limit,entropy_fix,speed);
}

// Добавляет к полусумме заданных физических потоков fl, fr диссипацию
// по скачку следов face. Узловое среднее a фиксирует матрицу на ребре.
// При ошибке возвращает false без записи неполного результата в out.
AERO_HOST_DEVICE inline bool combine(const euler_detail::FaceStates& face,const euler_detail::InterfaceGas& trace,
        const euler_detail::RoeAverage& a,const double* fl,const double* fr,bool roe,
        double limit,double entropy_fix,EulerFluxResult& out) {
    const unsigned dim=face.dimension;
    const double* n=trace.normal;
    const double sl=side_speed(dim,trace.left,n,limit),sr=side_speed(dim,trace.right,n,limit);
    if (!(sl>0. && sr>0.)) return false;
    double speed=sl>sr ? sl : sr;
    double jump[5]{};
    for (unsigned k=0;k<dim+2;++k) jump[k]=face.right[k]-face.left[k];
    const auto diss=project(dim,face.gamma,n,jump,a.velocity,a.kinetic,a.normal_speed,
                            a.sound_speed,roe,limit,entropy_fix,speed);
    if (!euler_detail::finite(speed)) return false;
    EulerFluxResult flux{};
    flux.components=dim+2;
    flux.max_wave_speed=speed;
    for (unsigned k=0;k<dim+2;++k) {
        const double damping=diss.row(dim,k,jump[k],a.velocity,a.normal_speed,a.enthalpy,n);
        flux.flux[k]=.5*fl[k]+.5*fr[k]-(.5*face.upw_coeff)*damping;
        if (!euler_detail::finite(flux.flux[k])) return false;
    }
    out=flux;
    return true;
}
}
}
