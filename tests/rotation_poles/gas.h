#pragma once
#include "fixture.h"
namespace trial {
using Gas=std::array<double,5>;
using State=std::vector<Gas>;
using Stage=aero::explicit_detail::Stage;
const double gammaGas=1.4;
const double speed=1.; // Рад/единицу времени в исследовании Эйлера.
// Последовательный тест запускает по одному полю в процессе. Выбор общий
// для всех блоков и всех подстановок точного решения в этом опыте.
enum class Profile {Rotor,Affine,Quadratic,Rigid};
static Profile profile=Profile::Rotor; // Активное аналитическое поле.

// Возвращает вектор импульса в осях, в которых задано состояние q.
inline V momentum(const Gas& q) {return {{q[1],q[2],q[3]}};}

// Поворачивает две поперечные компоненты импульса в другое основание.
inline Gas turn(Gas q,double c,double s) {
    aero::rotation::rotate_pair(q[1],q[2],c,s);
    return q;
}

// Давление идеального газа по консервативному состоянию q.
inline double pressure(const Gas& q) {
    const V m=momentum(q);
    return (gammaGas-1.)*(q[4]-.5*dot3(m,m)/q[0]);
}

// Точное стационарное решение. У лопастей скорость газа совпадает со скоростью сетки.
// За концами лопастей возникает плавное осевое течение через оба торца.
// Радиальное равновесие dp/dr=rho*u_theta^2/r соблюдается во всём цилиндре.
Gas exact(V x,double time=0.,bool unsteady=false,bool rotor=false) {
    const double r=std::hypot(x[0],x[1]);
    if(profile==Profile::Affine || profile==Profile::Quadratic) {
        const auto y=rotor?rot(x,std::cos(time),std::sin(time)):x;
        const double density=1.+(profile==Profile::Affine?.1*y[0]-.2*y[1]:.12*r*r);
        return {{density,0.,0.,.4*density,1./(gammaGas-1.)+.08*density}};
    }
    if(profile==Profile::Rigid) return {{1.,-x[1],x[0],0.,(1.+.5*r*r)/(gammaGas-1.)+.5*r*r}};
    const double t=std::min(1.,std::max(0.,2.*(r-2./3.)));
    const double smooth=t*t*t*(10.+t*(-15.+6.*t));
    const double rho=1.+.12*smooth,p=1.+.5*speed*speed*r*r;
    // Угловой рисунок переносится с локальной угловой скоростью газа.
    // В осях ротора аргумент содержит также поворот базиса на speed*time.
    const double angular=speed/std::sqrt(rho);
    const double mode=unsteady && smooth>0.?
        1.+.6*std::cos(3.*(std::atan2(x[1],x[0])+((rotor?speed:0.)-angular)*time)):1.;
    const V v=cross3(ez,x)*angular+ez*(.24*smooth*mode);
    return {{rho,rho*v[0],rho*v[1],rho*v[2],p/(gammaGas-1.)+.5*rho*dot3(v,v)}};
}

}
