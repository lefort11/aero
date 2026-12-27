#pragma once
#include "../riemannsolver/euler.h"

namespace aero {
namespace turkel {
// В обычном потоке достаточно double. При дифференцировании тот же код
// работает с числом и его производной по одной компоненте одной стороны.
// Возвращает значение скаляра x для выбора ветви ограничителя.
AERO_HOST_DEVICE inline double value(double x) { return x; }
// Возвращает положительный корень x для вычисления акустической скорости.
AERO_HOST_DEVICE inline double root(double x) { return ::sqrt(x); }

// Квадрат β по квадрату полной скорости v2, скорости звука c и нижнему
// пределу числа Маха limit. Нормальная скорость не различает покой и сдвиг.
template<class T>
AERO_HOST_DEVICE inline T beta_squared(T v2,T c,double limit) {
    const T c2=c*c;
    if (value(v2)>=value(c2)) return T(1.);
    const T mach2=v2/c2;
    return value(mach2)>limit*limit ? mach2 : T(limit*limit);
}

// Половина расстояния между акустическими корнями P A_n.
// b — квадрат β, un и c — нормальная скорость и скорость звука.
template<class T>
AERO_HOST_DEVICE inline T half_gap(T b,T un,T c) {
    const T shift=.5*(1.-b)*un;
    return root(shift*shift+b*c*c);
}

// Спектральный радиус P A_n, включая предел покоя. Передача |v| вместо
// un даёт огибающую по всем направлениям для CFL по высоте ячейки.
template<class T>
AERO_HOST_DEVICE inline T radius(T v2,T un,T c,double limit) {
    const T b=beta_squared(v2,c,limit);
    const T speed=value(un)>0. ? un : value(un)<0. ? -un : T(0.);
    return .5*(1.+b)*speed+half_gap(b,un,c);
}

// Возвращает скорость для CFL на площадке. У открытой границы c
// восстанавливается из граничных p и ρ, остальные поля газа не требуются.
AERO_HOST_DEVICE inline double signal(unsigned dim,const double* velocity,double un,double c,double limit) {
    return radius(euler_detail::dot(dim,velocity,velocity),un,c,limit);
}

// Компонента направления изменения U при изменении p/c² с неизменными u,s.
// Для строки k выбирает 1, компоненту скорости либо полную энтальпию.
template<class T>
AERO_HOST_DEVICE inline T pressure_direction(unsigned dim,unsigned k,const T* velocity,T enthalpy) {
    return k==0 ? T(1.) : k==dim+1 ? enthalpy : velocity[k-1];
}

// Узловой оператор в консервативных переменных. В матрице меняется
// только мода давления, поэтому для P и P⁻¹ достаточно одной проекции.
// Значения газа фиксируем по U_n на весь псевдошаг, включая грубую сетку.
struct TimeBlock {
    EulerState gas; // Скорость, энтальпия и звук в принятом состоянии узла.
    unsigned dim;   // Число компонент импульса в строке.
    double kinetic; // Удельная кинетическая энергия.
    double scale;   // Множитель градиента давления с учётом β и c².

    // Готовит оператор по строке u, размерности d, показателю gamma и
    // пределу limit. inverse выбирает P⁻¹ для массы либо P для предиктора.
    // Возвращает false при недопустимом состоянии или переполнении.
    AERO_HOST_DEVICE bool prepare(unsigned d,const double* u,double gamma,double limit,bool inverse) {
        dim=d;
        if (euler_state(d,u,gamma,&gas)!=EulerStatus::Success) return false;
        kinetic=.5*euler_detail::dot(d,gas.velocity,gas.velocity);
        const double b=beta_squared(2.*kinetic,gas.sound_speed,limit);
        scale=((inverse ? 1./b : b)-1.)*(gamma-1.)/(gas.sound_speed*gas.sound_speed);
        return euler_detail::finite(scale);
    }

    // Возвращает множитель столбца k низкоранговой поправки к единице.
    AERO_HOST_DEVICE double column(unsigned k) const {
        return scale*(k==0 ? kinetic : k==dim+1 ? 1. : -gas.velocity[k-1]);
    }

    // Проецирует вектор x либо разность x−base на давление до первой
    // записи результата. Это разрешает преобразование массива на месте.
    AERO_HOST_DEVICE double project(const double* x,const double* base=nullptr) const {
        double sum=0.;
        for (unsigned k=0;k<dim+2;++k) sum+=column(k)*(base ? x[k]-base[k] : x[k]);
        return sum;
    }

    // Возвращает поправку к компоненте k для проекции pressure.
    AERO_HOST_DEVICE double correction(unsigned k,double pressure) const {
        return pressure_direction(dim,k,gas.velocity,gas.enthalpy)*pressure;
    }

    // Заменяет вектор x его образом на месте после чтения всех компонент.
    AERO_HOST_DEVICE void apply(double* x) const {
        const double pressure=project(x);
        for (unsigned k=0;k<dim+2;++k) x[k]+=correction(k,pressure);
    }

    // Прибавляет к локальному буферу block поправку к единичной массе
    // с весом mass=V/dt. На GPU поток может владеть только частью строк.
    AERO_HOST_DEVICE void add_matrix(double mass,unsigned first,unsigned count,double* block) const {
        for (unsigned r=0;r<count;++r) {
            const double factor=correction(first+r,mass);
            for (unsigned j=0;j<dim+2;++j) block[r*(dim+2)+j]+=factor*column(j);
        }
    }
};
}
}
