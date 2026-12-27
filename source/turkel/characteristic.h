#pragma once
#include "flux.h"

namespace aero {
namespace turkel {
// Переход от характеристик Роу к характеристикам P Aₙ на одном ребре.
// Энтропия и касательные волны при этом не меняются. Для реконструкции
// храним в базисе сразу P⁻¹R, чтобы получить физический поток за один проход.
struct CharacteristicSplit {
    double b; // Квадрат β в среднем Роу. Единица оставляет обычный базис.
    double normal_factor; // Множитель разности акустических волн Роу, b c / gap.
    double pressure_factor; // Множитель проекции давления, (1−b) uₙ / (2 gap).

    // Заменяет в локальном basis только акустические колонки и скорости.
    // n — единичная нормаль, limit — нижняя граница β. Возвращает false
    // при непредставимых коэффициентах. Исходный базис вне ребра не хранится.
    AERO_HOST_DEVICE bool prepare(EulerRoeBasis& basis,const double* n,double limit) {
        const unsigned dim=basis.dimension,plus=dim+1;
        const double q=basis.transport_speed(),c=basis.sound_speed;
        b=beta_squared(2.*basis.kinetic_energy(),c,limit);
        if (b==1.) return true;
        const double shift=.5*(1.-b)*q,gap=half_gap(b,q,c);
        if (!(gap>0.) || !euler_detail::finite(gap)) return false;
        normal_factor=b*c/gap;
        pressure_factor=shift/gap;
        const double mid=.5*(1.+b)*q;
        basis.eigenvalues[0]=mid-gap;
        basis.eigenvalues[plus]=mid+gap;
        // В координатах x=δp/c², y=δmₙ−uₙδρ столбцы R равны
        // (1, (shift±gap)/b). Обратный оператор P⁻¹ делит x на b.
        for (unsigned k=0;k<=plus;++k) {
            const double p=pressure_direction(dim,k,basis.velocity,basis.enthalpy);
            const double normal=k==0 ? 0. : k==plus ? q : n[k-1];
            const double left=(p+(shift-gap)*normal)/b;
            const double right=(p+(shift+gap)*normal)/b;
            if (!euler_detail::finite(left) || !euler_detail::finite(right)) return false;
            basis.right[5*k]=left;
            basis.right[5*k+plus]=right;
        }
        return true;
    }

    // Переводит на месте две акустические амплитуды waves с индексами 0
    // и plus из базиса Роу. Для потока (flux) проецируем P·δFₙ, для
    // состояния — δU. В обоих случаях энтропия уже вычислена до изменения x.
    // Возвращает false при переполнении.
    AERO_HOST_DEVICE bool transform(unsigned plus,bool flux,double* waves) const {
        if (b==1.) return true;
        const double x=(waves[0]+waves[plus])*(flux ? b : 1.);
        const double difference=normal_factor*(waves[plus]-waves[0])-pressure_factor*x;
        waves[0]=.5*(x-difference);
        waves[plus]=.5*(x+difference);
        return euler_detail::finite(waves[0]) && euler_detail::finite(waves[plus]);
    }
};

// Для линейной EBR5 матрица диссипации постоянна на ребре и коммутирует
// с реконструкцией. Заменяет суммарный скачок jump его образом D·jump.
// gas содержит узловые состояния и нормаль, speed — максимум на опорах.
// При недопустимом среднем Роу возвращает false без изменения скачка.
AERO_HOST_DEVICE inline bool linear_dissipation(unsigned dim,const euler_detail::InterfaceGas& gas,
        double gamma,bool roe,double limit,double entropy_fix,double speed,double* jump) {
    euler_detail::RoeAverage a{};
    if (euler_detail::average_roe_state(dim,gas.left,gas.right,gas.normal,gamma,a)!=EulerStatus::Success)
        return false;
    const auto diss=project(dim,gamma,gas.normal,jump,a.velocity,a.kinetic,a.normal_speed,
                            a.sound_speed,roe,limit,entropy_fix,speed);
    for (unsigned k=0;k<dim+2;++k)
        jump[k]=diss.row(dim,k,jump[k],a.velocity,a.normal_speed,a.enthalpy,gas.normal);
    return true;
}
}
}
