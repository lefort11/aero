#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace aero {
// Термодинамическое состояние внешней среды в единицах солвера.
struct AmbientGas {
    double rho; // Плотность. Ноль в настройках означает отсутствие явной пары.
    double p;   // Статическое давление.
    // Собирает примитивные переменные газа в покое в порядке rho, u..., p.
    std::vector<double> at_rest(unsigned dimension) const {
        std::vector<double> state(dimension+2,0.);
        state.front()=rho;
        state.back()=p;
        return state;
    }
};
// Начальный однородный поток и reference_state на границе используют одну систему углов и одну нормировку.
struct FreestreamGas {
    // Показатель адиабаты, число Маха и углы направления потока.
    double gamma, mach, phi, theta;
    // Явное давление имеет приоритет. Иначе c_ref = 1/mach при единичной опорной скорости.
    AmbientGas ambient(AmbientGas specified = {}) const {
        if (specified.p>0.) return specified;
        if (!(mach > 0. && std::isfinite(mach)))
            throw std::invalid_argument("gas.txt: specify p_inf or mach > 0 to determine ambient pressure");
        const double density=specified.rho>0. ? specified.rho : 1.;
        const double pressure=density / mach / gamma / mach;
        if (!(pressure>0.) || !std::isfinite(pressure)) throw std::invalid_argument("freestream pressure out of range");
        return {density,pressure};
    }
    // Граничное состояние. mach задаёт нормировку, exterior_mach задаёт скорость внешнего газа.
    std::vector<double> primitive(unsigned d, AmbientGas specified, double exterior_mach) const {
        const auto reference=ambient(specified);
        auto q=reference.at_rest(d);
        if (exterior_mach==0.) return q;
        if (std::abs(theta) > 90. || (d < 3 && theta != 0.))
            throw std::invalid_argument("freestream theta must be in [-90,90] and zero below 3D");
        const double radians = std::acos(-1.) / 180.;
        const double azimuth = std::remainder(phi, 360.) * radians, elevation = theta*radians;
        const double velocity[] = {std::cos(elevation)*std::cos(azimuth), std::cos(elevation)*std::sin(azimuth), std::sin(elevation)};
        if (d == 1 && std::abs(velocity[1]) > 1.e-14)
            throw std::invalid_argument("freestream phi must be a multiple of 180 degrees in 1D");
        // В штатной нормировке c_inf = 1/mach. При совпадении чисел Маха скорость точно единична.
        const double speed=specified.p>0. ? exterior_mach*std::sqrt(gamma*(reference.p/reference.rho))
                                            : exterior_mach/mach;
        if (!std::isfinite(speed)) throw std::invalid_argument("reference_state speed out of range");
        for (unsigned j=0;j<d;++j) q[1+j]=speed*velocity[j];
        return q;
    }
    // Начальное поле freestream использует исходную нормировку солвера.
    std::vector<double> primitive(unsigned d) const { return primitive(d,{},mach); }
};
}
