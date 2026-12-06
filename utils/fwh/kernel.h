#pragma once
#include "../../source/mesh/coordinate.h"
#include "../../source/parallel/device_api.h"

namespace aero {
namespace fwh {
// Однородная среда распространения и параметры примитивных полей одной истории.
struct Medium {
    Coordinate mach;   // Вектор M в системе координат неподвижного микрофона.
    Coordinate wind;   // Скорость потока c0*M.
    double sound;      // Скорость звука c0.
    double beta2;      // 1-|M|², строго положительно.
};

// Коэффициенты запаздывающей функции Грина, постоянные для пары источник–микрофон.
struct Ray {
    double delay;          // Время пробега от точки интегрирования.
    double monopole;       // Множитель при производной Q.
    Coordinate radiation; // Множитель при производной векторной нагрузки B.
    Coordinate near_field;// Множитель при самой нагрузке B.
};

// Строит один луч. Разные записи задержки избегают вычитания близких чисел при M → 1.
inline Ray propagation(const Medium& medium, const Coordinate& r) {
    const double r2 = dot3(r,r);
    const double projection = dot3(medium.mach,r);
    const double s = std::sqrt(medium.beta2*r2 + projection*projection);
    if (!(s>0.) || !std::isfinite(s)) throw std::invalid_argument("Microphone coincides with source or invalid distance");
    const double distance = projection>=0. ? r2/(s+projection) : (s-projection)/medium.beta2;
    const Coordinate grad_s = (r*medium.beta2 + medium.mach*projection)*(1./s);
    const double inverse = 1./(12.56637061435917295385*s); // 1/(4πs).
    return {distance/medium.sound, inverse,
            (r-medium.mach*distance)*(inverse/(s*medium.sound)), grad_s*(inverse/s)};
}

// Поверхностные источники, уже умноженные на вес квадратуры и знак нормали.
struct Source {
    double q;      // Массовый источник проницаемой поверхности.
    Coordinate b;  // Дипольная нагрузка в лабораторной системе, B = L - U Q.
};

// Вычисляет Q и B для неподвижной проницаемой площадки в полном или линейном расчёте.
inline Source sources(double density, Coordinate velocity, double pressure, const Coordinate& area,
                      const Coordinate& wind, double rho0, double p0, bool linear) {
    const Coordinate w = linear ? velocity : velocity-wind;
    const double rho_prime = linear ? density : density-rho0;
    const double p_prime = linear ? pressure : pressure-p0;
    const double rho = linear ? rho0 : density;
    const double wind_flux = dot3(wind,area);
    const double mass = rho*dot3(w,area) + rho_prime*wind_flux;
    const double flux = linear ? wind_flux : dot3(velocity,area);
    return {mass, area*p_prime + w*(rho*flux) - wind*mass};
}

// Шаги могут различаться, например около контрольной точки. Обратные интервалы считаем один раз.
struct Knot {
    double time;                // Физическое время кадра.
    double inv01, inv12, inv02; // Обратные расстояния до соседей для тройки кадров i,i+1,i+2.
};

// Представление пространственного блока в памяти выбранного исполнителя.
struct Integral {
    const Source* source;  // [кадр][площадка] только для текущего блока.
    const Ray* rays;       // [микрофон][площадка], геометрия не зависит от времени.
    const Knot* knots;     // Время эмиссии и веса для неравномерной сетки.
    size_t frames;         // Число полностью записанных кадров, как минимум три.
    size_t points;         // Число площадок в данном блоке.
    size_t microphones;    // Число столбцов приёмников.
    const double* observations; // Те же времена наблюдения, что записываются в таблицу на хосте.
    double inverse_step;   // Средняя частота кадров для быстрого поиска интервала.

    // На равномерной сетке достаточно одной проверки. Иначе находим интервал двоичным поиском.
    AERO_HOST_DEVICE size_t interval(double t) const {
        if (t<=knots[0].time) return 0;
        if (t>=knots[frames-1].time) return frames-2;
        const size_t guess = static_cast<size_t>((t-knots[0].time)*inverse_step);
        if (guess<frames-1 && knots[guess].time<=t && t<knots[guess+1].time) return guess;
        size_t lo=0, hi=frames-1;
        while (hi-lo>1) {
            const size_t mid=lo+(hi-lo)/2;
            if (knots[mid].time<=t) lo=mid;
            else hi=mid;
        }
        return lo;
    }

    // Вклад одной площадки в p′. Значение B и производные Q,B берём от одного полинома Ньютона.
    AERO_HOST_DEVICE double contribution(size_t row, size_t point) const {
        const auto& ray=rays[(row%microphones)*points+point];
        const double t=observations[row/microphones]-ray.delay;
        const size_t i=interval(t);
        const size_t start=i ? i-1 : 0;
        const auto& k=knots[start];
        const double x=t-k.time, y=t-knots[start+1].time;
        const double l2=x*y*k.inv02*k.inv12;
        const double l1=x*k.inv01-l2*(1.+k.inv01/k.inv12);
        const double d2=(x+y)*k.inv02*k.inv12;
        const double d1=k.inv01-d2*(1.+k.inv01/k.inv12);
        const double value[3]={1.-l1-l2,l1,l2};
        const double derivative[3]={-d1-d2,d1,d2};
        double sum=0.;
        for (size_t j=0;j<3;++j) {
            const auto& sample=source[(start+j)*points+point];
            sum+=derivative[j]*(sample.q*ray.monopole+dot3(sample.b,ray.radiation))
                +value[j]*dot3(sample.b,ray.near_field);
        }
        return sum;
    }
};

// Запускает командную редукцию площадок для каждого отсчёта выбранной карты.
extern "C" AERO_DEVICE_ENTRY const char* aero_fwh_integrate(int device, Integral data, size_t rows, double* pressure);
}
}
