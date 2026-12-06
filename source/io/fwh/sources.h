#pragma once
#include "../../mesh/coordinate.h"

namespace aero {
namespace fwh {
// Представление источников в заголовке истории, общее для писателя Aero и читателя FW-H.
enum class HistoryKind : unsigned { Primitive, Flux, FixedAll, FixedNear };

// Признак привязки записанной нагрузки к скорости внешней среды.
inline bool fixed_wind(HistoryKind kind) {
    return kind==HistoryKind::FixedAll || kind==HistoryKind::FixedNear;
}

// Число скаляров, необходимое для одной площадки в выбранном представлении.
inline size_t source_columns(HistoryKind kind) {
    return kind==HistoryKind::FixedNear ? 3 : kind==HistoryKind::Primitive ? 5 : 4;
}

// Канонические имена сохраняют смысл столбцов при чтении серии или её визуализации.
inline const char* source_name(HistoryKind kind,size_t column) {
    static const char* const primitive[]={"rho","ux","uy","uz","p"};
    static const char* const flux[]={"fwh_J","fwh_Fx","fwh_Fy","fwh_Fz"};
    static const char* const fixed[]={"fwh_Q","fwh_Bx","fwh_By","fwh_Bz"};
    if (kind==HistoryKind::Primitive) return primitive[column];
    if (kind==HistoryKind::Flux) return flux[column];
    return fixed[column+(kind==HistoryKind::FixedNear)];
}

// Скалярный источник и векторная нагрузка с уже учтённым весом площадки.
struct Source {
    double q;      // Массовый источник Q (в представлении Flux — полный поток J).
    Coordinate b;  // Дипольная нагрузка B (в представлении Flux — поток импульса F).
};

// Вычисляет Q и B после интерполяции физических величин в точку квадратуры.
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

// Из полных потоков J,F восстанавливает Q,B для скорости, выбранной при пересчёте.
inline Source from_flux(const Source& flux,const Coordinate& area,const Coordinate& wind,double rho0) {
    const double q=flux.q-rho0*dot3(wind,area);
    return {q,flux.b-wind*(flux.q+q)};
}
}
}
