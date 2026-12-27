#pragma once
#include "../../mesh/turn.h"

namespace aero {
namespace fwh {
// Представление источников в заголовке истории, общее для писателя Aero и читателя FW-H.
enum class HistoryKind : unsigned { Primitive, Flux, FixedAll, FixedNear, Wall, WallForce };

// Определяет оба представления непроницаемой стенки по типу истории kind.
inline bool wall_history(HistoryKind kind) {
    return kind==HistoryKind::Wall || kind==HistoryKind::WallForce;
}

// Движение квадратуры в исходных осях сетки. Нулевая ось означает старый неподвижный формат.
struct Motion {
    Coordinate center{}; // Точка на оси в единицах длины расчёта.
    Coordinate axis{};   // Единичное направление оси.
    double omega=0.;     // Угловая скорость в радианах за единицу времени.
    double phase=0.;     // Угол при начале отсчёта, рад.
    double origin=0.;    // Начало отсчёта в единицах времени истории.

    // Проверяет, нужен ли заголовок вращения, включая остановленный ротор.
    bool attached() const { return dot3(axis,axis)>0.; }
    // Проверяет совместимость двух сегментов при продолжении истории.
    bool operator==(const Motion& b) const {
        for (size_t j=0;j<3;++j) if (axis[j]!=b.axis[j] || center[j]!=b.center[j]) return false;
        return omega==b.omega && phase==b.phase && origin==b.origin;
    }
    // Возвращает угол поворота блока в физический момент t, рад.
    double angle(double t) const { return phase+omega*(t-origin); }
    // Возвращает скорость площадки x в тех же осях, в единицах длины за единицу времени.
    AERO_HOST_DEVICE Coordinate velocity(const Coordinate& x) const { return rotation::tangential_velocity(axis,x-center,omega); }
};

// Поворот одного кадра. Обратный переход использует ту же пару синуса и косинуса.
struct Spin {
    double sine,cosine; // Синус и косинус угла блока.
    // Поворачивает вектор v из осей блока в лабораторные вокруг единичной оси a.
    AERO_HOST_DEVICE Coordinate apply(Coordinate a,Coordinate v) const {
        return rotation::rodrigues(a,v,sine,cosine);
    }
};

// Готовит поворот один раз на кадр, независимо от числа площадок и микрофонов.
inline Spin spin(const Motion& m,double t) {
    const double angle=m.angle(t);
    return {::sin(angle),::cos(angle)};
}

// Признак привязки записанной нагрузки к скорости внешней среды.
inline bool fixed_wind(HistoryKind kind) {
    return kind==HistoryKind::FixedAll || kind==HistoryKind::FixedNear;
}

// Число скаляров, необходимое для одной площадки в выбранном представлении.
inline size_t source_columns(HistoryKind kind) {
    if (kind==HistoryKind::Wall) return 1;
    if (kind==HistoryKind::WallForce) return 3;
    return kind==HistoryKind::FixedNear ? 3 : kind==HistoryKind::Primitive ? 5 : 4;
}

// Канонические имена сохраняют смысл столбцов при чтении серии или её визуализации.
inline const char* source_name(HistoryKind kind,size_t column) {
    if (kind==HistoryKind::Wall) return "fwh_dp";
    // Векторная сила уже содержит площадь узлового участка стенки.
    static const char* const force[]={"fwh_wall_Fx","fwh_wall_Fy","fwh_wall_Fz"};
    if (kind==HistoryKind::WallForce) return force[column];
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

// Потоки в осях блока. В переносе массы учитываем расход сетки swept через площадку area,
// импульс переносится с абсолютной скоростью u. p0 — давление невозмущённой среды.
inline Source moving_flux(double rho,Coordinate u,double p,Coordinate area,double swept,double p0) {
    const double j=rho*(dot3(u,area)-swept);
    return {j,area*(p-p0)+u*j};
}

// Восстанавливает Q,B из J,F в одном базисе. v — скорость панели, wind — фоновый поток.
inline Source moving_sources(Source flux,Coordinate area,Coordinate v,Coordinate wind,double rho0) {
    const double q=flux.q+rho0*dot3(v-wind,area);
    return {q,flux.b-wind*(flux.q+q)};
}
}
}
