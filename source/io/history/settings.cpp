#include "settings.h"
#include "../settings_text.h"
#include "../number_codec.h"
#ifdef AERO_HAS_ROTATION
#include "../../rotation/revolutions.h"
#endif
#include <algorithm>

namespace aero {
namespace history {
// Названия сохраняют регистр, как и имена физических полей.
unsigned column(const std::string& name) {
    static const char* const names[] = {"CFL","dt","dt_min","dt_max","CFL_local","dt_local",
                                        "Cx","Cy","Cz","Cxa","Cya","Cza","thrust","torque","Fx","Fy","Fz","Mx","My","Mz",
        "power","CT","CQ","CP_rotor","azimuth","revolutions","relative_azimuth",
        "interface_area","coverage_error","moment_error","mass_imbalance","momentum_imbalance",
        "energy_imbalance","flux_imbalance","rays_used","rays_fallback","fallback_fraction","evaluations"};
    static_assert(sizeof(names)/sizeof(*names) == End-Courant, "missing history column name");
    for (unsigned i=Courant; i<End; ++i) if (name==names[i-Courant]) return i;
    return End;
}

// Параметры шага доступны и без точек. Источники FW-H требуют ориентированных панелей.
bool supports(const Settings& settings, const std::string& name, bool field) {
    const unsigned c=column(name);
    if (c<=DtMax || (c>=Azimuth && c<=RelativeAzimuth)) return true;
    if (settings.interface_id) return c>=InterfaceArea && c<End;
    if (settings.forces()) return c>=Cx && c<=RotorPower;
    return !settings.points.empty() &&
           (c==LocalCourant || c==LocalDt || (field && name!="fwh_1r" && name!="fwh_1r2"));
}

// Читает специальную часть секции, оставляя единый синтаксис путей и списка полей.
bool entry(Settings& s, const std::string& key, const std::string& value, const std::string& where) {
    using namespace settings_detail;
    if (key=="points") s.points=label(value,where);
    else if (key=="relative_to") s.relative_to=label(value,where);
    else if (key=="wall_label") {
        for (const auto& item:comma_list(value)) {
            const auto wall=label(item,where);
            if (std::find(s.walls.begin(),s.walls.end(),wall)!=s.walls.end())
                throw std::invalid_argument(where+": duplicate wall "+wall);
            s.walls.push_back(wall);
        }
    } else if (key=="rotor_radius") {
        s.rotor_radius=finite_real(value,where);
        if (!(s.rotor_radius>0.)) throw std::invalid_argument(where+": expected rotor_radius > 0");
    } else if (key=="S_ref") {
        s.area=finite_real(value,where);
        if (!(s.area>0.)) throw std::invalid_argument(where+": expected S_ref > 0");
    } else if (key=="buffer_size" || key=="interface") {
        const auto count=number_codec::parse_decimal(value,[&](const char* reason) {
            throw std::invalid_argument(where+": "+reason);
        });
        if (!count) throw std::invalid_argument(where+": expected "+key+" > 0");
        if (key=="buffer_size") s.buffer=count;
        else {
            if (count>std::numeric_limits<unsigned>::max())
                throw std::invalid_argument(where+": interface index is too large");
            s.interface_id=static_cast<unsigned>(count);
        }
    }
#ifdef AERO_HAS_ROTATION
    else return rotation::Revolutions::entry(s,key,value,where);
#else
    else return false;
#endif
    return true;
}

// Только для тяги требуется проекция суммарной силы после обмена MPI.
bool requests_thrust(const std::vector<std::string>& variables) {
    for (const auto& name:variables) if (name=="thrust" || name=="CT") return true;
    return false;
}

// Угловые столбцы могут сопровождать данные датчиков, нагрузки и шаг расчёта.
bool requests_angles(const std::vector<std::string>& variables) {
    for (const auto& name:variables) {
        const auto c=column(name);
        if (c>=Azimuth && c<=RelativeAzimuth) return true;
    }
    return false;
}

// Мощность вала требует того же интеграла, что и момент относительно оси.
bool requests_torque(const std::vector<std::string>& variables) {
    for (const auto& name:variables) if (name=="torque" || name=="power" || name=="CQ" || name=="CP_rotor") return true;
    return false;
}

// Проверяет наличие хотя бы одной явно запрошенной компоненты силы.
bool requests_force_vector(const std::vector<std::string>& variables) {
    for (const auto& name:variables) if (column(name)>=Fx && column(name)<=Fz) return true;
    return false;
}

// Выделяем геометрию плеч только при выводе векторного момента.
bool requests_moment_vector(const std::vector<std::string>& variables) {
    for (const auto& name:variables) if (column(name)>=Mx && column(name)<=Mz) return true;
    return false;
}

// Скалярные параметры шага, тяга и момент не используют скоростной напор.
bool needs_coefficients(const std::vector<std::string>& variables) {
    for (const auto& name: variables) {
        const unsigned c=column(name);
        if (c>=Cx && c<=Cza) return true;
    }
    return false;
}

// Для тяги и момента без коэффициентов опорная площадь не требуется.
void validate(const Settings& s, const std::vector<std::string>& variables, const std::string& prefix) {
    const bool relative=std::find(variables.begin(),variables.end(),"relative_azimuth")!=variables.end();
    if (s.interface_id && (s.forces() || !s.points.empty()))
        throw std::invalid_argument(prefix+"interface cannot be combined with points or wall_label");
    if (relative && !s.interface_id && s.relative_to.empty()) throw std::invalid_argument(prefix+"relative_azimuth requires relative_to");
    if (!relative && !s.relative_to.empty()) throw std::invalid_argument(prefix+"relative_to requires relative_azimuth");
    if (s.forces() && !s.points.empty()) throw std::invalid_argument(prefix+"choose points or wall_label");
    if (!s.forces() && s.area>0.) throw std::invalid_argument(prefix+"S_ref requires wall_label");
    const bool rotor=std::any_of(variables.begin(),variables.end(),[](const std::string& name){
        const auto c=column(name);
        return c>=RotorThrust && c<=RotorPower;
    });
    if (rotor && (!s.forces() || !s.rotor_radius))
        throw std::invalid_argument(prefix+"CT, CQ and CP_rotor require wall_label and rotor_radius");
    if (!rotor && s.rotor_radius)
        throw std::invalid_argument(prefix+"rotor_radius requires CT, CQ or CP_rotor");
    const bool dimensional=requests_thrust(variables) || requests_torque(variables) ||
                           requests_force_vector(variables) || requests_moment_vector(variables);
    if (s.forces() && !s.area && (!dimensional || needs_coefficients(variables)))
        throw std::invalid_argument(prefix+"S_ref required for wall force coefficients");
}
}
}
