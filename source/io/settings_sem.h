#pragma once
#include "settings_text.h"
#include "../bc/bc.h"
#include "../bc/sem/options.h"
#include <algorithm>
#include <limits>
#include <set>

namespace aero {
namespace settings_detail {
// Читает три компоненты оси, положения, скорости или масштаба по одному правилу.
inline Coordinate boundary_vector(const std::string& value, const std::string& where) {
    std::istringstream input(value);
    Coordinate result{};
    std::string token;
    for (double& component : result) {
        if (!(input>>token)) throw std::invalid_argument(where+": expected three coordinates");
        component = finite_real(token,where);
    }
    if (input>>token) throw std::invalid_argument(where+": unexpected coordinate");
    return result;
}

// Разбор настроек одного входа. Порядок строк относительно profile_ref произвольный.
class SemSettings {
    sem::Options values_{};       // Физические величины секции до проверки таблицы.
    bool enabled_ = false;        // По умолчанию профиль остаётся стационарным.
    std::set<std::string> seen_;  // Позволяет отличить ноль от пропуска и отловить дубликаты.

    // Проверяет, что заданная компонента скорости попадёт в граничное условие.
    static bool takes_velocity(BoundarySource source) {
        return source == BoundarySource::Profile || source == BoundarySource::Characteristic ||
               source == BoundarySource::Reference || source == BoundarySource::InteriorPressure;
    }

    // Выбирает единичное направление поперёк оси. Заданное пользователем
    // направление может иметь продольную составляющую, которую убираем проекцией.
    void prepare_frame(const Coordinate& axis, const std::string& where) {
        auto& e = values_.transverse;
        if (!seen_.count("turb_transverse"))
            e = cross3(axis,std::abs(axis[2])<.9 ? Coordinate{{0,0,-1}} : Coordinate{{0,1,0}});
        const double norm = coordinate_length(e);
        const auto across = e-axis*dot3(axis,e);
        const double length = coordinate_length(across);
        if (!(length>1.e-12*norm && std::isfinite(length)))
            throw std::invalid_argument(where+": turb_transverse must be independent of profile_axis");
        e = across*(1./length);
    }

    // Настраивает период второй координаты по дуге на максимуме огибающей.
    void prepare_window(const BoundaryProfile& profile, const std::string& where) {
        auto& p = values_;
        const auto& w = p.window;
        if (p.windowed && !(w[0]<w[1] && w[1]<w[2]))
            throw std::invalid_argument(where+": expected increasing turb_window limits and peak");
        if (p.geometry==sem::Geometry::Cartesian) return;
        if (!p.windowed || w[0]<0. || (!profile.rows.empty() &&
            (w[0]<profile.rows.front().radius || w[2]>profile.rows.back().radius)))
            throw std::invalid_argument(where+": cylindrical SEM needs a nonnegative turb_window inside profile");
        const double n = std::round(sem::circumference*w[1]/p.length[2]);
        if (!(n>=6. && n<std::numeric_limits<int>::max()))
            throw std::invalid_argument(where+": cylindrical SEM needs at least 6 representable sectors");
        p.period = static_cast<unsigned>(n);
    }

public:
    // Выделяет зарезервированные ключи до обычной обработки неизвестных строк.
    static bool accepts(const std::string& key) {
        return key.compare(0,10,"synthetic_")==0 || key.compare(0,5,"turb_")==0;
    }

    // Поддерживает оба разделителя bc.txt и проверяет значение до сужения типа.
    void read(const std::string& key, const std::string& line, const std::string& where) {
        if (!seen_.insert(key).second) throw std::invalid_argument(where+": duplicate "+key);
        auto value = trim(line.substr(key.size()));
        if (!value.empty() && value.front()=='=') value = trim(value.substr(1));
        if (key == "synthetic_turbulence") {
            const auto mode = lower_value(value);
            if (mode!="on" && mode!="off") throw std::invalid_argument(where+": expected on or off");
            enabled_ = mode=="on";
        } else if (key == "synthetic_method") {
            if (lower_value(value)!="sem") throw std::invalid_argument(where+": expected SEM");
        } else if (key == "turb_geometry") {
            const auto geometry = lower_value(value);
            if (geometry=="cylindrical") values_.geometry = sem::Geometry::Cylindrical;
            else if (geometry=="cartesian") values_.geometry = sem::Geometry::Cartesian;
            else throw std::invalid_argument(where+": expected cartesian or cylindrical");
        } else if (key == "turb_rms") values_.rms = boundary_vector(value,where);
        else if (key == "turb_length") values_.length = boundary_vector(value,where);
        else if (key == "turb_transverse") values_.transverse = boundary_vector(value,where);
        else if (key == "turb_window") {
            values_.window = boundary_vector(value,where);
            values_.windowed = true;
        } else if (key == "turb_ramp_time") values_.ramp_time = finite_real(value,where);
        else if (key == "turb_convection_speed") values_.convection = finite_real(value,where);
        else if (key == "turb_seed") {
            const double seed = finite_real(value,where);
            if (seed<0. || seed>std::numeric_limits<unsigned>::max() || seed!=std::floor(seed))
                throw std::invalid_argument(where+": expected uint32 turb_seed");
            values_.seed = static_cast<unsigned>(seed);
        } else throw std::invalid_argument(where+": unknown SEM parameter "+key);
    }

    // Пропуск переключателя при наличии настроек — ошибка. Явный off позволяет
    // сохранять параметры варианта в файле без запуска генератора.
    bool enabled(const std::string& where) const {
        if (!seen_.empty() && !seen_.count("synthetic_turbulence"))
            throw std::invalid_argument(where+": missing synthetic_turbulence");
        return enabled_;
    }

    // Привязывает скорости и длины к прочитанной таблице в единицах задачи.
    void bind(BoundaryProfile& profile, const FreeBoundaryRules& rules, const std::string& where) {
        if ((profile.columns & GasColumns)!=GasColumns || !takes_velocity(rules.superin.source) ||
            !takes_velocity(rules.inflow.source))
            throw std::invalid_argument(where+": SEM requires ro u_x u_r p and profile-based inflow and superin");
        auto& p = values_;
        if (!seen_.count("turb_rms") || !seen_.count("turb_length"))
            throw std::invalid_argument(where+": SEM requires turb_rms and turb_length");
        for (double rms : p.rms) if (rms<0.) throw std::invalid_argument(where+": negative turb_rms");
        for (double length : p.length) if (length<=0.) throw std::invalid_argument(where+": nonpositive turb_length");
        if (p.ramp_time<0.) throw std::invalid_argument(where+": negative turb_ramp_time");
        prepare_frame(profile.axis,where);
        prepare_window(profile,where);
        if (!seen_.count("turb_convection_speed")) {
            if (profile.uniform) {
                const auto* q = rules.reference.primitive;
                p.convection = dot3(profile.axis,Coordinate{{q[2],q[3],q[4]}});
            } else {
                for (const auto& row : profile.rows) p.convection = std::max(p.convection,row.axial);
            }
        }
        if (!(p.convection>0. && std::isfinite(p.convection)))
            throw std::invalid_argument(where+": specify positive turb_convection_speed");
        if (!seen_.count("turb_seed")) p.seed = 12345;
        profile.synthetic = std::make_shared<const sem::Options>(p);
    }
};
}
}
