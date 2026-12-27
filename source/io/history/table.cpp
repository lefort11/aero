#include "table.h"
#ifdef AERO_HAS_ROTATION
#include "../../rotation/history.h"
#include "../../rotation/revolutions.h"
#endif
#include "../settings_text.h"
#include <iomanip>
#include <set>

namespace aero {
namespace history {
// Отличает первую числовую координату от необязательного имени точки.
static bool numeric(const std::string& token) {
    std::istringstream input(token);
    input.imbue(std::locale::classic());
    double x;
    return (input>>x) && input.eof();
}

// Пустые строки и комментарии обрабатываются так же, как в остальных файлах задачи.
std::vector<Point> read_points(const std::string& path, unsigned dimension) {
    using namespace settings_detail;
    auto input=settings_detail::open(path);
    std::vector<Point> result;
    std::set<std::string> names;
    std::string line,where;
    std::size_t row=0;
    while (next_line(input,path,row,line,where)) {
        std::istringstream fields(line);
        std::string token;
        fields>>token;
        Point point{};
        const bool unnamed=numeric(token);
        point.name=unnamed ? "P"+std::to_string(result.size()+1) : token;
        if (point.name.find_first_of(",\"")!=std::string::npos || !names.insert(point.name).second)
            throw FieldError(where+": invalid or duplicate probe name: "+point.name);
        unsigned n=0;
        if (unnamed) point.xyz[n++]=finite_real(token,where);
        while (fields>>token) {
            if (n==3) throw FieldError(where+": too many coordinates");
            point.xyz[n++]=finite_real(token,where);
        }
        if (n<dimension) throw FieldError(where+": missing probe coordinates");
        result.push_back(std::move(point));
    }
    if (!input.eof() || result.empty()) throw FieldError(path+": expected a nonempty point list");
    return result;
}

// Ось y лежит в плоскости xy. У вертикального потока выбираем направление +y.
void Reference::prepare(double rho, double p, Coordinate velocity, double area) {
    pressure=p;
    divisor=.5*rho*dot3(velocity,velocity)*area;
    if (!(divisor>0. && std::isfinite(divisor)))
        throw FieldError("history: force coefficients require nonzero freestream speed and positive S_ref");
    x=velocity*(1./coordinate_length(velocity));
    const double xy=std::hypot(x[0],x[1]);
    y=xy>0. ? Coordinate{{-x[1]/xy,x[0]/xy,0.}} : Coordinate{{0.,1.,0.}};
    z=cross3(x,y);
}

// Нормировка по скорости конца лопасти остаётся определённой на висении.
// Для CQ переходим от момента газа к моменту привода в направлении вращения.
void Reference::prepare_rotor(double rho,double radius,double omega) {
    const double tip=std::abs(omega)*radius;
    rotor_force=rho*std::acos(-1.)*radius*radius*tip*tip;
    rotor_moment=-std::copysign(rotor_force*radius,omega);
    rotor_power=rotor_force*tip;
    if (!(rho>0. && radius>0. && rotor_force>0. && rotor_power>0. && rotor_moment!=0. &&
          std::isfinite(rotor_force) && std::isfinite(rotor_moment) && std::isfinite(rotor_power)))
        throw FieldError("history.txt: rotor coefficients require nonzero omega and finite rotor scales");
}

// После суммирования по MPI преобразуем нагрузку один раз для мгновенной и средней таблиц.
WallValues Reference::loads(Coordinate force, double torque, double drive) const {
    WallValues values{};
    if (!std::isfinite(torque)) throw FieldError("history: nonfinite torque");
    if (!std::isfinite(drive)) throw FieldError("history: nonfinite shaft power");
    values[Power-Cx]=drive;
    values[Torque-Cx]=torque;
    if (thrust_axis) {
        const double thrust=dot3(force,*thrust_axis);
        if (!std::isfinite(thrust)) throw FieldError("history: nonfinite thrust");
        values[Thrust-Cx]=thrust;
    }
    if (rotor_force) {
        values[RotorThrust-Cx]=values[Thrust-Cx]/rotor_force;
        values[RotorTorque-Cx]=torque/rotor_moment;
        values[RotorPower-Cx]=drive/rotor_power;
        for (auto k:{RotorThrust,RotorTorque,RotorPower})
            if (!std::isfinite(values[k-Cx])) throw FieldError("history: nonfinite rotor coefficient");
    }
    if (!divisor) return values;
    for (double& value:force) {
        value/=divisor;
        if (!std::isfinite(value)) throw FieldError("history: nonfinite wall force");
    }
    for (unsigned i=0;i<3;++i) values[i]=force[i];
    values[Cxa-Cx]=dot3(force,x);
    values[Cya-Cx]=dot3(force,y);
    values[Cza-Cx]=dot3(force,z);
    return values;
}

// Заголовок остаётся одинаковым при смене числа процессов и исполнителя.
void Table::open(const std::string& directory, const OutputZone& zone, const std::vector<Point>& points) {
    path_=directory+"/"+zone.file;
    limit_=zone.monitor->buffer;
#ifdef AERO_HAS_ROTATION
    angles_=zone.monitor->angles;
    turns_=zone.monitor->turns;
#endif
    if (std::ifstream(path_.c_str())) throw FieldError("History already exists: "+path_);
    out_.open(path_.c_str());
    out_.imbue(std::locale::classic());
    out_<<std::setprecision(std::numeric_limits<double>::max_digits10)<<"step,time";
#ifdef AERO_HAS_ROTATION
    if (turns_) {
        turns_->header(out_,zone);
        out_<<'\n';
        flush();
        return;
    }
#endif
    for (const auto& point:points)
        for (const auto& name:zone.variables)
            if (!common(column(name))) out_<<','<<point.name<<'.'<<name;
    for (const auto& name:zone.variables) {
        const unsigned c=column(name);
        if (!common(c)) continue;
        extra_.push_back(c);
        out_<<','<<name;
    }
    out_<<'\n';
    flush();
}

// Значения поля уже интерполированы в пространстве, время принадлежит принятому слою.
void Table::append(std::uint64_t step, double time, const Step& info, const std::vector<double>& values,
                   const WallValues* loads,const InterfaceValues* joint) {
#ifdef AERO_HAS_ROTATION
    if (turns_) {
        if (!loads) throw FieldError("Missing revolution loads: "+path_);
        // При длинном расчёте результат нужен сразу после полного оборота.
        // На промежуточных физических шагах обращений к файлу нет.
        if (turns_->sample(out_,step,time,*loads)) flush();
        return;
    }
#endif
    out_<<step<<','<<time;
    for (const double value:values) out_<<','<<value;
    for (unsigned c:extra_) {
        if (c==Courant) out_<<','<<info.cfl;
        else if (c==Dt || c==DtMin) out_<<','<<info.dt;
        else if (c==DtMax) out_<<','<<info.maximum;
#ifdef AERO_HAS_ROTATION
        else if (c==Azimuth && angles_) out_<<','<<angles_->azimuth(time);
        else if (c==Revolutions && angles_) out_<<','<<angles_->revolutions(time);
        else if (c==RelativeAzimuth && angles_) out_<<','<<angles_->relative(time);
#endif
        else if (c>=Cx && c<=RotorPower && loads) out_<<','<<(*loads)[c-Cx];
        else if (c>=InterfaceArea && c<End && joint) out_<<','<<(*joint)[c-InterfaceArea];
        else throw FieldError("Missing history value: "+path_);
    }
    out_<<'\n';
    if (++pending_>=limit_ || !out_) flush();
}

// Проверка после flush ловит также ошибки отложенной записи файловой системы.
void Table::flush() {
    out_.flush();
    if (!out_) throw FieldError("Cannot write history: "+path_);
    pending_=0;
}
}
}
