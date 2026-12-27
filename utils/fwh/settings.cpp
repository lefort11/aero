#include "settings.h"
#include "config_text.h"
#include <algorithm>
#include <climits>
#include <limits>
#include <set>

namespace aero {
namespace fwh {
namespace {
using namespace settings_detail;

// Читает три конечные компоненты. Пробел и запятая равноправны между компонентами.
Coordinate vector3(std::string text,const std::string& where) {
    std::replace(text.begin(),text.end(),',',' ');
    return token_vector<Coordinate>(text,where,": expected three components",": too many components");
}

// Читает целочисленный параметр без отрицательных значений и дробной части.
int integer(const std::string& text,const std::string& where) {
    if (text.empty() || text.find_first_not_of("0123456789")!=std::string::npos)
        throw std::invalid_argument(where+": expected nonnegative integer");
    unsigned long n;
    try { n=std::stoul(text); }
    catch (const std::out_of_range&) { throw std::invalid_argument(where+": integer out of range"); }
    if (n>INT_MAX) throw std::invalid_argument(where+": integer out of range");
    return static_cast<int>(n);
}
}

// Загружает и проверяет настройки FW-H из файла path, сохраняя порядок поверхностей и микрофонов.
Settings read_settings(const std::string& path) {
    using namespace settings_detail;
    Settings s;
    s.directory=path.substr(0,path.find_last_of("/\\")+1);
    s.tmin=-std::numeric_limits<double>::infinity();
    s.tmax=std::numeric_limits<double>::infinity();
    auto file=open(path);
    std::string line,where,section;
    std::set<std::string> keys,sections;
    double mach=0.;
    Coordinate direction{};
    size_t number=0;
    while (next_line(file,path,number,line,where)) {
        if (line.front()=='[' && line.back()==']') {
            section=trim(line.substr(1,line.size()-2));
            if (section.compare(0,8,"surface ")==0) {
                s.surfaces.emplace_back();
                s.surfaces.back().label=identifier(trim(section.substr(8)),where);
                section="surface "+lower_value(s.surfaces.back().label);
            } else if (section!="fwh" && section!="microphones") throw std::invalid_argument(where+": unknown section");
            if (!sections.insert(section).second) throw std::invalid_argument(where+": duplicate section");
            keys.clear();
            continue;
        }
        const auto sep=line.find('=');
        if (sep==std::string::npos) throw std::invalid_argument(where+": expected key = value");
        const auto key=trim(line.substr(0,sep)), value=trim(line.substr(sep+1));
        if (!keys.insert(key).second && !(key=="history" && section.compare(0,8,"surface ")==0))
            throw std::invalid_argument(where+": duplicate key "+key);
        if (section=="microphones") {
            s.names.push_back(identifier(key,where));
            s.microphones.push_back(vector3(value,where));
        } else if (section.compare(0,8,"surface ")==0) {
            auto& surface=s.surfaces.back();
            if (key=="mesh") surface.mesh=input_path(s.directory,value,where);
            else if (key=="history") surface.history.push_back(input_path(s.directory,value,where));
            else if (key=="sources") {
                surface.sources.clear();
                visit_comma_list(value,[&](const std::string& name) {
                    if (name!="thickness" && name!="loading" && name!="total")
                        throw std::invalid_argument(where+": expected thickness, loading or total");
                    surface.sources.push_back(name);
                });
            }
            else if ((key=="normals" || key=="inside") && surface.normals.empty()) {
                if (key=="inside") {
                    surface.inside=vector3(value,where);
                    surface.normals="inside";
                } else if (value=="mesh" || value=="flip") surface.normals=value;
                else throw std::invalid_argument(where+": expected normals = mesh or flip");
            } else throw std::invalid_argument(where+": unknown or conflicting surface key "+key);
        } else if (section=="fwh") {
            s.options.push_back(line);
            if (key=="c0") s.medium.sound=finite_real(value,where);
            else if (key=="mach") mach=finite_real(value,where);
            else if (key=="direction") direction=vector3(value,where);
            else if (key=="terms") {
                s.terms.clear();
                visit_comma_list(value,[&](const std::string& name) {
                    Term term;
                    if (name=="total") term=Term::Total;
                    else if (name=="1/r") term=Term::Far;
                    else if (name=="1/r2") term=Term::Near;
                    else throw std::invalid_argument(where+": expected total, 1/r or 1/r2");
                    if (std::find(s.terms.begin(),s.terms.end(),term)!=s.terms.end())
                        throw std::invalid_argument(where+": duplicate term "+name);
                    s.terms.push_back(term);
                });
            }
            else if (key=="dt") s.dt=finite_real(value,where);
            else if (key=="tmin") s.tmin=finite_real(value,where);
            else if (key=="tmax") s.tmax=finite_real(value,where);
            else if (key=="omp_ntr") s.threads=integer(value,where);
            else if (key=="block_mib") {
                if (value!="auto") {
                    s.block_mib=static_cast<size_t>(integer(value,where+" block_mib"));
                    if (!s.block_mib || s.block_mib>std::numeric_limits<size_t>::max()/(1024*1024))
                        throw std::invalid_argument(where+": block_mib must be auto or a positive MiB count");
                }
            }
            else if (key=="backend" && (value=="cpu" || value=="cuda" || value=="gpu" || value=="hip")) {
#ifndef AERO_WITH_HIP
                if (value=="hip") throw std::invalid_argument(where+": backend=hip requires a HIP build");
#endif
                s.cuda=value!="cpu";
            }
            else if ((key=="device" || key=="devices") && s.devices.empty()) {
                s.devices=device_ids(value,where,true);
                if (s.devices.empty() || (key=="device" && s.devices.size()!=1))
                    throw std::invalid_argument(where+": invalid device list");
            } else throw std::invalid_argument(where+": invalid FW-H option "+key);
        } else throw std::invalid_argument(where+": expected section");
    }
    if (s.medium.sound<=0. || s.dt<=0. || mach<0. || mach>=1. || s.tmin>s.tmax)
        throw std::invalid_argument(path+": require c0, dt > 0, 0 <= mach < 1 and tmin <= tmax");
    if (s.surfaces.empty() || s.names.empty()) throw std::invalid_argument(path+": expected surfaces and microphones");
    std::set<std::string> files;
    for (const auto& surface:s.surfaces) for (const auto& source:surface.sources) for (Term term:s.terms)
        if (!files.insert(lower_value(table_name(surface,term,source))).second)
            throw std::invalid_argument(path+": output table names overlap: "+table_name(surface,term,source));
    for (auto& item:s.surfaces) {
        if (!item.sources.front().empty() && item.normals.empty()) item.normals="mesh";
        if (item.mesh.empty() || item.history.empty() || item.normals.empty())
            throw std::invalid_argument(item.label+": expected mesh, history and inside or normals");
    }
    const double length=coordinate_length(direction);
    if (mach>0. && !(length>0. && std::isfinite(length))) throw std::invalid_argument(path+": expected nonzero direction");
    if (mach>0.) s.medium.mach=(direction*(1./length))*mach;
    s.medium.wind=s.medium.mach*s.medium.sound;
    s.medium.beta2=(1.-mach)*(1.+mach);
    return s;
}
}
}
