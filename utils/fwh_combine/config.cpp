#include "combine.h"
#include "../fwh/config_text.h"
#include <map>
#include <set>

namespace aero {
namespace fwh_combine {
namespace {
using Symbols=std::map<std::string,size_t>;

// Находит объявленную ранее метку, в том числе промежуточный результат.
size_t lookup(const Symbols& symbols,const std::string& name,const std::string& where) {
    const auto it=symbols.find(fwh::identifier(name,where));
    if (it==symbols.end()) throw std::invalid_argument(where+": undefined label '"+name+"'");
    return it->second;
}

// Разбирает вызов sum или mean с одним или несколькими аргументами-метками.
void expression(Definition& target,const std::string& value,const Symbols& symbols,const std::string& where) {
    const size_t open=value.find('(');
    if (open==std::string::npos || value.back()!=')') throw std::invalid_argument(where+": expected sum(...) or mean(...)");
    const auto command=settings_detail::trim(value.substr(0,open));
    if (command=="sum") target.operation=Operation::Sum;
    else if (command=="mean") target.operation=Operation::Mean;
    else throw std::invalid_argument(where+": unknown operation '"+command+"'");
    size_t first=open+1;
    for (;;) {
        const size_t end=value.find_first_of(",)",first);
        const auto name=settings_detail::trim(value.substr(first,end-first));
        target.arguments.push_back(lookup(symbols,name,where));
        if (value[end]==')') {
            if (end!=value.size()-1) throw std::invalid_argument(where+": unexpected text after ')'");
            break;
        }
        first=end+1;
    }
}
}

// Возвращает проверенные описания таблиц в порядке секций файла конфигурации.
std::vector<Definition> read_config(const std::string& path) {
    auto input=settings_detail::open(path);
    const auto directory=path.substr(0,path.find_last_of("/\\")+1);
    std::vector<Definition> definitions;
    Symbols symbols;
    std::set<std::string> sections;
    std::string section,line,where;
    size_t number=0;
    while (settings_detail::next_line(input,path,number,line,where)) {
        if (line.front()=='[') {
            if (line!="[signals]" && line!="[operations]" && line!="[write]")
                throw std::invalid_argument(where+": unknown section "+line);
            if (!sections.insert(line).second) throw std::invalid_argument(where+": duplicate section "+line);
            section=line;
            continue;
        }
        const size_t equal=line.find('=');
        if (section.empty() || equal==std::string::npos) throw std::invalid_argument(where+": expected section and label = value");
        const auto name=fwh::identifier(settings_detail::trim(line.substr(0,equal)),where);
        const auto value=settings_detail::trim(line.substr(equal+1));
        if (section=="[write]") {
            auto& target=definitions[lookup(symbols,name,where)];
            if (!target.output.empty()) throw std::invalid_argument(where+": duplicate [write] label '"+name+"'");
            target.output=fwh::input_path(directory,value,where);
            if (target.output.size()<4 || lower_keyword(target.output.substr(target.output.size()-4))!=".dat")
                throw std::invalid_argument(where+": expected a .dat output path");
        } else {
            if (symbols.count(name)) throw std::invalid_argument(where+": duplicate label '"+name+"'");
            Definition target{name,Operation::Signal,{},{},{}};
            if (section=="[signals]") target.input=fwh::input_path(directory,value,where);
            else expression(target,value,symbols,where);
            symbols.emplace(name,definitions.size());
            definitions.push_back(std::move(target));
        }
    }
    if (input.bad() || !input.eof()) throw std::runtime_error("Cannot read "+path);
    if (definitions.empty()) throw std::invalid_argument(path+": expected input signals");
    return definitions;
}
}
}
