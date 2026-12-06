#include "combine.h"
#include "table_reader.h"
#include "../../source/io/output_paths.h"
#include "../../source/io/utf8_label.h"
#include <algorithm>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <utility>

namespace aero {
namespace fwh_combine {
namespace {
// Связь между операцией и аргументом. Перестановка вычисляется по именам один раз.
struct Argument {
    size_t signal;               // Индекс строки входной либо промежуточной метки.
    std::vector<size_t> columns; // Для каждого выходного микрофона даёт номер столбца аргумента.
};

// Рабочее состояние одной метки. Промежуточные давления хранятся только в row.
struct Signal {
    Row row;                                    // Буфер текущего отсчёта.
    std::unique_ptr<TableReader> input;          // Читатель только исходной метки.
    std::vector<Argument> arguments;             // Подготовленные входы sum или mean.
    std::unique_ptr<fwh::TableWriter> output;    // Писатель создаётся при наличии записи в [write].
    bool needed=false;                          // Метка участвует в получении выбранных результатов.
};

// Подготавливает перестановку столбцов и указывает первый различающийся микрофон.
Argument match(const std::vector<Definition>& defs,const std::vector<Signal>& signals,size_t first,size_t id) {
    const auto& names=signals[id].row.names;
    const auto& expected=signals[first].row.names;
    std::map<std::string,size_t> indices;
    for (size_t j=0;j<names.size();++j) indices.emplace(names[j],j);
    Argument result{id,{}};
    result.columns.reserve(expected.size());
    for (const auto& name:expected) {
        const auto it=indices.find(name);
        if (it==indices.end()) throw FieldError(defs[id].name+" vs "+defs[first].name+": missing microphone "+name);
        result.columns.push_back(it->second);
    }
    if (expected.size()!=names.size()) {
        for (const auto& name:names) if (std::find(expected.begin(),expected.end(),name)==expected.end())
            throw FieldError(defs[id].name+" vs "+defs[first].name+": extra microphone "+name);
    }
    return result;
}

// Делит путь на каталог и имя. Идентификатор каталога распознаёт также пути через ссылки или «..».
std::pair<std::string,std::string> destination(const std::string& path) {
    const auto slash=path.find_last_of("/\\");
    const auto filename=path.substr(slash+1);
    const auto directory=slash==std::string::npos ? "." : path.substr(0,slash+1);
#ifdef _WIN32
    return {directory,lower_keyword(filename)};
#else
    return {directory,filename};
#endif
}

// Проверяет пути всех выбранных результатов, в том числе совпадение имён ещё не созданных файлов.
void prepare_destinations(const std::string& config,const std::vector<Definition>& defs) {
    std::vector<std::string> paths;
    for (const auto& def:defs) {
        const auto& path=def.output;
        if (path.empty()) continue;
        const auto dest=destination(path);
        create_output_directory(dest.first);
        if (same_file(path.c_str(),config.c_str())) throw FieldError("Output refers to configuration: "+path);
        for (const auto& input:defs) if (!input.input.empty() && same_file(path.c_str(),input.input.c_str()))
            throw FieldError("Output refers to input "+input.name+": "+path);
        for (const auto& previous:paths) {
            const auto other=destination(previous);
            if (same_file(path.c_str(),previous.c_str()) ||
                (dest.second==other.second && same_file(dest.first.c_str(),other.first.c_str())))
                throw FieldError("Duplicate output path: "+path);
        }
        paths.push_back(path);
    }
}

// Отображает время с точностью файла для диагностики несовпадающей строки или конца истории.
std::string timestamp(const Row& row) {
    if (!row.available) return "EOF";
    std::ostringstream text;
    text<<std::setprecision(std::numeric_limits<double>::max_digits10)<<row.time;
    return text.str();
}

// Суммирует один отсчёт с поправкой Ноймайера для вкладов противоположного знака.
// mean делит результат на число аргументов данного выражения, включая промежуточные метки.
void evaluate(size_t index,const std::vector<Definition>& defs,std::vector<Signal>& signals) {
    auto& signal=signals[index];
    auto& out=signal.row;
    const size_t first=signal.arguments.front().signal;
    const auto& base=signals[first].row;
    out.available=base.available;
    out.time=base.time;
    for (const auto& arg:signal.arguments) {
        const auto& other=signals[arg.signal].row;
        if (base.available!=other.available || (base.available && base.time!=other.time))
            throw FieldError(defs[index].name+": time mismatch: "+defs[first].name+"="+timestamp(base)+
                             ", "+defs[arg.signal].name+"="+timestamp(other));
    }
    if (!out.available) return;
    const long double divisor=defs[index].operation==Operation::Mean ? static_cast<long double>(signal.arguments.size()) : 1.L;
    for (size_t j=0;j<out.names.size();++j) {
        long double sum=0.,correction=0.;
        for (const auto& arg:signal.arguments) {
            const long double p=signals[arg.signal].row.pressure[arg.columns[j]];
            const long double next=sum+p;
            correction+=std::abs(sum)>=std::abs(p) ? (sum-next)+p : (p-next)+sum;
            sum=next;
        }
        out.pressure[j]=static_cast<double>((sum+correction)/divisor);
        if (!std::isfinite(out.pressure[j])) throw FieldError(defs[index].name+": pressure overflow for "+out.names[j]);
    }
}
}

void combine(const std::string& config) {
    const auto defs=read_config(config);
    std::vector<Signal> signals(defs.size());
    // Обратный обход находит входы [write]. Хвост цепочки указывает только на уже объявленные метки.
    for (size_t end=defs.size();end>0;--end) {
        const size_t i=end-1;
        if (!defs[i].output.empty()) signals[i].needed=true;
        if (signals[i].needed) for (const auto arg:defs[i].arguments) signals[arg].needed=true;
    }
    std::vector<size_t> active;
    for (size_t i=0;i<defs.size();++i) {
        auto& signal=signals[i];
        if (!signal.needed) continue;
        active.push_back(i);
        if (defs[i].operation==Operation::Signal)
            signal.input.reset(new TableReader(defs[i].name,defs[i].input,signal.row));
        else {
            const auto first=defs[i].arguments.front();
            signal.row.names=signals[first].row.names;
            signal.row.pressure.resize(signal.row.names.size());
            for (size_t arg:defs[i].arguments) signal.arguments.push_back(match(defs,signals,first,arg));
        }
    }
    prepare_destinations(config,defs);
    std::vector<size_t> outputs;
    for (size_t i:active) if (!defs[i].output.empty()) {
        signals[i].output.reset(new fwh::TableWriter(defs[i].output,signals[i].row.names));
        outputs.push_back(i);
    }
    bool more=true;
    while (more) {
        more=false;
        for (size_t i:active) {
            auto& signal=signals[i];
            if (signal.input) signal.input->next(signal.row);
            else evaluate(i,defs,signals);
            if (!signal.row.available) continue;
            more=true;
            if (signal.output) signal.output->row(signal.row.time,signal.row.pressure.data());
        }
    }
    for (size_t i:outputs) signals[i].output->finish();
    for (size_t i:outputs) {
        signals[i].output->publish();
        std::cout<<defs[i].name<<" -> "<<defs[i].output<<'\n';
    }
}
}
}
