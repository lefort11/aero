#include "combine.h"
#include "table_reader.h"
#include "../../source/io/output_paths.h"
#include "../../source/io/utf8_label.h"
#include <algorithm>
#include <charconv>
#include <exception>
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

// Рабочее состояние одной метки. Заголовок общий для всех строк пакета.
struct Signal {
    // Имена столбцов исходной таблицы.
    std::vector<std::string> names;
    // Строки отсчётов для совместной обработки.
    std::vector<Row> rows;
    std::unique_ptr<TableReader> input;          // Читатель только исходной метки.
    std::vector<Argument> arguments;             // Подготовленные входы sum или mean.
    std::unique_ptr<fwh::TableWriter> output;    // Писатель создаётся при наличии записи в [write].
    bool needed=false;                          // Метка участвует в получении выбранных результатов.
};

// Подготавливает перестановку столбцов и указывает первый различающийся микрофон.
Argument match(const std::vector<Definition>& defs,const std::vector<Signal>& signals,size_t first,size_t id) {
    const auto& names=signals[id].names;
    const auto& expected=signals[first].names;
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
void evaluate(size_t index,size_t row,const std::vector<Definition>& defs,std::vector<Signal>& signals) {
    auto& signal=signals[index];
    auto& out=signal.rows[row];
    const size_t first=signal.arguments.front().signal;
    const auto& base=signals[first].rows[row];
    out.available=base.available;
    out.time=base.time;
    for (const auto& arg:signal.arguments) {
        const auto& other=signals[arg.signal].rows[row];
        if (base.available!=other.available || (base.available && base.time!=other.time))
            throw FieldError(defs[index].name+": time mismatch: "+defs[first].name+"="+timestamp(base)+
                             ", "+defs[arg.signal].name+"="+timestamp(other));
    }
    if (!out.available) return;
    const long double divisor=defs[index].operation==Operation::Mean ? static_cast<long double>(signal.arguments.size()) : 1.L;
    for (size_t j=0;j<signal.names.size();++j) {
        long double sum=0.,correction=0.;
        for (const auto& arg:signal.arguments) {
            const long double p=signals[arg.signal].rows[row].pressure[arg.columns[j]];
            const long double next=sum+p;
            correction+=std::abs(sum)>=std::abs(p) ? (sum-next)+p : (p-next)+sum;
            sum=next;
        }
        out.pressure[j]=static_cast<double>((sum+correction)/divisor);
        if (!std::isfinite(out.pressure[j])) throw FieldError(defs[index].name+": pressure overflow for "+signal.names[j]);
    }
}

// Ошибки не покидают область OpenMP. При нескольких сбоях сообщаем первый по индексу.
template<class Function>
void distribute(size_t count,int threads,const Function& work) {
    if (threads==1 || count<2) {
        for (size_t i=0;i<count;++i) work(i);
        return;
    }
    std::vector<std::exception_ptr> errors(count);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (size_t i=0;i<count;++i) {
        try { work(i); }
        catch (...) { errors[i]=std::current_exception(); }
    }
    for (const auto& error:errors) if (error) std::rethrow_exception(error);
}

// Преобразуем числа без общей локали и передаём потоку вывода пакет целиком.
void write_rows(Signal& signal,size_t count) {
    std::string text;
    const auto append=[&](double value) {
        char buffer[32];
        const auto result=std::to_chars(buffer,buffer+sizeof(buffer),value,std::chars_format::general,
                                        std::numeric_limits<double>::max_digits10);
        if (result.ec!=std::errc{}) throw FieldError("Cannot format pressure table");
        text.append(buffer,result.ptr);
    };
    for (size_t r=0;r<count;++r) {
        const auto& row=signal.rows[r];
        if (!row.available) break;
        append(row.time);
        for (const auto value:row.pressure) {
            text+='\t';
            append(value);
        }
        text+='\n';
    }
    signal.output->rows(text);
}
}

// Загружает описание объединения и записывает выходные таблицы с заданным числом потоков.
void combine(const std::string& config,int threads) {
    const auto defs=read_config(config);
    std::vector<Signal> signals(defs.size());
    // Обратный обход находит входы [write]. Хвост цепочки указывает только на уже объявленные метки.
    for (size_t end=defs.size();end>0;--end) {
        const size_t i=end-1;
        if (!defs[i].output.empty()) signals[i].needed=true;
        if (signals[i].needed) for (const auto arg:defs[i].arguments) signals[arg].needed=true;
    }
    std::vector<size_t> inputs,operations,outputs;
    size_t bytes_per_row=0;
    for (size_t i=0;i<defs.size();++i) {
        auto& signal=signals[i];
        if (!signal.needed) continue;
        if (defs[i].operation==Operation::Signal) {
            signal.input.reset(new TableReader(defs[i].name,defs[i].input,signal.names));
            inputs.push_back(i);
        } else {
            const auto first=defs[i].arguments.front();
            signal.names=signals[first].names;
            for (size_t arg:defs[i].arguments) signal.arguments.push_back(match(defs,signals,first,arg));
            operations.push_back(i);
        }
        if (!defs[i].output.empty()) outputs.push_back(i);
        bytes_per_row+=sizeof(Row)+signal.names.size()*sizeof(double);
    }
    if (outputs.empty()) return;
    prepare_destinations(config,defs);
    for (size_t i:outputs)
        signals[i].output.reset(new fwh::TableWriter(defs[i].output,signals[i].names,true));

    // Ограничиваем объём буферов независимо от длины истории.
    const size_t batch=std::max<size_t>(1,std::min<size_t>(256,8*1024*1024/bytes_per_row));
    const size_t jobs=std::max({inputs.size(),outputs.size(),operations.empty() ? size_t(1) : batch});
    if (jobs<static_cast<size_t>(threads)) threads=static_cast<int>(jobs);
    for (auto& signal:signals) if (signal.needed) {
        signal.rows.resize(batch);
        for (auto& row:signal.rows) row.pressure.resize(signal.names.size());
    }
    std::cout<<"FW-H combine: "<<threads<<" thread(s), "<<inputs.size()<<" inputs, "<<outputs.size()<<" outputs"<<std::endl;
    for (;;) {
        // Один поток на файл сохраняет порядок чтения и проверки времени.
        distribute(inputs.size(),threads,[&](size_t k) {
            auto& signal=signals[inputs[k]];
            bool more=true;
            for (auto& row:signal.rows) {
                if (more) signal.input->next(row);
                else row.available=false;
                more=row.available;
            }
        });
        size_t rows=batch;
        while (rows && std::none_of(inputs.begin(),inputs.end(),[&](size_t i) {
            return signals[i].rows[rows-1].available;
        })) --rows;
        if (!rows) break;
        // Внутри отсчёта выполняем зависимые операции в порядке объявления.
        if (!operations.empty()) distribute(rows,threads,[&](size_t r) {
            for (size_t i:operations) evaluate(i,r,defs,signals);
        });
        distribute(outputs.size(),threads,[&](size_t k) {
            write_rows(signals[outputs[k]],rows);
        });
        if (rows<batch) break;
    }
    for (size_t i:outputs) signals[i].output->finish();
    for (size_t i:outputs) {
        signals[i].output->publish();
        std::cout<<defs[i].name<<" -> "<<defs[i].output<<'\n';
    }
}
}
}
