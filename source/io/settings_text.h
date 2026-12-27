#ifndef AERO_IO_SETTINGS_TEXT_H
#define AERO_IO_SETTINGS_TEXT_H

#include "../timestep/local_step_mode.h"
#include "utf8_label.h"
#include <cctype>
#include <set>
#include <fstream>
#include <cmath>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace aero {
namespace settings_detail {
// Читаем весь токен с десятичной точкой, независимо от системной локали.
inline double finite_real(const std::string& text, const std::string& where) {
    std::istringstream stream(text);
    stream.imbue(std::locale::classic());
    double value;
    if (!(stream >> value) || !stream.eof() || !std::isfinite(value))
        throw std::invalid_argument(where + ": expected a finite number");
    return value;
}

// Приводит значение настройки к нижнему регистру для сравнения ключевых слов.
inline std::string lower_value(std::string value) {
    return lower_keyword(std::move(value));
}

// Для implicit.txt и control.txt разбираем режим и предел шага одинаково.
inline LocalStepMode parse_local_time_step(const std::string& text, const std::string& where) {
    const auto value = lower_value(text);
    if (value == "on") return LocalStepMode::On;
    if (value == "off") return LocalStepMode::Off;
    if (value == "auto") return LocalStepMode::Auto;
    throw std::invalid_argument(where + ": expected on, off or auto");
}
// Разбирает ограничение отношения соседних локальных шагов или значение off.
inline double parse_local_step_ratio(const std::string& text, const std::string& where) {
    if (lower_value(text) == "off") return 0.;
    const double value = finite_real(text, where);
    if (value < 1.) throw std::invalid_argument(where + ": expected off or a ratio >= 1");
    return value;
}

// Удаляет пробелы по краям строки настройки.
inline std::string trim(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    return first == std::string::npos ? "" : s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}

// Правило разделителя в путях обычной постановки, FW-H и начального поля.
enum class Separator { Automatic, Included, Append };

// Возвращает путь относительно directory. Абсолютный path, включая букву
// диска Windows, сохраняется независимо от формата входного файла.
inline std::string resolve(const std::string& directory,const std::string& path,
                           Separator separator=Separator::Automatic) {
    if (directory.empty() || path.empty() || path.front()=='/' || path.front()=='\\' ||
        (path.size()>1 && path[1]==':')) return path;
    if (separator==Separator::Included || (separator==Separator::Automatic &&
        (directory.back()=='/' || directory.back()=='\\'))) return directory+path;
    return directory+"/"+path;
}

// Нормирует axis на месте. Возвращает false для вырожденной оси,
// оставляя диагностику с именем входного параметра вызывающему коду.
template<class Vector>
inline bool normalize_axis(Vector& axis) {
    const double length=coordinate_length(axis);
    if (!(length>0.) || !std::isfinite(length)) return false;
    for (double& value:axis) value/=length;
    return true;
}

// Разбирает три компоненты value в порядке ввода. read задаёт правила
// чтения одной компоненты, where и extra уточняют ошибку лишнего токена.
template<class Vector,class Read>
inline Vector read_triple(const std::string& value,const std::string& where,const char* extra,const Read& read) {
    std::istringstream input(value);
    input.imbue(std::locale::classic());
    Vector result{};
    for (double& component:result) component=read(input);
    std::string token;
    if (input>>token) throw std::invalid_argument(where+extra);
    return result;
}

// Читает три отдельных конечных числа из value, сохраняя сообщения
// missing и extra исходного формата и обозначение строки where.
template<class Vector>
inline Vector token_vector(const std::string& value,const std::string& where,const char* missing,const char* extra) {
    return read_triple<Vector>(value,where,extra,[&](std::istream& input) {
        std::string token;
        if (!(input>>token)) throw std::invalid_argument(where+missing);
        return finite_real(token,where);
    });
}

// Оставляет пустые элементы для диагностики, допускает запятую внутри кавычек.
template<class Visit>
inline void visit_comma_list(const std::string& value, const Visit& visit) {
    bool quoted=false;
    std::size_t start=0;
    for (std::size_t i=0;i<=value.size();++i) {
        if (i<value.size() && value[i]=='"') quoted=!quoted;
        if (i==value.size() || (!quoted && value[i]==',')) {
            visit(trim(value.substr(start,i-start)));
            start=i+1;
        }
    }
}

// Возвращает элементы списка в исходном порядке для настроек, хранящих сами строки.
inline std::vector<std::string> comma_list(const std::string& value) {
    std::vector<std::string> items;
    visit_comma_list(value, [&](std::string token) { items.push_back(std::move(token)); });
    return items;
}

// Проверяет номера устройств и сохраняет порядок назначения рангов. В FW-H допустимы также пробелы.
inline std::vector<int> device_ids(const std::string& value, const std::string& where, bool allow_spaces = false) {
    std::vector<int> result;
    std::set<int> used;
    // Разрешены только десятичные номера в диапазоне int без знака и повторов.
    const auto append = [&](const std::string& token) {
        int id;
        std::istringstream stream(token);
        stream.imbue(std::locale::classic());
        if (token.find_first_not_of("0123456789") != std::string::npos || !(stream >> id) || !stream.eof())
            throw std::invalid_argument(where + ": invalid GPU device ID '" + token + "'");
        if (!used.insert(id).second)
            throw std::invalid_argument(where + ": duplicate device " + token);
        result.push_back(id);
    };
    if (allow_spaces) {
        visit_comma_list(value, [&](const std::string& group) {
            std::istringstream input(group);
            std::string token;
            while (input >> token) append(token);
        });
    } else visit_comma_list(value, append);
    return result;
}

// Удаляем комментарии только вне кавычек. Обратная косая черта в пути Windows остаётся частью пути.
inline std::string clean(std::string line, const std::string& where, std::size_t row) {
    if (row == 1 && line.compare(0, 3, "\xef\xbb\xbf") == 0)
        line.erase(0, 3);
    bool quoted = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        if (line[i] == '"')
            quoted = !quoted;
        if (!quoted && line[i] == '#') {
            line.resize(i);
            break;
        }
    }
    if (quoted)
        throw std::invalid_argument(where + ": unclosed quote");
    return trim(line);
}

// Читает следующую значащую строку, сохраняя физический номер и имя файла в диагностике.
// Пустые и закомментированные строки учитываются в нумерации всех разделов.
inline bool next_line(std::istream& input, const std::string& path, std::size_t& row,
                      std::string& line, std::string& where) {
    while (std::getline(input, line)) {
        where = path + ":" + std::to_string(++row);
        line = clean(std::move(line), where, row);
        if (!line.empty()) return true;
    }
    return false;
}

// Извлекает и проверяет имя секции или участка из текстовой настройки.
inline std::string label(std::string value, const std::string& where) {
    if (value.size() >= 2 && value.front() == '"' && value.back() == '"') {
        value = value.substr(1, value.size() - 2);
        std::size_t pos = 0;
        while ((pos = value.find('"', pos)) != std::string::npos) {
            if (pos + 1 == value.size() || value[pos + 1] != '"')
                throw std::invalid_argument(where + ": expected a doubled quote in quoted name");
            value.erase(pos, 1);
            ++pos;
        }
    } else if (value.find('"') != std::string::npos)
        throw std::invalid_argument(where + ": unexpected quote in name or path");
    if (value.empty())
        throw std::invalid_argument(where + ": expected a name or path");
    return value;
}

// Открывает текстовый файл настроек и сообщает путь при ошибке.
inline std::ifstream open(const std::string& path) {
    std::ifstream file(path.c_str());
    if (!file)
        throw std::runtime_error("cannot open settings file: " + path);
    return file;
}
}
}
#endif
