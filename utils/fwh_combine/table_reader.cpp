#include "table_reader.h"
#include <charconv>
#include <cstdlib>
#include <set>
#include <sstream>

namespace aero {
namespace fwh_combine {
namespace {
// Проверяет, служит ли символ разделителем в текстовой таблице.
bool whitespace(char c) {
    return c==' ' || (c>='\t' && c<='\r');
}
}
// Прерывает чтение с указанием места и причины ошибки.
void TableReader::fail(const std::string& reason) const {
    throw FieldError(source_+", line "+std::to_string(number_)+": "+reason);
}

// Находит следующую строку данных и сообщает, удалось ли её прочитать.
bool TableReader::next_line() {
    while (std::getline(input_,line_)) {
        ++number_;
        if (number_==1 && line_.compare(0,3,"\xef\xbb\xbf")==0) line_.erase(0,3);
        if (line_.find_first_not_of(" \t\r")!=std::string::npos) return true;
    }
    if (input_.bad() || !input_.eof()) fail("read error");
    return false;
}

// Открывает файл path, проверяет заголовок и заполняет список имён столбцов names.
TableReader::TableReader(const std::string& label,const std::string& path,std::vector<std::string>& names)
    : source_(label+" ("+path+")"),input_(path) {
    if (!input_) throw FieldError("Cannot open "+source_);
    if (!next_line()) fail("missing header");
    std::istringstream header(line_);
    header>>std::ws;
    if (header.peek()=='#') header.get();
    std::string column;
    if (!(header>>column) || column!="t") fail("expected t in first column");
    const size_t prefix_size=sizeof(fwh::pressure_prefix)-1;
    std::set<std::string> seen;
    while (header>>column) {
        if (column.compare(0,prefix_size,fwh::pressure_prefix)!=0 || column.size()==prefix_size)
            fail("expected p_prime_<microphone>, got "+column);
        const auto name=column.substr(prefix_size);
        if (!seen.insert(name).second) fail("duplicate microphone "+name);
        names.push_back(name);
    }
    if (names.empty()) fail("no microphones");
}

// Разбирает текущую строку в row и продвигает чтение таблицы.
void TableReader::next(Row& row) {
    row.available=next_line();
    if (!row.available) {
        if (!has_sample_) fail("no samples");
        return;
    }
    // from_chars не обращается к общей локали при параллельном чтении файлов.
    const char* cursor=line_.c_str();
    const char* end=cursor+line_.size();
    size_t column=0;
    while (cursor<end) {
        if (whitespace(*cursor)) { ++cursor; continue; }
        if (column>row.pressure.size()) fail("extra column");
        double value;
        const auto parsed=std::from_chars(cursor,end,value);
        const char* after=parsed.ptr;
        if (parsed.ec!=std::errc{} || (after!=end && !whitespace(*after))) {
            // Сохраняем совместимость с прежним разбором, включая явный плюс.
            char* tail=nullptr;
            value=std::strtod(cursor,&tail);
            after=tail;
        }
        if (after==cursor || !std::isfinite(value) || (after!=end && !whitespace(*after)))
            fail("invalid number in column "+std::to_string(column+1));
        if (column==0) {
            if (has_sample_ && value<=previous_) fail("time must increase strictly");
            row.time=previous_=value;
        } else row.pressure[column-1]=value;
        ++column;
        cursor=after;
    }
    if (column!=row.pressure.size()+1) fail("missing column");
    has_sample_=true;
}
}
}
