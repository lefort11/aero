#include "table_reader.h"
#include <cctype>
#include <cstdlib>
#include <set>
#include <sstream>

namespace aero {
namespace fwh_combine {
void TableReader::fail(const std::string& reason) const {
    throw FieldError(source_+", line "+std::to_string(number_)+": "+reason);
}

bool TableReader::next_line() {
    while (std::getline(input_,line_)) {
        ++number_;
        if (number_==1 && line_.compare(0,3,"\xef\xbb\xbf")==0) line_.erase(0,3);
        if (line_.find_first_not_of(" \t\r")!=std::string::npos) return true;
    }
    if (input_.bad() || !input_.eof()) fail("read error");
    return false;
}

TableReader::TableReader(const std::string& label,const std::string& path,Row& row)
    : source_(label+" ("+path+")"),input_(path) {
    if (!input_) throw FieldError("Cannot open "+source_);
    if (!next_line()) fail("missing header");
    std::istringstream header(line_);
    std::string column;
    if (!(header>>column) || column!="t") fail("expected t in first column");
    const size_t prefix_size=sizeof(fwh::pressure_prefix)-1;
    std::set<std::string> seen;
    while (header>>column) {
        if (column.compare(0,prefix_size,fwh::pressure_prefix)!=0 || column.size()==prefix_size)
            fail("expected p_prime_<microphone>, got "+column);
        const auto name=column.substr(prefix_size);
        if (!seen.insert(name).second) fail("duplicate microphone "+name);
        row.names.push_back(name);
    }
    if (row.names.empty()) fail("no microphones");
    row.pressure.resize(row.names.size());
}

void TableReader::next(Row& row) {
    row.available=next_line();
    if (!row.available) {
        if (!has_sample_) fail("no samples");
        return;
    }
    // strtod разбирает прямо из буфера строки. В процессе CLI действует стандартная числовая локаль C.
    const char* cursor=line_.c_str();
    const char* end=cursor+line_.size();
    size_t column=0;
    while (cursor<end) {
        if (std::isspace(static_cast<unsigned char>(*cursor))) { ++cursor; continue; }
        if (column>row.pressure.size()) fail("extra column");
        char* after=nullptr;
        const double value=std::strtod(cursor,&after);
        if (after==cursor || !std::isfinite(value) || (after!=end && !std::isspace(static_cast<unsigned char>(*after))))
            fail("invalid number in column "+std::to_string(column+1));
        if (column==0) {
            if (has_sample_ && value<=row.time) fail("time must increase strictly");
            row.time=value;
        } else row.pressure[column-1]=value;
        ++column;
        cursor=after;
    }
    if (column!=row.pressure.size()+1) fail("missing column");
    has_sample_=true;
}
}
}
