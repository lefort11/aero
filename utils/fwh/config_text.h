#pragma once
#include "../../source/io/settings_text.h"

namespace aero {
namespace fwh {
// Проверяет имена меток и микрофонов в обоих инпутниках FW-H.
inline std::string identifier(const std::string& value,const std::string& where) {
    if (value.empty() || value.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::string::npos)
        throw std::invalid_argument(where+": expected label with letters, digits, '-' or '_'");
    return value;
}

// Разрешает путь относительно каталога инпутника. Кавычки допускают пробелы и знак комментария.
inline std::string input_path(const std::string& directory,const std::string& text,const std::string& where) {
    const auto path=settings_detail::label(text,where);
    if (path[0]=='/' || path[0]=='\\' || (path.size()>1 && path[1]==':')) return path;
    return directory+path;
}
}
}
