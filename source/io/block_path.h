#pragma once
#include <string>

namespace aero {
// Возвращает путь к снимку блока name. Без маркера или без имени блока
// сохраняет обычный путь односеточного расчёта без подстановки.
inline std::string block_field_path(std::string path,const std::string& name) {
    const auto at=path.find("{block}");
    if (!name.empty() && at!=std::string::npos) path.replace(at,7,name);
    return path;
}
}
