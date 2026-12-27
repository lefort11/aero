#pragma once
#include <fstream>
#include <string>

namespace aero {
namespace io_detail {
// Проверяет путь до передачи библиотеке C. Встроенный ноль обрезал бы имя файла.
template<class Fail>
void check_path(const std::string& path, const char* kind, Fail fail) {
    if (path.find('\0') != std::string::npos)
        fail(std::string("NUL in ") + kind + " path");
}

// Открывает двоичный поток, сохраняя тип исключения и текст диагностики вызывающего модуля.
template<class Fail>
std::ifstream open_input(const std::string& path, const char* kind, const char* label, Fail fail) {
    check_path(path, kind, fail);
    std::ifstream input(path.c_str(), std::ios::binary);
    if (!input) fail(std::string("Cannot open ") + label + " for reading: " + path);
    return input;
}

// Вызывается после проверки данных. Ошибки отложенной записи обнаруживаем при явном закрытии.
template<class Fail, class Write>
void write_file(const std::string& path, const char* kind, const char* label, Fail fail, const Write& write) {
    check_path(path, kind, fail);
    std::ofstream output(path.c_str(), std::ios::binary | std::ios::trunc);
    if (!output) fail(std::string("Cannot open ") + label + " for writing: " + path);
    write(output);
    output.close();
    if (!output) fail(std::string("Cannot finish writing ") + label + ": " + path);
}
} // namespace io_detail
} // namespace aero
