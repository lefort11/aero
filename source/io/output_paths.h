#pragma once
#include <string>

namespace aero {
// Создаёт каталог вывода вместе с недостающими родительскими каталогами.
void create_output_directory(std::string path);
// Сравнивает существующие объекты по идентификаторам файловой системы, включая ссылки.
bool same_file(const char* first,const char* second);
}
