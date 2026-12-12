#pragma once
#include <cstddef>
#include <string>
#include <vector>

namespace aero {
namespace fwh_combine {
// Варианты определения метки в combine.txt.
enum class Operation { Signal, Sum, Mean };

// Одна метка. Ссылки на аргументы уже разрешены при чтении конфигурации.
struct Definition {
    std::string name;                   // Имя метки для обращений и диагностики.
    Operation operation;                // Чтение таблицы, сложение либо среднее.
    std::string input;                  // Путь исходного сигнала для Operation::Signal.
    std::vector<std::size_t> arguments; // Индексы ранее определённых меток по порядку вызова.
    std::string output;                 // Путь из [write], пустая строка означает вычисление в памяти.
};

// Читает объявления и проверяет выражения до открытия выходных файлов.
std::vector<Definition> read_config(const std::string& path);
// Вычисляет востребованные метки построчно и публикует только результаты секции [write].
void combine(const std::string& config,int threads);
}
}
