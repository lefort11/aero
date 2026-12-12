#pragma once
#include "../fwh/table_writer.h"

namespace aero {
namespace fwh_combine {
// Буферы одного отсчёта. Порядок столбцов определяется один раз по заголовку.
struct Row {
    std::vector<double> pressure;   // Знаковые пульсации, расположенные в порядке names.
    double time=0.;                 // Время наблюдения.
    bool available=false;           // Есть отсчёт на текущей итерации.
};

// Последовательное чтение таблицы без загрузки всей истории в память.
class TableReader {
    std::string source_;    // Метка и путь для сообщений об ошибках.
    std::ifstream input_;   // Текстовый поток исходной таблицы.
    std::string line_;      // Повторно используемый буфер одной строки.
    size_t number_=0;       // Физический номер строки в файле.
    bool has_sample_=false; // Прочитан хотя бы один отсчёт.
    double previous_=0.;    // Последнее время файла, в том числе на границе пакетов.
    // Читает очередную непустую строку. Отличает конец файла от ошибки чтения.
    bool next_line();
    // Сообщает место и причину ошибки в таблице.
    [[noreturn]] void fail(const std::string& reason) const;
public:
    // Разбирает заголовок и готовит буфер строки для всех его микрофонов.
    TableReader(const std::string& label,const std::string& path,std::vector<std::string>& names);
    // Заполняет буфер следующего отсчёта, проверяя ширину, конечность и возрастание времени.
    void next(Row& row);
};
}
}
