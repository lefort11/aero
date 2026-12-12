#pragma once
#include "../../source/io/scheduled_output.h"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>

namespace aero {
namespace fwh {
// Префикс столбца пульсации давления в таблицах FW-H и результатах их объединения.
constexpr char pressure_prefix[] = "p_prime_";

// Построчная запись общей текстовой таблицы FW-H с точностью обратимого чтения double.
class TableWriter {
    std::string path_;       // Конечный путь для сообщений об ошибках.
    StagedFieldFile staged_; // Временный файл рядом с будущим результатом.
    std::ofstream out_;      // Поток с десятичной точкой и табуляцией между столбцами.
    size_t width_;           // Число микрофонов во всех строках.
public:
    // Открывает временный файл и записывает заголовок в заданном порядке микрофонов.
    TableWriter(const std::string& path,const std::vector<std::string>& names,bool comment_header=false)
        : path_(path),staged_(path),out_(staged_.temporary()),width_(names.size()) {
        if (!out_) throw FieldError("Cannot write "+path_);
        out_.imbue(std::locale::classic());
        out_<<std::setprecision(std::numeric_limits<double>::max_digits10);
        if (comment_header) out_<<"# ";
        out_<<"t";
        for (const auto& name:names) out_<<'\t'<<pressure_prefix<<name;
        out_<<'\n';
    }
    // Записывает один отсчёт и проверяет, что давления допускают повторную обработку.
    void row(double time,const double* pressure) {
        out_<<time;
        for (size_t j=0;j<width_;++j) {
            if (!std::isfinite(pressure[j])) throw FieldError(path_+": nonfinite pressure");
            out_<<'\t'<<pressure[j];
        }
        out_<<'\n';
    }
    // Пакет уже отформатированных строк fwh_combine.
    void rows(const std::string& text) { out_<<text; }
    // Проверяет ошибки буферизованной записи до публикации результатов.
    void finish() {
        out_.close();
        if (!out_) throw FieldError("Cannot finish "+path_);
    }
    // Заменяет целевой файл законченным результатом одной операцией.
    void publish() { staged_.publish(true); }
};
}
}
