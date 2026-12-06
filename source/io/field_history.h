#pragma once
#include "fields.h"
#include <fstream>

namespace aero {
// Фон и смысл примитивных полей одинаковы для всех кадров одного файла.
struct HistoryReference {
    double rho;           // Плотность невозмущённой среды в единицах расчёта.
    double p;             // Статическое давление невозмущённой среды.
    bool perturbations;   // Для Linear все пять примитивных переменных уже являются пульсациями.
    // Проверяет, что в файл попадают физически допустимые конечные величины.
    void validate() const;
};
// Серия скалярных полей одной поверхности. Заголовок и порядок столбцов постоянны.
class FieldHistoryWriter {
public:
    // Публикует первый кадр либо дописывает кадр с тем же фоном и схемой полей.
    void append(const std::string& path, const FieldSnapshot& snapshot, const HistoryReference& reference);
    // Продолжение на том же файле возможно только от его последнего завершённого кадра.
    bool resume(const std::string& path, const FieldSnapshot& next, const HistoryReference& reference,
                std::uint64_t step, double time);
    // Проверяет, выбран ли уже файл для продолжения.
    bool open() const { return out_.is_open(); }
private:
    std::ofstream out_;            // Открытый поток записи.
    std::string header_;           // Точное двоичное описание неизменной схемы.
    std::uint64_t last_step_ = 0;  // Последний принятый шаг.
    double last_time_ = 0.;        // Время последнего опубликованного кадра.
};

// Индекс фиксированных кадров. Диапазон одного поля можно прочитать напрямую с диска.
class FieldHistoryReader {
public:
    // Проверяет сигнатуру серии до выбора читателя.
    static bool matches(const std::string& path);
    // Читает заголовок и определяет границы завершённых кадров.
    explicit FieldHistoryReader(const std::string& path, const FieldReadLimits& limits = {});
    // Возвращает число доступных полных кадров.
    std::uint64_t frames() const { return frames_; }
    // Сообщает о незавершённой записи в конце файла.
    bool incomplete_tail() const { return incomplete_; }
    // Описание сетки и столбцов без массивов значений.
    const FieldSnapshot& metadata() const { return metadata_; }
    // Опорное состояние, сохранённое солвером.
    const HistoryReference& reference() const { return reference_; }
    // Возвращает шаг и время кадра, проверяя его завершающую метку.
    std::pair<std::uint64_t,double> stamp(std::uint64_t frame);
    // Читает последовательный участок одного столбца в память вызывающего.
    void read_range(std::uint64_t frame, size_t column, std::uint64_t begin, size_t count, double* output);
    // Загружает все столбцы завершённого кадра для визуализации.
    FieldSnapshot read(std::uint64_t frame);
private:
    // Вычисляет проверенное смещение кадра от начала файла.
    std::uint64_t frame_offset(std::uint64_t frame) const;
    std::ifstream in_;              // Двоичный поток с произвольным доступом.
    FieldSnapshot metadata_;        // Геометрическая привязка и названия столбцов.
    HistoryReference reference_{};  // Однородный акустический фон.
    std::uint64_t offset_=0, stride_=0, frames_=0; // Начало данных, байты на кадр и число кадров.
    bool incomplete_=false;         // Обнаружена оборванная запись.
};
}
