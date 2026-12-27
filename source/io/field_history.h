#pragma once
#include "fields.h"
#include "fwh/sources.h"
#include <fstream>
#include <functional>
#include <memory>

namespace aero {
// Фон и смысл примитивных полей одинаковы для всех кадров одного файла.
struct HistoryReference {
    double rho;           // Плотность невозмущённой среды в единицах расчёта.
    double p;             // Статическое давление невозмущённой среды.
    bool perturbations;   // Для Linear все пять примитивных переменных уже являются пульсациями.
    fwh::HistoryKind kind; // Смысл столбцов, явно записанный в заголовок.
    Coordinate wind{};    // Физическая скорость внешней среды для источников с фиксированным фоном.
    fwh::Motion motion{}; // Закон движения в исходных осях, общий для всех кадров.
    // Старые истории с полями имеют обычный режим 0 или 1 без дополнительных данных.
    HistoryReference(double density=0.,double pressure=0.,bool linear=false)
        : rho(density),p(pressure),perturbations(linear),kind(fwh::HistoryKind::Primitive) {}
    // Проверяет, что в файл попадают физически допустимые конечные величины.
    void validate() const;
};
// Общая рабочая область всех поверхностей. Канонический кадр заполняется сразу в порядке столбцов файла.
class FieldHistoryBuffer {
public:
    // Резервирует память под один кадр и задаёт число строк и столбцов для последующей записи.
    void prepare(std::size_t rows, std::size_t columns);
    // Возвращает начало выбранного столбца для интерполяции в порядке панелей.
    double* column(std::size_t index) { return words_.get() + 2 + index * rows_; }
    // Освобождает память истории перед переходом к обычным файлам снимков.
    void release() { words_.reset(); capacity_ = rows_ = columns_ = 0; }
    // Проверяет размеры и записывает заголовок кадра, значения и завершающую метку.
    void write(std::ostream&, const FieldSnapshot&);
    // Проверяет соответствие размеров памяти схеме перед записью любых данных.
    void check_shape(const FieldSnapshot&) const;
private:
    std::unique_ptr<double[]> words_; // Шаг, время, столбцы double и завершающая метка кадра.
    std::size_t capacity_ = 0;        // Вместимость рабочей области в восьмибайтных словах.
    std::size_t rows_ = 0;            // Число панелей или узлов в текущем столбце.
    std::size_t columns_ = 0;         // Число записываемых полей в текущей зоне.
};
// Серия скалярных полей одной поверхности. Заголовок и порядок столбцов постоянны.
class FieldHistoryWriter {
public:
    // Публикует первый кадр либо дописывает кадр с тем же фоном и схемой полей.
    // При передаче буфера снимок содержит только схему, а значения уже лежат в буфере.
    void append(const std::string& path, const FieldSnapshot& snapshot, const HistoryReference& reference,
                FieldHistoryBuffer* buffer = nullptr, FieldFormat format = FieldFormat::Binary);
    // Продолжение на том же файле возможно только от его последнего завершённого кадра.
    bool resume(const std::string& path, const FieldSnapshot& next, const HistoryReference& reference,
                std::uint64_t step, double time, FieldFormat format = FieldFormat::Binary);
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
    // Позиция конца проверенного кадра и размер файла при обходе сжатой истории.
    using IndexProgress=std::function<void(std::uint64_t,std::uint64_t)>;
    FieldHistoryReader(const std::string& path,const FieldReadLimits& limits,const IndexProgress& progress);
    // Возвращает число доступных полных кадров.
    std::uint64_t frames() const { return frames_; }
    // Сообщает о незавершённой записи в конце файла.
    bool incomplete_tail() const { return incomplete_; }
    // Указывает, что столбцы хранятся независимыми блоками сжатой истории.
    bool compressed() const { return format_ != FieldFormat::Binary; }
    // Возвращает способ хранения, записанный в сигнатуре истории.
    FieldFormat format() const { return format_; }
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
    // Находит завершённые сжатые кадры по их длинам, без распаковки значений.
    void index_compressed(std::uint64_t file_end,const IndexProgress& progress);
    std::ifstream in_;              // Двоичный поток с произвольным доступом.
    FieldSnapshot metadata_;        // Геометрическая привязка и названия столбцов.
    HistoryReference reference_{};  // Однородный акустический фон.
    std::uint64_t offset_=0, stride_=0, frames_=0; // Начало данных, байты на кадр и число кадров.
    bool incomplete_=false;         // Обнаружена оборванная запись.
    FieldFormat format_=FieldFormat::Binary; // AEROFH02: напрямую, AEROFH03: LZMA, AEROFH04: Zstd.
    std::vector<std::uint64_t> frame_starts_; // Смещения завершённых кадров и конец последнего.
};
}
