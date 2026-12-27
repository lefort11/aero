#pragma once
#include "settings.h"
#include "history_cache.h"
#include "../../source/mesh/surface_geometry.h"
#include "../../source/parallel/processes.h"
#include <memory>

namespace aero {
namespace fwh {
class Progress;
class HistoryProgress;
// Один кусок распределён между рангами по последовательным номерам точек истории.
class Piece {
public:
    // Проверяет привязку истории, строит локальную квадратуру и индекс временных слоёв.
    Piece(const Surface& config,const Processes& world,const Settings& settings);
    // Пересекает входное окно с допустимыми временами наблюдения для локальных лучей.
    void restrict_times(const Settings& settings,double& first,double& last);
    // Суммирует вклад локальной части куска в таблицу на CPU или выбранном GPU.
    void integrate(const Settings& settings,const std::vector<double>& observations,int device,std::vector<double>& pressure,
                   Progress& progress,const Processes& world,const std::string& source);
    // Возвращает число площадок, назначенных текущему рангу.
    size_t local_points() const { return points_.size(); }
    // Возвращает неизменное опорное состояние для сверки кусков.
    const HistoryReference& reference() const { return segments_.front().file->reference(); }
private:
    // Открытый сегмент продолжения и карта нужных столбцов в его заголовке.
    struct Segment {
        // Открывает историю, проверяет привязку к сетке и запоминает начало ветви расчёта.
        Segment(const std::string& path,const FieldSnapshot& geometry,const Settings& settings,bool report);
        // Добавляет кадры до первого времени следующей ветви и запоминает длину этого префикса.
        void append_times(std::vector<double>& times,const Segment* next,HistoryProgress& progress);
        std::string path;                         // Имя файла для диагностики ошибок в выбранной ветви.
        std::string read_path;                    // Исходная история или временная копия на SSD.
        std::unique_ptr<FieldHistoryReader> file; // Поток с выборочным доступом к данным.
        // Дополнительные потоки открывают файл один раз на все блоки текущего куска.
        std::vector<std::unique_ptr<FieldHistoryReader>> readers;
        // Кэш декодированных значений нескольких кадров этого сегмента.
        HistoryCache cache;
        bool slow_index=false;                  // Последовательное чтение может быть дешевле множества поисков.
        std::pair<std::uint64_t,double> first;    // Шаг и физическое время первого кадра.
        size_t frames=0;                          // Сколько кадров с начала файла участвует в интеграле.
        std::vector<size_t> columns;              // Карта имён в порядке выбранного представления.
    };
    std::vector<Segment> segments_;       // Сегменты в порядке времени.
    bool thickness_=false;               // Только вытеснение, без давления на тело.
    bool loading_=false;                 // Только нагрузка, без кинематического источника.
    std::vector<double> times_;           // Времена эмиссии. Веса и повороты нужны лишь для текущего пакета.
    std::vector<std::pair<double,double>> delays_; // Пределы задержек по микрофонам для рабочих пакетов.
    std::vector<SurfaceElement> points_;  // Только собственные площадки в порядке файла.
    std::vector<int> orientation_;        // Поправка к уже записанному в компактные источники знаку.
    size_t begin_=0;                      // Номер первой собственной площадки в истории.
    // Выбирает ширину кэша распакованных данных в пределах бюджета памяти процесса.
    size_t prepare_cache(size_t budget,size_t block,size_t workers,size_t frames);
    // Читает диапазон одного кадра через временный массив raw и заполняет источники output.
    void read_frame(FieldHistoryReader& file,const Segment& segment,size_t frame,const Medium& medium,
                    size_t offset,size_t count,const Knot& knot,double* raw,Source* output) const;
    // Читает примитивы либо компактные столбцы сегмента и восстанавливает Q,B для интеграла.
    void read_sources(const Medium& medium,size_t offset,size_t count,Progress& progress,
                      size_t first,size_t end,const Knot* knots,Source* samples);
};
}
}
