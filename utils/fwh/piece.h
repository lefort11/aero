#pragma once
#include "settings.h"
#include "../../source/io/field_history.h"
#include "../../source/mesh/surface_geometry.h"
#include "../../source/parallel/processes.h"
#include <memory>

namespace aero {
namespace fwh {
// Один кусок распределён между рангами по последовательным номерам точек истории.
class Piece {
public:
    // Проверяет привязку истории, строит локальную квадратуру и индекс временных слоёв.
    Piece(const Surface& config,const Processes& world,const Settings& settings);
    // Пересекает входное окно с допустимыми временами наблюдения для локальных лучей.
    void restrict_times(const Settings& settings,double& first,double& last) const;
    // Суммирует вклад локальной части куска в таблицу на CPU или выбранном GPU.
    void integrate(const Settings& settings,const std::vector<double>& observations,int device,std::vector<double>& pressure);
    // Возвращает неизменное опорное состояние для сверки кусков.
    const HistoryReference& reference() const { return segments_.front().file->reference(); }
private:
    // Открытый сегмент продолжения и карта нужных столбцов в его заголовке.
    struct Segment {
        // Открывает историю, проверяет привязку к сетке и запоминает начало ветви расчёта.
        Segment(const std::string& path,const FieldSnapshot& geometry);
        // Добавляет кадры до первого времени следующей ветви и запоминает длину этого префикса.
        void append_knots(std::vector<Knot>& knots,double cutoff);
        std::string path;                         // Имя файла для диагностики ошибок в выбранной ветви.
        std::unique_ptr<FieldHistoryReader> file; // Поток с выборочным доступом к данным.
        std::pair<std::uint64_t,double> first;    // Шаг и физическое время первого кадра.
        size_t frames=0;                          // Сколько кадров с начала файла участвует в интеграле.
        std::vector<size_t> columns;              // Карта имён в порядке выбранного представления.
    };
    std::vector<Segment> segments_;       // Сегменты в порядке времени.
    std::vector<Knot> knots_;             // Единая временная сетка эмиссии.
    std::vector<SurfaceElement> points_;  // Только собственные площадки в порядке файла.
    std::vector<int> orientation_;        // Поправка к уже записанному в компактные источники знаку.
    size_t begin_=0;                      // Номер первой собственной площадки в истории.
    // Читает примитивы либо компактные столбцы сегмента и восстанавливает Q,B для интеграла.
    std::vector<Source> read_sources(const Medium& medium,size_t offset,size_t count);
};
}
}
