#pragma once
#include "../mesh/partition.h"
#include <limits>

namespace aero {
// Допуск существующего поиска ячейки. При проверке принадлежности стенке
// используем тот же критерий для следов округления нулевых барицентрических весов.
inline double surface_weight_tolerance() { return 128 * std::numeric_limits<double>::epsilon(); }

// Вес исходного узла в одной строке интерполяции.
struct SurfaceWeight {
    MeshIndex node; // Индекс узла раздела.
    double weight;  // Коэффициент вклада узла.
};
using SurfaceStencil = std::vector<SurfaceWeight>;

// Индекс строится один раз для всех поверхностей. На стыке выбираем наименьший исходный номер ячейки.
class SurfaceLocator {
public:
    // Индексирует ячейки раздела, принадлежащие процессу rank.
    SurfaceLocator(const MeshPartition&, int rank);
    // Возвращает номер исходной ячейки для точки и заполняет веса интерполяции.
    MeshIndex locate(Coordinate point, SurfaceStencil& weights) const;
private:
    // Ограничивающий параллелепипед, ориентированный по осям координат.
    struct Box {
        Coordinate lo, hi; // Нижняя и верхняя границы по каждой оси.
    };
    // Запись листа связывает геометрию с ячейкой раздела.
    struct Entry {
        MeshIndex cell; // Локальный индекс ячейки.
        Box box;        // Границы ячейки.
    };
    // Ветвь дерева поиска по ограничивающим параллелепипедам.
    struct Branch {
        Box box;            // Границы всех ячеек ветви.
        size_t begin, end;  // Полуинтервал записей в cells_.
        size_t left, right; // Индексы дочерних ветвей.
    };
    // Раздел сетки, который должен существовать до завершения всех поисков.
    const MeshPartition& part_;
    // Ячейки в порядке, полученном при делении дерева.
    std::vector<Entry> cells_;
    // Узлы дерева с индексами дочерних ветвей.
    std::vector<Branch> tree_;
    // Строит ветвь на полуинтервале [begin, end) и возвращает её индекс.
    size_t build(size_t begin, size_t end);
    // Ищет точку в ветви и при улучшении best заменяет номер ячейки и её веса.
    void search(size_t branch, Coordinate point, MeshIndex& best, SurfaceStencil&) const;
};
}
