#pragma once
#include "storage.h"
#include <functional>

namespace aero {
namespace turbulence {
// Заполняет квадраты расстояний до стенок блока для произвольных точек
// в его исходных осях. Вызывается коллективно даже при пустом списке.
using WallSearch=std::function<void(const std::vector<Coordinate>&,std::vector<double>&)>;
// Возвращает обратные расстояния в собственной сетке и оставляет дерево
// местных граней в search для повторного поиска из соседних блоков.
std::vector<double> wall_distances(const MeshPartition&,const PeriodicPartition*,const BoundaryPatches&,
    const std::vector<PeriodicPair>&,const Processes&,MeshIndex,WallSearch*);
}
}
