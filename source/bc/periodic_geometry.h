#pragma once
#include "periodic.h"
#include <memory>

namespace aero {
namespace periodic_detail {
// Для полной сетки PG сначала объединяет узлы из pairs, затем строит MedianDual
// с исходными площадками и заполняет pieces за один проход по ячейкам mesh.
// В dof возвращает номера общих узлов, в volumes — их суммарные объёмы.
std::unique_ptr<MedianDual> build_pg_dual(const Mesh& mesh,const std::vector<PeriodicPair>& pairs,
        MedianPieces& pieces,std::vector<MeshIndex>& dof,std::vector<double>& volumes);
}
}
