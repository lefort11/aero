#pragma once
#include "cv.h"
#include "../mesh/mesh.h"

namespace aero {
// Сверяет нумерацию и наличие массивов рёбер исходной сетки mesh и её
// контрольных объёмов cv. При нуле рёбер указатели могут быть пустыми.
inline bool compatible_geometry(const MeshView& mesh,const CvView& cv) {
    return cv.dimension==mesh.dimension && cv.edge_count==mesh.edge_count &&
           cv.node_count==mesh.node_count &&
           (!cv.edge_count || (mesh.edge_begin && mesh.edge_end && cv.edge_areas));
}

// Выражает ось axis в базисе плоской сетки basis. Проекции на плоскость
// линейны по малому наклону. Проверка допустимого наклона outside сохраняет
// исходное правило каждого режима. При ошибке выдаём его сообщение message.
template<class Outside>
inline Coordinate planar_axis(CvVector axis,const CvVector* basis,const Outside& outside,const char* message) {
    if (outside(std::abs(axis.dot(basis[0])),std::abs(axis.dot(basis[1])))) throw MeshError(message);
    const double sign=axis.dot(basis[0].cross(basis[1]));
    return {{0.,0.,sign<0. ? -1. : 1.}};
}
}
