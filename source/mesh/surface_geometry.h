#pragma once
#include "mesh.h"
#include <cmath>

namespace aero {
// Центр выборки поля и ориентированный вектор площади одной ячейки поверхности.
struct SurfaceElement {
    Coordinate center; // Геометрический центроид в системе координат сетки.
    Coordinate area;   // Наружная по обходу нормаль, умноженная на площадь проекции.
};
// Средняя точка вершин. Суммирование смещений уменьшает потерю цифр при переносе сетки.
inline Coordinate mean_point(MeshView mesh, MeshIndexSpan nodes) {
    const auto origin = mesh.coordinate(nodes[0]);
    Coordinate delta{};
    for (auto node : nodes) delta = delta + (mesh.coordinate(node) - origin);
    return origin + delta * (1. / static_cast<double>(nodes.size));
}

// Вычисляет геометрию многоугольника. Посетитель получает удвоенный вектор площади
// каждого треугольника веера для узловой квадратуры.
template<class Triangle>
inline SurfaceElement surface_element(MeshView mesh, MeshIndex id, const Triangle& visit) {
    const auto cell = mesh.cell(id);
    const auto origin = mean_point(mesh,cell.node_ids());
    if (mesh.dimension == 1) return {origin,{}};
    // Знаковые площади дают центроид и для невыпуклого плоского многоугольника.
    // Суммируем относительно близкой точки, чтобы сохранить точность при сдвиге сетки.
    Coordinate normal{};
    for (MeshIndex j=0;j<cell.face_count();++j) {
        const auto edge = cell.face(j).node_ids();
        normal = normal + cross3(mesh.coordinate(edge[0])-origin,mesh.coordinate(edge[1])-origin)
                          *cell.face_orientation(j);
    }
    const double norm = coordinate_length(normal);
    if (!(norm>0.)) throw MeshError("Zero area of surface cell " + std::to_string(id));
    const auto unit = normal * (1./norm);
    Coordinate moment{};
    double total_area=0.;
    for (MeshIndex j=0;j<cell.face_count();++j) {
        const auto edge = cell.face(j).node_ids();
        const auto a = mesh.coordinate(edge[0])-origin, b = mesh.coordinate(edge[1])-origin;
        const auto twice_area=cross3(a,b)*cell.face_orientation(j);
        visit(edge[0],edge[1],twice_area);
        const double area=std::copysign(coordinate_length(twice_area),dot3(unit,twice_area));
        moment = moment + (a+b)*area;
        total_area += area;
    }
    if (!(total_area>0.)) throw MeshError("Invalid area of surface cell " + std::to_string(id));
    return {origin + moment*(1./(3.*total_area)), normal*.5};
}

// Солверу и квадратуре по центрам достаточно площади и центроида, без узловых весов.
inline SurfaceElement surface_element(MeshView mesh, MeshIndex id) {
    return surface_element(mesh,id,[](MeshIndex,MeshIndex,const Coordinate&){});
}
}
