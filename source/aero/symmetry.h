#pragma once
#include "sector_rows.h"
#include "../parallel/parallel_for.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../parallel/device_check.h"
#endif
#include <map>

namespace aero {
// Сводит нормали площадок одного узла к ограничению скорости. Получатель
// задаёт нумерацию и вычисляет скорость сетки только при первом обращении.
class SymmetryBuilder {
    std::map<MeshIndex,MeshIndex> slots; // Номер строки по узлу, включая углы плоскостей.
    std::vector<SymmetryNode>& rows; // Строки проекции в нумерации поля импульса.
    unsigned dim; // Размерность поля.
public:
    // Результат записывается в массив result вызывающего кода.
    SymmetryBuilder(std::vector<SymmetryNode>& result,unsigned dimension):rows(result),dim(dimension) {}
    // Для площадки s добавляет ограничение в узле node, velocity возвращает
    // скорость именно в узле в том же базисе, в котором задана нормаль.
    template<class Velocity>
    void add(const residual_detail::Surface& s,BoundaryPatchView patches,MeshIndex node,const Velocity& velocity) {
        if (patches.by_patch[s.patch].type()!=BoundaryType::Symmetry) return;
        Coordinate normal{};
        for (unsigned k=0;k<dim;++k) normal[k]=s.area[k]/s.measure;
        const auto inserted=slots.emplace(node,rows.size());
        if (inserted.second) rows.push_back({node,normal,velocity(),false});
        else rows[inserted.first->second].intersect(normal,dim);
    }
};

// Проецирует импульс count узлов в поле work и при наличии обновляет кэш газа.
// Все указатели принадлежат выбранному исполнителю.
inline void project_symmetry(const SymmetryUpdate& work,MeshIndex count,bool device) {
    if (!count) return;
#ifdef AERO_WITH_KOKKOS_GPU
    if (device) {
        device_work::check(device_work::aero_device_symmetry(work,count));
        return;
    }
#else
    (void)device;
#endif
    parallel_for(count,work);
}
}
