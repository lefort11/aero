#ifndef AERO_IO_SETTINGS_BOUNDARY_H
#define AERO_IO_SETTINGS_BOUNDARY_H

#include "../bc/bc.h"
#include <map>
#include <vector>

namespace aero {
struct MeshData;
struct RunSettings;
// Условия по полным именам для последовательной загрузки сеток. Значения
// free ссылаются на общую таблицу правил в возвращаемом CaseBoundaries.
using NamedBoundaryConfigs=std::map<std::string,BoundaryConfig>;
// Правила граничных участков постановки и список периодических пар.
struct CaseBoundaries {
    // Номер элемента совпадает с MeshData::boundary_patch. Оба участка периодического шва имеют тип Periodic.
    BoundaryPatches patches; // Метки и отдельный массив условий free.
    // Пары патчей для отождествления периодических узлов.
    std::vector<PeriodicPair> periodic_pairs;
    // Поворотные пары сохраняют собственный базис импульса на каждом срезе.
    std::vector<PeriodicPair> sectors;
};
// Читает условия сетки с термодинамикой задачи. При наличии warnings добавляет предупреждения разбора.
// В режиме named известна только размерность. Вызывающий код сопоставляет
// имена с очередной сеткой и проверяет, что после последней не осталось меток.
CaseBoundaries read_case_boundaries(const RunSettings& run,const MeshData& mesh,
                                   std::vector<std::string>* warnings=nullptr,NamedBoundaryConfigs* named=nullptr);
// Связывает граничные секции постановки с участками загруженной сетки.
CaseBoundaries read_case_boundaries(const std::string& path, const MeshData& mesh, bool linear = false,
                                   std::vector<std::string>* warnings = nullptr, BoundaryTemperature temperature = {},
                                   AmbientGas ambient = {}, double mach_inf = -1., NamedBoundaryConfigs* named=nullptr);
}
#endif
