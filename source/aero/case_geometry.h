#ifndef AERO_CASE_GEOMETRY_H
#define AERO_CASE_GEOMETRY_H
#include "mpi_periodic.h"
#include "../io/settings_boundary.h"
#ifdef AERO_HAS_ROTATION
#include "../rotation/geometry.h"
#endif

namespace aero {
struct RunSettings;

// Для одного процесса включает указанную в run карту или выбирает CPU при отсутствии GPU.
void select_single_device(RunSettings& run);

// Геометрия одной подобласти. Решатель использует её объёмы до конца расчёта.
struct CaseGeometry {
#ifdef AERO_HAS_ROTATION
    std::unique_ptr<rotation::Geometry> motion; // Геометрия блока до передачи пространственному оператору.
#endif
    CaseBoundaries boundaries;        // Условия на физических границах сетки.
    std::unique_ptr<MedianDual> dual; // Контрольные объёмы до объединения периодических узлов.
#ifdef AERO_HAS_PETROVGALERKIN
    std::unique_ptr<MedianPieces> pieces; // Геометрия до суммирования площадок только для сдвиговых интегралов PG.
#endif
    // Для интегралов отчёта сохраняем исходные доли объёма на срезе до начала счёта.
    std::vector<std::pair<MeshIndex,double>> sector_weights;
    // Временно переключает объёмы для подготовки отчёта и точной ошибки. Повторный
    // вызов возвращает объёмы оператора и при finish=true освобождает исходные доли.
    void swap_sector_weights(bool finish);
    std::unique_ptr<SectorMap> sector; // Соответствие узлов срезов до подготовки оператора.
    PeriodicPartition seam;           // Нумерация и объёмы после объединения узлов.

    // У обычной сетки все узлы сохраняют исходную локальную нумерацию.
    bool periodic() const { return !boundaries.periodic_pairs.empty(); }

    // Передаёт операторам нумерацию периодической сетки, если она построена.
    const PeriodicPartition* periodic_partition() const { return periodic() ? &seam : nullptr; }

    // В периодическом расчёте оператор уже забрал геометрию поверхностей.
    // Нумерация и объёмы остаются доступны для шага по времени и записи полей.
    void release_stencil_geometry();
};

// Задаёт ось и поворот сектора в geometry по настройкам run до построения шва.
void prepare_sector_settings(const RunSettings& run,CaseGeometry& geometry);

// Возвращает false, если пользователю нужно заполнить созданный файл граничных условий.
// В однопроцессном режиме также выбирает устройство до построения контрольных объёмов.
bool prepare_case_geometry(RunSettings& run, const MeshPartition& partition, const Processes& world,
                           bool first_attempt, CaseGeometry& geometry);
}
#endif
