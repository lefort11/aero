#pragma once
#include "../mesh/mesh_index.h"
#include "../mesh/compact_table.h"

namespace aero {
namespace residual_detail {
// По внутренней поверхности поток выходит из begin в end. Физической площадке
// принадлежит только узел begin и номер метки patch.
struct Surface {
    // Номера концов и граничного патча площадки.
    MeshIndex begin, end, patch;
    double area[3]; // Вектор площади в координатах решателя.
    double measure; // Длина этого вектора.
    unsigned char use_nodal_traces; // Маска перехода на первый порядок для сторон ребра.
    unsigned char outside_zone; // Хотя бы один конец вне зоны LES/DDES. Занимает байт выравнивания.
    unsigned char sector; // 1 — представитель пары, 2 — ось, 3 — прочие части шва, 0 — вне шва.

    // На внешних и пересекающих границу рёбрах берём полную противопоточность.
    AERO_HOST_DEVICE double upwind(double weight) const { return outside_zone ? 1. : weight; }
    // Исключаем центральную примесь MP6 на обеих сторонах одного и того же потока.
    AERO_HOST_DEVICE double hybrid(double weight) const { return outside_zone ? 0. : weight; }
};
// Четыре double остаются без изменений; номера и маска занимают ещё 16 байт.
struct Surface32 {
    // Компоненты ориентированной площади и её мера в двойной точности.
    double area[3],measure;
    // Упакованные номера концов и патча площадки.
    std::uint32_t begin,end,patch;
    // Маска сторон с узловым значением вместо реконструкции.
    unsigned char use_nodal_traces;
    unsigned char outside_zone; // Тот же признак в свободном байте компактной записи GPU.
    unsigned char sector; // Роль площадки на поворотном шве, как в Surface.
    // Тип записи после раскрытия упакованных индексов.
    using View=Surface;
    // Проверяет все индексы перед сужением, включая номер физической метки.
    static bool fits(const Surface& s) { return s.begin<=UINT32_MAX && s.end<=UINT32_MAX && s.patch<=UINT32_MAX; }
    // Копирует геометрию точно, сохраняя порядок компонент площади.
    AERO_HOST_DEVICE static Surface32 pack(const Surface& s) {
        return {{s.area[0],s.area[1],s.area[2]},s.measure,static_cast<std::uint32_t>(s.begin),
                static_cast<std::uint32_t>(s.end),static_cast<std::uint32_t>(s.patch),s.use_nodal_traces,s.outside_zone,s.sector};
    }
    // Исходный формат остаётся доступен для сеток с большими номерами.
    AERO_HOST_DEVICE static Surface view(const Surface& s) { return s; }
    // Расширяет только номера; арифметика потока получает прежние значения.
    AERO_HOST_DEVICE static Surface view(const Surface32& s) {
        return {s.begin,s.end,s.patch,{s.area[0],s.area[1],s.area[2]},s.measure,s.use_nodal_traces,s.outside_zone,s.sector};
    }
};
// Запись списка узла хранит номер поверхности и направление её нормали относительно узла.
struct OrientedFace {
    MeshIndex encoded; // Младший бит отмечает нормаль, направленную внутрь контрольного объёма.

    // Создаёт ссылку на площадку с положительной ориентацией для текущего узла.
    AERO_HOST_DEVICE static OrientedFace outward(MeshIndex face) { return {2 * face}; }
    // Создаёт ссылку на площадку с отрицательной ориентацией для текущего узла.
    AERO_HOST_DEVICE static OrientedFace inward(MeshIndex face) { return {2 * face + 1}; }
    // При плотном обходе k уже является номером грани. Выделенная группа
    // или подобласть MPI передаёт свой список; для GPU достаточно его адреса.
    AERO_HOST_DEVICE MeshIndex face() const { return encoded / 2; }

    // Приводит компоненту сохранённого потока к наружной нормали этого узла.
    AERO_HOST_DEVICE double outward_flux(double component) const {
        return (encoded & 1) ? -component : component;
    }
};
// Младший бит ориентации хранится вместе с номером площадки, как в исходном графе.
struct OrientedFace32 {
    // Номер площадки с закодированным знаком ориентации.
    std::uint32_t encoded;
    // Распакованный тип для чтения записи ядром.
    using View=OrientedFace;
    // Бит ориентации тоже должен помещаться в упакованное слово.
    static bool fits(OrientedFace f) { return f.encoded<=UINT32_MAX; }
    // Сужает только предварительно проверенное кодированное вхождение.
    static OrientedFace32 pack(OrientedFace f) { return {static_cast<std::uint32_t>(f.encoded)}; }
    // Сохраняет исходный широкий формат.
    AERO_HOST_DEVICE static OrientedFace view(OrientedFace f) { return f; }
    // Расширяет номер вместе с битом ориентации перед адресной арифметикой.
    AERO_HOST_DEVICE static OrientedFace view(OrientedFace32 f) { return {f.encoded}; }
};
using FaceIncidence=CompactTable<OrientedFace,OrientedFace32>;
using SurfaceTable=CompactTable<Surface,Surface32>;
}
}
