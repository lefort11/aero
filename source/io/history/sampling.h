#pragma once
#include "local.h"
#include <vector>
#ifdef AERO_WITH_KOKKOS_GPU
#include "../../parallel/device_arrays.h"
#endif

namespace aero {
namespace history {
// Номера площадок одной группы стенок. Индексы принадлежат только этому рангу.
struct Wall {
    std::vector<MeshIndex> faces; // Подмножество физических площадок оператора.
    bool vector_moment=false; // Используется векторная геометрия, осевой момент получаем проекцией.
    bool torque=false; // Нужен ли осевой момент при суммировании на этой группе стенок.
#ifdef AERO_WITH_KOKKOS_GPU
    gpu::DeviceArrays storage;    // Владелец копии индексов на GPU.
    const MeshIndex* indices=nullptr; // Адрес этой копии для редукции.
#endif
};

// Разреженный набор локальных шагов. Создаётся только по запросу dt_local или CFL_local.
struct Samples {
    std::vector<MeshIndex> slots;    // Адреса доноров в поле оператора.
    std::vector<LocalValue> values;  // Последняя попытка, на шаге ноль обе величины нулевые.
#ifdef AERO_WITH_KOKKOS_GPU
    gpu::DeviceArrays storage;       // Два массива живут между шагами.
    const MeshIndex* indices=nullptr; // Номера доноров на устройстве.
    LocalValue* buffer=nullptr;       // Непрерывный буфер результатов на устройстве.
#endif
};
}
}
