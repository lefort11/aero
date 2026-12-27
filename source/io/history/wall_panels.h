#pragma once
#include "forces.h"
#include "../../parallel/device_api.h"

namespace aero {
namespace history {
// Вычисляет вклад каждой стеночной площадки в FW-H тем же ядром, что и history.
// В отличие от суммарной нагрузки здесь нужно сохранить положение источников.
struct WallPanels {
    Force force; // Принятый слой, опорное давление и геометрия локального раздела.
    Coordinate* output; // Сила стенки на газ по площадкам в осях решателя, единицы силы.

    // Записывает в output[i] силу для площадки i из списка force.faces.
    AERO_HOST_DEVICE void operator()(MeshIndex i) const {
        Coordinate load{};
        force.add_face(i,load);
        output[i]=load*(-1.);
    }
};
}

namespace device_work {
// Запускает расчёт count нагрузок на текущей карте. Пустой указатель означает успех.
extern "C" AERO_DEVICE_ENTRY const char* aero_device_wall_panels(const history::WallPanels&, MeshIndex count);
}
}
