#pragma once
#include "grad.h"

namespace aero {
namespace viscosity {
// Ньютоновские напряжения на единицу динамической вязкости. Стенки и
// перекрытия используют один тензор при разных способах получения градиента.
struct Stress {
    const double (&gradient)[3][3]; // Производные скоростей по координатам, возможно с общим весом объёма.
    const double trace; // Объёмная часть в том же масштабе, что и производные.

    // Запоминает ссылку на локальный градиент g. В 2D его третья строка и столбец нулевые.
    AERO_HOST_DEVICE explicit Stress(const double (&g)[3][3])
        :gradient(g),trace(stress_volume_part(g[0][0],g[1][1],g[2][2])) {}

    // Возвращает компоненту силы a на площадке с нормалью вдоль оси b.
    AERO_HOST_DEVICE double operator()(unsigned a,unsigned b) const {
        return gradient[a][b]+gradient[b][a]-(a==b ? trace : 0.);
    }
};
}
}
