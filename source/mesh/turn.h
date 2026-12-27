#pragma once
#include "coordinate.h"

namespace aero {
namespace rotation {
// Возвращает поворот v вокруг единичной оси a. Синус s и косинус c
// передаются готовыми, поэтому на точку нет тригонометрических вызовов.
AERO_HOST_DEVICE inline Coordinate rodrigues(Coordinate a,Coordinate v,double s,double c) {
    return v*c+cross3(a,v)*s+a*((1.-c)*dot3(a,v));
}

// Поворачивает компоненты x, y на месте. c и s — косинус и синус угла.
AERO_HOST_DEVICE inline void rotate_pair(double& x,double& y,double c,double s) {
    const double a=x,b=y;
    x=c*a-s*b;
    y=s*a+c*b;
}

// Возвращает скорость точки (длина/время) по радиус-вектору offset,
// единичной оси axis и угловой скорости omega в радианах за единицу времени.
AERO_HOST_DEVICE inline Coordinate tangential_velocity(Coordinate axis,Coordinate offset,double omega) {
    return cross3(axis,offset)*omega;
}

// Ортогональное преобразование компонент абсолютного вектора между двумя положениями блока.
// Для 2D ось параллельна третьей оси базиса импульса, поэтому третья компонента не нужна.
struct Turn {
    Coordinate axis; // Единичная ось в базисе импульса решателя.
    double sine;     // Синус угла поворота компонент.
    double cosine;   // Косинус того же угла.

    // Заменяет d компонент вектора их проекциями в новом базисе по формуле Родрига.
    AERO_HOST_DEVICE void apply(unsigned d, double* v) const {
        const Coordinate a = {{v[0], v[1], d == 3 ? v[2] : 0.}};
        const Coordinate b = rodrigues(axis,a,sine,cosine);
        for (unsigned k=0; k<d; ++k) v[k]=b[k];
    }
};

}
}
