#pragma once
#include "../mesh/mesh_index.h"
#include "../parallel/kernel_math.h"

namespace aero {
// Один узел среза. Номер mate адресует компактную таблицу, включая приём от соседей.
struct SectorNode {
    MeshIndex node; // Строка исходной сетки.
    MeshIndex face; // Свободная запись потока на срезе для дополнения невязки.
    MeshIndex mate; // Строка невязки второго среза или собственная строка на оси.
    MeshIndex position; // Номер строки Крылова и два бита направления шва.

    // Вектор даже одного скаляра double занимает восемь байтов на строку,
    // поэтому номер строки в адресуемом массиве всегда помещается в 62 бита.
    // Два младших бита хранят шаг −1, 0 или +1 со смещением на единицу.
    AERO_HOST_DEVICE static MeshIndex encode(MeshIndex index,int direction) {
        return (index<<2) | MeshIndex(direction+1);
    }
    // Возвращает направление на парный срез. На оси шаг равен нулю.
    AERO_HOST_DEVICE int step() const { return int(position & 3u)-1; }
    // Возвращает индекс без ореола для обращения к компактной строке СЛАУ.
    AERO_HOST_DEVICE MeshIndex compact() const { return position>>2; }

    // Размер сообщения SA для размерности d. Две суммы, вектор и тензор.
    AERO_HOST_DEVICE static unsigned moments(unsigned d) {return 2+d+d*d;}
};

// Номер донора узла продолжения и его поворот относительно сетки.
struct SectorImage {
    MeshIndex source; // Индекс состояния донора в локальном поле.
    double sine,cosine; // Поворот вектора донора в положение образа.
};
}
