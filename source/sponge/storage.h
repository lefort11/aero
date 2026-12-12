#pragma once
#include "step.h"
#include <vector>

namespace aero {
namespace sponge {
// Данные одного процесса. На GPU векторы хоста нужны только до первой загрузки.
struct Storage {
    std::vector<Node> nodes;       // Собственные узлы с ненулевой скоростью релаксации.
    std::vector<double> reference; // Выборка из .fields или временная упаковка исходного поля для карты.
    MeshIndex count = 0;           // Число активных узлов остаётся известно после освобождения векторов.
#ifdef AERO_WITH_KOKKOS_GPU
    const Node* device_nodes = nullptr;  // Таблица узлов в общей области памяти карты.
    double* device_reference = nullptr;  // Опорные строки в порядке таблицы на карте.
#endif
};
}
}
