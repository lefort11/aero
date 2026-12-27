#pragma once
#include "../../residual/flux_cfl.h"

namespace aero {
namespace history {
// Две величины в расчётном узле, хранящиеся рядом для одной передачи с устройства.
struct LocalValue {
    double dt;  // Фактическое продвижение узла за попытку.
    double cfl; // Отношение продвижения к ограничению при единичном CFL.
};

// Одно ядро для CPU и GPU. Газовый оператор читает только узлы-доноры датчиков.
struct LocalSample {
    residual_detail::FluxCfl gas; // Тот же расчёт допустимого шага, что у интегратора.
    const double* steps;          // Поле псевдошагов при LTS или nullptr.
    double scale;                 // Принятый минимум, делённый на минимум массива LTS.
    double dt;                    // Общий шаг расчёта.
    LocalValue* result;           // Выход в нумерации списка доноров gas.owned.

    // Вычисляет параметры до перезаписи потоков очередной стадией шага.
    AERO_HOST_DEVICE void operator()(MeshIndex row) const {
        const double local=steps ? steps[gas.owned[row]]*scale : dt;
        result[row]={local,local/gas.local(row,1.).dt};
    }
};
}
}
