#pragma once
#include "../parallel/kernel_math.h"

namespace aero {
// Не владеет полем. Обычный Ньютон хранит U_n по собственным строкам,
// PG обращается к средним общего поля через таблицу локальных узлов.
struct TimeOrigin {
    const double* state; // Газ в начале псевдошага на выбранном исполнителе.
    const size_t* slots; // Из номера узла в номер моды либо nullptr для компактной записи.

    // Возвращает начало строки row узла node из поля ширины width.
    AERO_HOST_DEVICE const double* at(size_t row,size_t node,unsigned width) const {
        return state+width*(slots ? slots[node] : row);
    }
};

// В обычном режиме параметр равен общему dt. При локальном установлении
// он масштабирует узловой шаг с учётом режима CFL, расписания и повторов.
struct NodeSteps {
    // Массив узловых шагов при локальном режиме.
    double* values;
    // Возвращает шаг выбранного узла либо общий шаг при отсутствии локального массива.
    AERO_HOST_DEVICE double at(size_t node, double dt_or_fraction) const {
        return values ? values[node] * dt_or_fraction : dt_or_fraction;
    }
};

// На CPU хранится описание режима. Память под шаги принадлежит исполнителю.
// Перед запуском ядро получает только адрес массива, действующий на этом шаге.
struct SteadyNodeSteps {
    // Выбран ли локальный псевдошаг.
    bool local = false;
    // Допустимое отношение максимального шага к минимальному.
    double max_ratio = 0.;
    // Узловые значения активного локального шага.
    double* values = nullptr;
    // Возвращает локальные шаги только при включённом локальном режиме.
    static NodeSteps active(const SteadyNodeSteps* steps) {
        return {steps && steps->local ? steps->values : nullptr};
    }
};
}
