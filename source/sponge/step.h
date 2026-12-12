#pragma once
#include "../residual/residual_detail.h"
#ifdef AERO_HAS_VISCOSITY
#include "../viscosity/transport.h"
#endif

namespace aero {
namespace sponge {
// Единственная запись геометрии, которую читаем на шаге. Вне слоя записей нет.
struct Node {
    MeshIndex slot; // Индекс строки решателя после склейки периодических границ.
    double rate;    // Постоянная по времени скорость гашения φ в данном узле.
};

// Точное решение уравнения (2) из §5.2. Работаем с меньшим из двух весов,
// чтобы не терять значащие цифры при вычитании близких чисел из единицы.
struct Weights {
    double small;  // Меньший из ξ = 1 - exp(-φ Δt) и 1 - ξ = exp(-φ Δt).
    bool near_ref; // При сильном гашении отсчитываем отклонение от эталона.

    // Один вызов экспоненты на узел для всех компонент фактического шага.
    AERO_HOST_DEVICE explicit Weights(double exponent) {
        near_ref = exponent > 0.6931471805599453; // ln(2), где веса равны.
        small = near_ref ? ::exp(-exponent) : -::expm1(-exponent);
    }

    // Запись через разность сохраняет равные исходное и опорное значения побитно.
    AERO_HOST_DEVICE double mix(double current, double reference) const {
        return near_ref ? reference + small * (current - reference)
                        : current + small * (reference - current);
    }
};

// Одна и та же операция Kokkos для CPU, CUDA и HIP. Одна строка имеет одного владельца.
struct Update {
    const Node* nodes;       // Компактная таблица активных узлов данной подобласти.
    const double* reference; // Полный исходный массив на CPU либо выбранные строки эталона.
    double* state;           // Поле после завершения всех стадий физического шага.
    double dt;               // Реальный шаг, в том числе укороченный перед выводом.
    unsigned width;          // Число компонент газа в строке, от трёх до пяти.
    bool compact;            // В компактном эталоне строка i соответствует nodes[i].
    double gamma;            // Показатель адиабаты для сохранённого состояния газа.
    EulerState* gas;         // На цельной сетке явная стадия уже подготовила кэш потока.
#ifdef AERO_HAS_VISCOSITY
    const viscosity::Operator* material; // Если стадия готовила вязкость, обновляем её в тех же узлах.
#endif

    // Смешивает газ и поддерживает готовые кэши явной схемы без обхода остальной сетки.
    AERO_HOST_DEVICE void operator()(MeshIndex i) const {
        const Node node = nodes[i];
        double* q = state + width * node.slot;
        const double* ref = reference + width * (compact ? i : node.slot);
        const Weights weights(node.rate * dt);
        for (unsigned c = 0; c < width; ++c) q[c] = weights.mix(q[c], ref[c]);
        if (gas) residual_detail::decode_nodal_gas(width - 2, state, gamma, node.slot, gas);
#ifdef AERO_HAS_VISCOSITY
        if (material) material->prepare_gas(node.slot, state, gas);
#endif
    }
};
}
}
