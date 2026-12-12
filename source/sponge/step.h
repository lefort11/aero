#pragma once
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include "../residual/residual_detail.h"
#ifdef AERO_HAS_VISCOSITY
#include "../viscosity/transport.h"
#endif

namespace aero {
namespace sponge {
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

    // Все компоненты газа получают один вес. При известной ширине компилятор
    // разворачивает цикл и держит всю строку в регистрах до обновления кэша.
    template<unsigned width>
    AERO_HOST_DEVICE void apply(double* row, const double* ref) const {
        for (unsigned c=0;c<width;++c) row[c]=mix(row[c],ref[c]);
    }
};

// Указатели принадлежат одному исполнителю. Скорости записаны в порядке
// возрастания расчётных номеров узлов с ненулевым гашением.
struct ProfileView {
    const double* rates;     // Постоянная по времени скорость гашения φ активных узлов.
    const double* reference; // Полное начальное поле или только активные строки.
    bool compact;            // В выборке номер строки совпадает с номером скорости.

    // Общая формула для совмещённой явной стадии и отдельного прохода после BDF.
    template<unsigned width>
    AERO_HOST_DEVICE void relax(MeshIndex i, MeshIndex node, double dt, double* row) const {
        Weights(rates[i]*dt).apply<width>(row,reference+width*(compact ? i : node));
    }
};

// Индекс для прямого доступа из явной стадии. Одна запись описывает 32 узла
// сетки, в том числе неактивные. В самих скоростях и эталоне пробелов нет.
struct Block {
    std::uint32_t first; // Номер первой активной строки блока в компактном массиве.
    std::uint32_t mask;  // Единичный бит отмечает принадлежность узла слою.

    // Число младших единичных битов даёт смещение текущей строки в блоке.
    AERO_HOST_DEVICE MeshIndex index(std::uint32_t bit) const {
        const auto lower=mask & (bit-1u);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return first+__popc(lower);
#elif defined(_MSC_VER)
        return first+__popcnt(lower);
#else
        return first+__builtin_popcount(lower);
#endif
    }

    // В сплошной части слоя нет пропусков. Номер узла внутри блока уже
    // совпадает со смещением строки, подсчёт единичных битов не требуется.
    AERO_HOST_DEVICE MeshIndex row(MeshIndex node,std::uint32_t bit) const {
        return mask==UINT32_MAX ? first+node%32 : index(bit);
    }
};

// Представление слоя для последней явной стадии без отката.
struct Stage {
    const Block* blocks; // Нулевой адрес выбирает штатное обновление без поглощения.
    ProfileView field;   // Заранее собранный профиль и эталон.

    // Проверяем физическую допустимость до смешивания, как при отдельном
    // запуске. Эталон не должен скрыть ошибку явного шага.
    template<unsigned width>
    KOKKOS_FORCEINLINE_FUNCTION bool finish(MeshIndex node,double dt,double gamma,bool linear,bool cache,double* row) const {
        const auto block=blocks[node/32];
        const auto bit=std::uint32_t(1)<<(node%32);
        const bool active=(block.mask & bit)!=0;
        // У внутреннего узла без поглощения сама запись кэша проверяет газ.
        if (!active && cache) return true;
        if (!linear && !euler_detail::admissible_finite_row(width-2,row,gamma)) return false;
        if (active) field.relax<width>(block.row(node,bit),node,dt,row);
        return true;
    }
};

// В BDF и при откате отдельное ядро посещает только активные узлы.
struct Update {
    const MeshIndex* slots;  // Номера активных строк после склейки периодических границ.
    ProfileView field;       // Те же коэффициенты и эталон, что у явной стадии.
    double* state;           // Поле после завершения всех стадий физического шага.
    double dt;               // Реальный шаг, в том числе укороченный перед выводом.
    unsigned width;          // Число компонент газа в строке, от трёх до пяти.
    double gamma;            // Показатель адиабаты для сохранённого состояния газа.
    EulerState* gas;         // На цельной сетке явная стадия уже подготовила кэш потока.
#ifdef AERO_HAS_VISCOSITY
    const viscosity::Operator* material; // Если стадия готовила вязкость, обновляем её в тех же узлах.
#endif

    // Смешивает газ и поддерживает готовые кэши явной схемы без обхода остальной сетки.
    template<unsigned components>
    AERO_HOST_DEVICE void apply(MeshIndex i) const {
        const MeshIndex node=slots[i];
        field.relax<components>(i,node,dt,state+components*node);
        if (gas) residual_detail::decode_nodal_gas(components-2,state,gamma,node,gas);
#ifdef AERO_HAS_VISCOSITY
        if (material) material->prepare_gas(node,state,gas);
#endif
    }

    // Ширина одинакова для всех строк одного запуска.
    AERO_HOST_DEVICE void operator()(MeshIndex i) const {
        if (width==5) apply<5>(i);
        else if (width==4) apply<4>(i);
        else apply<3>(i);
    }
};
}
}
