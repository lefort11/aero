#pragma once
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include "../residual/residual_detail.h"
#include "../parallel/row_loop.h"
#ifdef AERO_HAS_ROTATION
#include "../rotation/sponge.h"
#endif
#include "../viscosity/transport.h"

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

    // Смешивает width компонент строки row с эталоном ref. Предел пять
    // позволяет развернуть цикл без чтения за границами коротких строк.
    AERO_HOST_DEVICE void apply(unsigned width,double* row,const double* ref) const {
        for (unsigned c=0;c<5;++c) if (c<width) row[c]=mix(row[c],ref[c]);
    }
};

// Указатели принадлежат одному исполнителю. Скорости записаны в порядке
// возрастания расчётных номеров узлов с ненулевым гашением.
struct ProfileView {
    const double* rates;     // Постоянная по времени скорость гашения φ активных узлов.
    const double* reference; // Полное начальное поле или только активные строки.
    bool compact;            // В выборке номер строки совпадает с номером скорости.

    // Возвращает начало строки эталона длины width по номеру i в
    // компактной выборке или по исходному номеру node в полном поле.
    AERO_HOST_DEVICE const double* row(MeshIndex i, MeshIndex node,unsigned width) const {
        return reference+width*(compact ? i : node);
    }

    // Обновляет width компонент строки row узла node за время dt.
    // Номер i выбирает скорость и строку компактного эталона.
    AERO_HOST_DEVICE void relax(unsigned width,MeshIndex i,MeshIndex node,double dt,double* row) const {
        Weights(rates[i]*dt).apply(width,row,this->row(i,node,width));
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

// Данные одного узла на текущем шаге. Их можно вычислить до чтения
// потоков, поскольку они зависят только от профиля и длины шага.
struct Damping {
    const double* ref; // Строка эталона или nullptr для узла вне слоя.
    Weights weights; // Веса гашения без размерности для заданного dt.

    // Проверяет газ с показателем gamma до смешивания, чтобы эталон
    // не маскировал ошибку стадии. Вне слоя проверку может выполнить
    // запись кэша cache. В линейной задаче linear давление не проверяется.
    // При успехе обновляет width компонент row, при отказе возвращает false.
    KOKKOS_FORCEINLINE_FUNCTION bool finish(unsigned width,double gamma,bool linear,bool cache,double* row) const {
        if (!ref && cache) return true;
        if (!linear && !euler_detail::admissible_finite_row(width-2,row,gamma)) return false;
        if (ref) weights.apply(width,row,ref);
        return true;
    }
};

// Представление слоя для последней явной стадии без отката.
struct Stage {
    const Block* blocks; // Нулевой адрес выбирает штатное обновление без поглощения.
    ProfileView field;   // Заранее собранный профиль и эталон.

    // Выбирает для узла node строку эталона длины width и вычисляет
    // вес на шаг dt. При ненулевом blocks вне маски не читает профиль и эталон.
    KOKKOS_FORCEINLINE_FUNCTION Damping prepare(unsigned width,MeshIndex node,double dt) const {
        const auto block=blocks[node/32];
        const auto bit=std::uint32_t(1)<<(node%32);
        if (!(block.mask&bit)) return {nullptr,Weights(0.)};
        const auto i=block.row(node,bit);
        return {field.row(i,node,width),Weights(field.rates[i]*dt)};
    }
};

// Обратный доступ в общей нумерации уравнений. Для редких слоёв
// оставляем уже имеющийся упорядоченный список вместо плотной таблицы.
struct Rows {
    Stage stage;             // Индекс блоков и значения профиля.
    const MeshIndex* slots;  // Отсортированные номера, если нет битовых масок.
    MeshIndex count;         // Число выбранных строк, нуль при выключенном слое.
    MeshIndex origin;        // Начало сплошного участка без таблиц номеров.

    // Возвращает компактный индекс для узла node или count вне слоя.
    AERO_HOST_DEVICE MeshIndex index(MeshIndex node) const {
        if (stage.blocks) {
            const auto block=stage.blocks[node/32];
            const auto bit=std::uint32_t(1)<<(node%32);
            return (block.mask&bit)?block.row(node,bit):count;
        }
        if (!slots) return node>=origin && node-origin<count?node-origin:count;
        MeshIndex lo=0,hi=count;
        while (lo<hi) {
            const auto mid=lo+(hi-lo)/2;
            if (slots[mid]<node) lo=mid+1;
            else hi=mid;
        }
        return lo<count && slots[lo]==node?lo:count;
    }
};

// Для неподвижного эталона отдельный проход читает только активные строки.
// Данные о вращении и вязкости в пакет такого запуска не попадают.
struct StaticLayer {
    const MeshIndex* slots;  // Номера активных строк после склейки периодических границ.
    ProfileView field;       // Те же коэффициенты и эталон, что у явной стадии.
    double* state;           // Поле после завершения всех стадий физического шага.
    double dt;               // Реальный шаг, в том числе укороченный перед выводом.
    unsigned width;          // Число компонент газа в строке, от трёх до пяти.
    double gamma;            // Показатель адиабаты для сохранённого состояния газа.
    EulerState* gas;         // На цельной сетке явная стадия уже подготовила кэш потока.
    MeshIndex origin;        // Первый номер участка без пропусков, если slots отсутствует.

    // Возвращает исходный номер активной строки i в текущем диапазоне.
    AERO_HOST_DEVICE MeshIndex node_at(MeshIndex i) const {return slots?slots[i]:origin+i;}

    // Восстанавливает скорость, давление и остальные параметры узла node
    // из уже обновлённого состояния, если используется газовый кэш.
    AERO_HOST_DEVICE void refresh(MeshIndex node) const {
        if (gas) residual_detail::decode_nodal_gas(width-2,state,gamma,node,gas);
    }

    // Применяет гашение активной строки i и обновляет её газовый кэш.
    AERO_HOST_DEVICE void operator()(MeshIndex i) const {
#ifdef AERO_HAS_ROTATION
        if (!field.rates[i]) return;
#endif
        const auto node=node_at(i);
        field.relax(width,i,node,dt,state+width*node);
        refresh(node);
    }
};

// Полный проход дополнительно учитывает движение, проверку газа и материал.
struct Update: StaticLayer {
    const viscosity::Operator* material; // Если стадия готовила вязкость, обновляем её в тех же узлах.

#ifdef AERO_HAS_ROTATION
    bool verify; // Слайдинг проверяет газ на хосте после загрузки последней явной стадии.
    rotation::SpongeMotion motion; // Кинематика блока для эталона и переменных коэффициентов.
#endif

    // Выбор одинаков для всего диапазона и обоих исполнителей. При повороте,
    // динамическом профиле или проверке нельзя пропускать обработку движения.
    bool stationary() const {
#ifdef AERO_HAS_ROTATION
        if (verify || motion.points || motion.turns_reference()) return false;
#endif
        if (material) return false;
        return true;
    }

    // Ставит обработку count активных строк в очередь exec. Ширина строки
    // приходит из сетки и остаётся общей для всех вариантов обновления.
    template<class Space> void launch(const Space& exec,MeshIndex count) const {
        const char* name="Aero: sponge layer";
        if (stationary()) row_loop::for_indices(exec,name,count,static_cast<const StaticLayer&>(*this));
        else row_loop::for_indices(exec,name,count,*this);
    }

    // Обновляет газ активной строки i и её кэши. Число компонент определяет
    // шаг между узлами в state и в полном либо компактном эталоне.
    AERO_HOST_DEVICE void operator()(MeshIndex i) const {
        const MeshIndex node=node_at(i);
#ifdef AERO_HAS_ROTATION
        // Не позволяем сильному поглощению скрыть неудачный шаг.
        if (verify && !euler_detail::admissible_finite_row(width-2,state+width*node,gamma)) return;
        const double rate=motion.points?motion.rate(i):field.rates[i];
        if (!rate) return;
        double tmp[5]{};
        const auto* ref=motion.target(width,node,field.row(i,node,width),tmp);
        Weights(rate*dt).apply(width,state+width*node,ref);
        refresh(node);
#else
        StaticLayer::operator()(i);
#endif
        if (material) material->prepare_gas(node,state,gas);
    }

};
}
}
