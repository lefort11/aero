#pragma once
#include "../bc.h"
#include "../../mesh/mesh_index.h"

namespace aero {
namespace sem {
// Смешиваем 32 бита по модулю 2^32. Не используем состояние генератора,
// номера MPI-процессов, площадок или потоков исполнения в случайном ключе.
AERO_HOST_DEVICE inline unsigned mix(unsigned value) {
    value = (value ^ (value >> 16)) * 0x7feb352du;
    value = (value ^ (value >> 15)) * 0x846ca68bu;
    return value ^ (value >> 16);
}

// Сечение компактного вихря. Три соседних квадратичных B-сплайна
// перекрываются так, что значение и первая производная непрерывны.
struct Weights {
    double w[3];              // Единичная сумма квадратов сохраняет СКО между центрами.

    // Дробная координата отсчитывается от ближайшего центра в пределах [-1/2,1/2].
    static Weights around(double offset) {
        const double left = .5 * (.5-offset) * (.5-offset);
        const double middle = .75-offset*offset;
        const double right = .5 * (.5+offset) * (.5+offset);
        const double scale = 1. / ::sqrt(left*left + middle*middle + right*right);
        return {{left*scale, middle*scale, right*scale}};
    }
};

// Время и продольные коэффициенты общие для всей плоскости входа.
struct Layer {
    unsigned key;             // Ключ продольного слоя с учётом seed.
    unsigned shift;           // Циклический сдвиг для компенсации среднего по окружности.
    double weight;            // Вес слоя с учётом плавного включения.
};

// Геометрия только одной активной площадки. Все проекции вычислены до цикла времени.
struct Site {
    MeshIndex piece;          // Индекс в таблице граничных профилей данного процесса.
    unsigned row_index;       // Номер ближайшего поперечного ряда.
    unsigned column_index;    // Первый из трёх соседних столбцов.
    Weights first;            // Веса первого направления с огибающей.
    Weights second;           // Веса второго направления.
    double mean[3];           // Исходная скорость для каждого вызова, включая повтор шага.
    double enthalpy;          // Полная энтальпия исходного газа.
    double first_axis[3];     // Первое направление, умноженное на своё СКО.
    double second_axis[3];    // Второе направление, умноженное на своё СКО.
};

// Сумма вкладов вихрей в локальном ортонормированном базисе.
struct Fluctuation {
    double axial;             // Продольная пульсация.
    double first;             // Первая поперечная пульсация.
    double second;            // Вторая поперечная пульсация.

    // Знак отдельного бита имеет нулевое среднее и единичную дисперсию.
    AERO_HOST_DEVICE static double sign(unsigned bits, unsigned mask) {
        return (bits & mask) ? 1. : -1.;
    }

    // На открытой решётке используются независимые знаки. На замкнутой
    // продольная компонента имеет нулевой интеграл за период.
    AERO_HOST_DEVICE void add(unsigned bits, double longitudinal, double weight) {
        axial += weight * longitudinal;
        first += weight * sign(bits,2u);
        second += weight * sign(bits,4u);
    }
};

// Единый оператор Kokkos. На CPU и GPU одна строка обновляет один профиль.
struct Update {
    const Site* sites;        // Компактный список активных площадок.
    ProfileState* profiles;   // Рабочая таблица, которую затем прочитает граничный поток.
    Layer layers[3];          // Продольные слои, пересекающие сечение в момент стадии.
    double axis[3];           // Осевая проекция с учётом СКО и нормировки разности.
    unsigned period;          // Период по второй поперечной координате или ноль.

    // Замыкает индекс, который пересёк шов не более одного раза.
    AERO_HOST_DEVICE unsigned wrap(unsigned index) const {
        return index >= period ? index-period : index;
    }

    // Собирает локальный тензорный продукт, не создавая массивы случайных полей.
    template<bool periodic>
    AERO_HOST_DEVICE Fluctuation sample(const Site& site) const {
        Fluctuation value{};
        for (unsigned i=0; i<3; ++i) {
            const auto& layer = layers[i];
            for (unsigned j=0; j<3; ++j) {
                const unsigned row = mix(layer.key + site.row_index + j);
                const double factor = layer.weight * site.first.w[j];
                for (unsigned k=0; k<3; ++k) {
                    const unsigned raw = site.column_index+k;
                    const unsigned column = periodic ? wrap(raw) : raw;
                    const unsigned bits = mix(row+column);
                    double longitudinal = Fluctuation::sign(bits,1u);
                    if (periodic) longitudinal -= Fluctuation::sign(mix(row+wrap(column+layer.shift)),1u);
                    value.add(bits,longitudinal,factor*site.second.w[k]);
                }
            }
        }
        return value;
    }

    // Изменяем только скорость и кинетическую часть полной энтальпии.
    // Плотность, давление, скорость звука и рабочая вязкость остаются табличными.
    AERO_HOST_DEVICE void operator()(MeshIndex index) const {
        const auto& site = sites[index];
        const auto value = period ? sample<true>(site) : sample<false>(site);
        auto& gas = profiles[site.piece].gas;
        double energy_change = 0.;
        for (unsigned k=0; k<3; ++k) {
            const double delta = axis[k]*value.axial + site.first_axis[k]*value.first
                                 + site.second_axis[k]*value.second;
            gas.velocity[k] = site.mean[k]+delta;
            energy_change += delta*(site.mean[k]+.5*delta);
        }
        gas.enthalpy = site.enthalpy + energy_change;
    }
};
}
}
