#pragma once
#include "step.h"
#include <algorithm>
#include <vector>

namespace aero {
namespace sponge {
// Данные одного процесса. На GPU векторы хоста нужны только до первой загрузки.
struct Storage {
    std::vector<MeshIndex> slots;  // Номера активных узлов для выборки эталона и отдельного прохода.
    std::vector<double> rates;     // Скорости релаксации в том же порядке.
    std::vector<Block> blocks;     // Для совмещённого шага заменяют массив slots после привязки эталона.
    Stage stage{};                 // Готовые адреса выбранного исполнителя на время расчёта.
    std::vector<double> reference; // Выборка из .fields или временная упаковка исходного поля для карты.
    MeshIndex count = 0;           // Число активных узлов остаётся известно после освобождения векторов.
#ifdef AERO_WITH_KOKKOS_GPU
    const MeshIndex* device_slots = nullptr; // Список узлов нужен только для отдельного запуска.
    double* device_reference = nullptr;  // Опорные строки в порядке таблицы на карте.
#endif

    // Вне режима отката на последней явной стадии можно сразу записать
    // погашенное поле. У разреженного слоя оставляем прежний список, если
    // таблица прямого доступа заняла бы больше байтов, чем сами номера.
    void index_rows(MeshIndex rows,bool allow_stage) {
        count=slots.size();
        const auto size=rows/32+(rows%32!=0);
        // Если разбиение переставило строки, сохраняем исходный порядок
        // выборки эталона и используем явные номера вместо подсчёта битов.
        if (!allow_stage || !count || count>UINT32_MAX ||
            size*sizeof(Block)>count*sizeof(MeshIndex) ||
            !std::is_sorted(slots.begin(),slots.end())) return;
        blocks.resize(size);
        for (MeshIndex i=0;i<count;++i) {
            const auto node=slots[i];
            auto& block=blocks[node/32];
            if (!block.mask) block.first=static_cast<std::uint32_t>(i);
            block.mask|=std::uint32_t(1)<<(node%32);
        }
    }
};
}
}
