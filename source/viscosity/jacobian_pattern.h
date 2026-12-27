#pragma once
#include "jacobian.h"
#include "../parallel/parallel_for.h"
#include <algorithm>
#include <vector>
#include <stdexcept>

namespace aero {
namespace viscosity {
// Связи неизвестных с элементами AES для сборки вязкого якобиана.
struct JacobianPattern {
    // Границы списков элементов для сборки столбцов.
    std::vector<MeshIndex> offsets;
    // Элементные вклады в структуру столбцов.
    std::vector<ColumnElement> elements;

    // В каждой отсортированной строке CSR все вершины одного блока идут
    // подряд после диагонали. При повороте меняются только соседи других
    // блоков, а новые узлы ореола добавляются за последним блоком. Возвращает
    // адрес начала своего диапазона для каждого собственного узла.
    static std::vector<MeshIndex> local_starts(const std::vector<MeshIndex>& blocks,
                                               const std::vector<MeshIndex>& rows,
                                               const std::vector<MeshIndex>& columns) {
        std::vector<MeshIndex> first(blocks.back());
        parallel_for(rows.size()-1,[&](MeshIndex row) {
            const auto node=columns[rows[row]];
            const auto start=*(std::upper_bound(blocks.begin(),blocks.end(),node)-1);
            const auto begin=columns.begin()+rows[row]+1;
            first[node]=std::lower_bound(begin,columns.begin()+rows[row+1],start)-columns.begin();
        });
        return first;
    }

    // Преобразуем геометрическую нумерацию в адреса готовой матрицы, общей для
    // конвекции и вязкости. За границей ранга столбцы есть в обмене, строки — у владельца.
    void build(const Operator& aes, const std::vector<MeshIndex>& rows, const std::vector<MeshIndex>& columns,
               bool compact = false,const MeshIndex* local_first=nullptr) {
        std::vector<MeshIndex> owner_row(aes.node_count,missing_block);
        for (MeshIndex r = 0; r+1 < rows.size(); ++r) owner_row[columns[rows[r]]] = r;
        offsets.assign(aes.node_count+1,0);
        for (MeshIndex e = 0; e < aes.cell_count; ++e) {
            const auto& cell = aes.cells[e];
            for (unsigned j = 0; j < cell.count; ++j) ++offsets[cell.node[j]+1];
        }
        for (MeshIndex j = 0; j < aes.node_count; ++j) offsets[j+1] += offsets[j];
        elements.resize(offsets.back());
        auto next = offsets;
        // Столбцы после диагонали упорядочены. Для чужой строки с собственной
        // диагональю та же связь видна в обратном направлении на этом процессе.
        const auto find_block = [&](MeshIndex row, MeshIndex column) -> MeshIndex {
            const auto end = columns.begin()+static_cast<std::ptrdiff_t>(rows[row+1]);
            const auto first = columns.begin()+static_cast<std::ptrdiff_t>(rows[row]+1);
            const auto slot = std::lower_bound(first,end,column);
            if (slot != end && *slot == column) return static_cast<MeshIndex>(slot-columns.begin());
            if (compact) return omitted_pair;
            throw std::logic_error("Missing AES Jacobian column");
        };
        for (MeshIndex e = 0; e < aes.cell_count; ++e) {
            const auto& cell = aes.cells[e];
            for (unsigned j = 0; j < cell.count; ++j) {
                const auto column = cell.node[j];
                elements[next[column]++].code=8*e+j;
            }
        }
        // Заполняем независимые столбцы, сохраняя исходный порядок ячеек.
        // При local_first записываем неизменный номер строки для диагонали
        // и относительный номер для соседа. Метки MPI и compact остаются особыми.
        parallel_for(aes.node_count,[&](MeshIndex column) {
            for (auto k=offsets[column];k<offsets[column+1];++k) {
                auto& entry=elements[k];
                const auto& cell=aes.cells[entry.code/8];
                for (unsigned i = 0; i < cell.count; ++i) {
                    const auto row = owner_row[cell.node[i]];
                    if (row != missing_block) {
                        if (column==cell.node[i]) entry.block[i]=local_first ? row : rows[row];
                        else {
                            const auto slot=find_block(row,column);
                            entry.block[i]=local_first && slot!=omitted_pair ? slot-local_first[cell.node[i]] : slot;
                        }
                    } else {
                        const auto own = owner_row[column];
                        const bool dropped = compact && own != missing_block &&
                                             find_block(own,cell.node[i]) == omitted_pair;
                        entry.block[i] = dropped ? omitted_pair : missing_block;
                    }
                }
            }
        });
    }
};
}
}
