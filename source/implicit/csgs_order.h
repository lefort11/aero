#ifndef AERO_IMPLICIT_CSGS_ORDER_H
#define AERO_IMPLICIT_CSGS_ORDER_H
#include "csgs_sweep.h"
#include "../parallel/parallel_for.h"
#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>

namespace aero {
namespace implicit {
// Данные предыдущей жадной раскраски. Узлы пронумерованы по блокам,
// собственные строки каждого блока идут до строк следующего блока.
struct CsgsColors {
    const std::vector<MeshIndex>* blocks=nullptr; // Неизменные границы нумерации узлов.
    std::vector<MeshIndex> colors; // Цвета собственных строк в порядке до упаковки.
    std::vector<unsigned char> incoming; // Были столбцы из более ранних блоков на прошлом угле.
};
// Порядок зависит только от связности. Строим его один раз для всех шагов Ньютона.
// На GPU offsets ограничивают цвета, на CPU — независимые подобласти потоков.
struct CsgsOrder {
    std::vector<MeshIndex> offsets;     // Начало каждой группы и конец последней.
    std::vector<MeshIndex> sequence;    // Номер компактной строки в порядке прямого прохода.
    std::vector<MeshIndex> row_of_node; // Собственная строка узла. Для чужих узлов равна числу строк.
    std::vector<MeshIndex> position;    // Место строки в прямом проходе.
    std::vector<MeshIndex> domain;      // Номер участка CPU. На GPU весь ранг образует один участок.
    // Строит порядок строк для последовательных или раскрашенных проходов CSGS.
    CsgsOrder(MeshIndex nodes, const std::vector<MeshIndex>& rows, const std::vector<MeshIndex>& columns,
              bool gpu, MeshIndex workers,CsgsColors* cache=nullptr) {
        const MeshIndex count = rows.size() - 1;
        row_of_node.assign(nodes, count);
        for (MeshIndex i = 0; i < count; ++i)
            row_of_node[columns[rows[i]]] = i;
        position.resize(count);
        if (gpu)
            color(rows, columns,cache);
        else
            partition(rows, columns, workers);
        for (MeshIndex i = 0; i < count; ++i)
            position[sequence[i]] = i;
    }

  private:
    // Жадная раскраска: запрещаем цвета ранее обработанных соседей. Номер
    // текущей строки служит меткой и избавляет от очистки массива для каждого узла.
    void color(const std::vector<MeshIndex>& rows, const std::vector<MeshIndex>& columns,CsgsColors* cache) {
        const auto n = position.size();
        std::vector<MeshIndex> marks, temporary;
        auto& colors=cache ? cache->colors : temporary;
        const bool reuse=cache && colors.size()==n && cache->incoming.size()==n;
        colors.resize(n);
        if (cache) cache->incoming.resize(n);
        MeshIndex block=0;
        bool changed=false;
        for (MeshIndex row = 0; row < n; ++row) {
            if (cache) {
                const auto& limits=*cache->blocks;
                while (columns[rows[row]]>=limits[block+1]) { ++block; changed=false; }
                // За диагональю столбцы отсортированы. Учитываем как появление,
                // так и исчезновение контакта с более ранним блоком. Хвост MPI
                // и более поздние строки не влияют на выбор цвета этой строки.
                const auto first=rows[row]+1;
                const bool incoming=first<rows[row+1] && columns[first]<limits[block];
                bool dirty=!reuse || incoming || cache->incoming[row];
                cache->incoming[row]=incoming;
                // До упаковки position свободен. Метка меняется только при
                // действительной смене цвета, поэтому цепочка обрывается сама.
                if (!dirty && changed) for (auto k=first;k<rows[row+1];++k) {
                    const auto other=row_of_node[columns[k]];
                    if (other<row && position[other]) { dirty=true; break; }
                }
                if (!dirty) {
                    if (colors[row]>=marks.size()) marks.resize(colors[row]+1,n);
                    continue;
                }
            }
            for (MeshIndex p = rows[row] + 1; p < rows[row + 1]; ++p) {
                const auto other = row_of_node[columns[p]];
                if (other < row) marks[colors[other]] = row;
            }
            MeshIndex c = 0;
            while (c < marks.size() && marks[c] == row)
                ++c;
            if (c == marks.size()) marks.push_back(n);
            if (reuse && c!=colors[row]) { position[row]=1; changed=true; }
            colors[row] = c;
        }
        offsets.assign(marks.size() + 1, 0);
        for (auto c : colors)
            ++offsets[c + 1];
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        auto next = offsets;
        sequence.resize(n);
        for (MeshIndex i = 0; i < n; ++i)
            sequence[next[colors[i]]++] = i;
        // В одном цвете нет взаимных зависимостей. В небольшом окне группируем
        // строки с одинаковой длиной обоих проходов: меньше пустых блоков SELL,
        // без изменения сумм в строках и без потери локальности всего цвета.
        std::vector<std::pair<MeshIndex,MeshIndex>> lengths(n);
        for (MeshIndex row=0;row<n;++row)
            for (auto p=rows[row]+1;p<rows[row+1];++p) {
                const auto other=row_of_node[columns[p]];
                if (other<n && colors[other]<colors[row]) ++lengths[row].first;
                else ++lengths[row].second;
            }
        // Цена окна совпадает с числом мест в 32-полосной раскладке CSGS.
        const auto cost=[&](const std::vector<MeshIndex>& window) {
            MeshIndex total=0;
            for (std::size_t i=0;i<window.size();i+=32) {
                MeshIndex lower=0,upper=0;
                for (std::size_t j=i;j<i+32;++j) {
                    lower=std::max(lower,lengths[window[j]].first);
                    upper=std::max(upper,lengths[window[j]].second);
                }
                total+=32*(lower+upper);
            }
            return total;
        };
        for (std::size_t c=0;c+1<offsets.size();++c) {
            const auto end=offsets[c+1]/32*32;
            for (auto first=(offsets[c]+31)/32*32;first<end;first+=256) {
                const auto last=std::min(end,first+256);
                auto begin=sequence.begin()+static_cast<std::ptrdiff_t>(first);
                std::vector<MeshIndex> window(begin,begin+static_cast<std::ptrdiff_t>(last-first));
                const auto previous=cost(window);
                std::stable_sort(window.begin(),window.end(),[&](MeshIndex a,MeshIndex b) { return lengths[a]<lengths[b]; });
                if (cost(window)<previous) std::copy(window.begin(),window.end(),begin);
            }
        }
    }

    // Обход Катхилла–Макки посещает соседей в порядке возрастания степени.
    // Делим полученный порядок на соседние по графу участки для потоков CPU.
    void partition(const std::vector<MeshIndex>& rows, const std::vector<MeshIndex>& columns,
                   MeshIndex workers) {
        const auto n = position.size();
        std::vector<MeshIndex> roots(n);
        std::iota(roots.begin(), roots.end(), MeshIndex(0));
        // Упорядочивает узлы по степени графа для построения обхода CSGS.
        const auto degree_order = [&](MeshIndex i, MeshIndex j) {
            const auto a = rows[i + 1] - rows[i], b = rows[j + 1] - rows[j];
            return a == b ? i < j : a < b;
        };
        // На CPU любое изменение степени может поменять корень обхода
        // Катхилла–Макки. Воспроизводим полный порядок по степени и номеру
        // подсчётом в ещё свободном sequence. Удалённых столбцов MPI иногда
        // больше, чем собственных строк, тогда остаётся обычная сортировка.
        sequence.assign(n,0);
        bool bounded=true;
        for (auto row:roots) {
            const auto degree=rows[row+1]-rows[row]-1;
            if (degree>=n) { bounded=false; break; }
            ++sequence[degree];
        }
        if (bounded) {
            std::partial_sum(sequence.begin(),sequence.end(),sequence.begin());
            for (auto i=n;i>0;--i) roots[--sequence[rows[i]-rows[i-1]-1]]=i-1;
        } else std::sort(roots.begin(), roots.end(), degree_order);
        sequence.clear();
        std::vector<bool> seen(n, false);
        for (auto root : roots) {
            if (seen[root]) continue;
            MeshIndex head = sequence.size();
            sequence.push_back(root);
            seen[root] = true;
            while (head < sequence.size()) {
                const auto row = sequence[head++];
                const auto first = sequence.size();
                for (MeshIndex p = rows[row] + 1; p < rows[row + 1]; ++p) {
                    const auto j = row_of_node[columns[p]];
                    if (j == n || seen[j]) continue;
                    sequence.push_back(j);
                    seen[j] = true;
                }
                std::sort(sequence.begin() + static_cast<std::ptrdiff_t>(first), sequence.end(), degree_order);
            }
        }
        // На малой системе один участок сохраняет последовательный SGS и снижает расходы на запуск.
        workers = std::min(workers, std::max<MeshIndex>(1, (n + 127) / 128));
        domain.resize(n);
        for (MeshIndex k = 0; k < workers; ++k) {
            offsets.push_back(k * (n / workers) + std::min(k, n % workers));
            const auto end = offsets.back() + n / workers + (k < n % workers ? 1 : 0);
            for (auto j = offsets.back(); j < end; ++j)
                domain[sequence[j]] = k;
        }
        offsets.push_back(n);
    }
};
// Граф CSGS строится на CPU один раз по тому же порядку, которым пользуется
// предобусловливатель. Все внедиагональные блоки попадают ровно в один проход.
struct CsgsLayout {
    // Диапазоны блоков для обхода строк по цветам.
    std::vector<CsgsRow> rows;
    // Порядок исходных элементов и столбцы соседей.
    std::vector<MeshIndex> source, neighbours;
    // Шаг между последовательными блоками одной строки.
    unsigned lanes = 1;
    // Строит порядок строк и границы групп для проходов CSGS.
    void build(const CsgsOrder& order, const std::vector<MeshIndex>& starts,
               const std::vector<MeshIndex>& columns, bool gpu) {
        const MeshIndex n=order.sequence.size();
        rows.assign(n, CsgsRow{});
        // Определяет проход CSGS, к которому относится зависимость строки.
        const auto pass_for=[&](MeshIndex row, MeshIndex other, MeshIndex index) {
            return other<n && (order.domain.empty() || order.domain[row]==order.domain[other]) &&
                   order.position[other]<index ? 0u : 1u;
        };
        parallel_for(n,[&](MeshIndex i) {
            const auto row=order.sequence[i];
            for (auto p=starts[row]+1;p<starts[row+1];++p)
                ++rows[i].count[pass_for(row,order.row_of_node[columns[p]],i)];
        });
        // Для сильно неоднородного графа оставляем компактное хранение без
        // заполнителей. Допустимая добавка памяти для раскладки GPU — до половины числа связей.
        const auto offsets=[&](unsigned stride) {
            MeshIndex size=0;
            for (MeshIndex i=0;i<n;i+=stride) for (unsigned pass=0;pass<2;++pass) {
                MeshIndex longest=0;
                for (MeshIndex j=i;j<std::min(n,i+stride);++j) {
                    rows[j].first[pass]=size+j-i;
                    longest=std::max(longest,rows[j].count[pass]);
                }
                size+=stride*longest;
            }
            return size;
        };
        lanes=gpu ? 32 : 1;
        auto size=offsets(lanes);
        const auto entries=columns.size()-n;
        if (lanes>1 && size>entries+entries/2) { lanes=1; size=offsets(lanes); }
        source.assign(size,static_cast<MeshIndex>(-1));
        neighbours.resize(size);
        parallel_for(n,[&](MeshIndex i) {
            const auto row=order.sequence[i];
            MeshIndex next[]={rows[i].first[0],rows[i].first[1]};
            for (auto p=starts[row]+1;p<starts[row+1];++p) {
                const auto node=columns[p], other=order.row_of_node[node];
                const bool local=other<n && (order.domain.empty() || order.domain[row]==order.domain[other]);
                auto& pos=next[pass_for(row,other,i)];
                source[pos]=p;
                neighbours[pos]=local ? 2*other : 2*node+1;
                pos+=lanes;
            }
        });
    }
};
}
}
#endif
