#pragma once
#include <algorithm>
#include <numeric>
#include <vector>

namespace aero {
// Связные компоненты с укорочением пути. Для периодических копий
// KeepMinimum фиксирует представителя с наименьшим исходным номером.
template<class Index,bool KeepMinimum=false>
class DisjointSet {
    std::vector<Index> parent_; // Номер родителя. У представителя совпадает с его собственным.
public:
    // Создаёт count одноэлементных множеств в исходной нумерации.
    explicit DisjointSet(Index count):parent_(count) {
        std::iota(parent_.begin(),parent_.end(),Index(0));
    }
    // Возвращает представителя x и сокращает путь до него через одно звено.
    Index root(Index x) {
        while (parent_[x]!=x) {
            parent_[x]=parent_[parent_[x]];
            x=parent_[x];
        }
        return x;
    }
    // Объединяет множества a и b. В обычной сетке сохраняем корень b.
    void join(Index a,Index b) {
        a=root(a);
        b=root(b);
        if (KeepMinimum && a<b) std::swap(a,b);
        parent_[a]=b;
    }
    // Проверяет связность всех элементов и сокращает пути. Пустая сетка связна.
    bool connected() {
        if (parent_.empty()) return true;
        const Index first=root(0);
        for (Index i=1;i<parent_.size();++i)
            if (root(i)!=first) return false;
        return true;
    }
};
}
