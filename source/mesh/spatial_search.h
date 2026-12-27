#pragma once
#include "mesh.h"
#include <algorithm>
#include <iterator>
#include <map>

namespace aero {
namespace spatial {
// Включает прямоугольник [low,high] в габариты lo, hi в единицах сетки.
inline void expand(Coordinate& lo,Coordinate& hi,const Coordinate& low,const Coordinate& high) {
    for (unsigned i=0;i<3;++i) {
        lo[i]=std::min(lo[i],low[i]);
        hi[i]=std::max(hi[i],high[i]);
    }
}

// Расширяет границы lo и hi по единственной точке p.
inline void include(Coordinate& lo,Coordinate& hi,const Coordinate& p) {
    expand(lo,hi,p,p);
}

// Возвращает первую из самых протяжённых осей прямоугольника [lo,hi].
inline unsigned longest_axis(Coordinate lo,Coordinate hi) {
    const auto span=hi-lo;
    return static_cast<unsigned>(std::max_element(span.begin(),span.end())-span.begin());
}

// Переставляет листья [begin,end) относительно медианы проекций центров
// на длинную ось box. Возвращает начало правой части без копирования листьев.
template<class Iterator,class Box>
inline Iterator split(Iterator begin,Iterator end,const Box& box) {
    using Leaf=typename std::iterator_traits<Iterator>::value_type;
    const auto d=longest_axis(box.lo,box.hi);
    auto mid=begin+(end-begin)/2;
    std::nth_element(begin,mid,end,[d](const Leaf& a,const Leaf& b) {
        return a.box.lo[d]+a.box.hi[d]<b.box.lo[d]+b.box.hi[d];
    });
    return mid;
}

// Веса концов ребра a,b по смещению p относительно центра ячейки.
// h ведёт к центру грани или вдоль оси в 2D. Вызывающий код уже проверил
// свой определитель det и сохраняет порядок вычисления третьего веса.
AERO_HOST_DEVICE inline void edge_weights(const Coordinate& p,const Coordinate& a,const Coordinate& b,
                         const Coordinate& h,double det,double& wa,double& wb) {
    wa=dot3(p,cross3(b,h))/det;
    wb=dot3(p,cross3(h,a))/det;
}

// Индекс узлов периодического участка. Несколько совпадений допустимы
// на стадии поиска, решение о неоднозначности принимает владелец запроса.
class NodeIndex {
    std::multimap<double,MeshIndex> bins_; // Проекция в единицах сетки и локальный номер.
    unsigned axis_=0; // Номер координаты поиска, от нуля.
public:
    // Один раз индексирует узлы ids сетки mesh и дополняет их габариты lo, hi.
    template<class Nodes>
    void build(const MeshView& mesh,const Nodes& ids,Coordinate& lo,Coordinate& hi) {
        for (auto i:ids) include(lo,hi,mesh.coordinate(i));
        axis_=longest_axis(lo,hi);
        for (auto i:ids) bins_.emplace(mesh.coordinate(i)[axis_],i);
    }
    // Для кандидатов в полосе ±tol от x вызывает visit с номером и полным
    // расстоянием в единицах сетки. Порядок обхода одинаков на CPU и в MPI.
    template<class Visit>
    void nearby(const MeshView& mesh,Coordinate x,double tol,const Visit& visit) const {
        for (auto it=bins_.lower_bound(x[axis_]-tol);it!=bins_.end() && it->first<=x[axis_]+tol;++it)
            visit(it->second,coordinate_length(mesh.coordinate(it->second)-x));
    }
};
}
}
