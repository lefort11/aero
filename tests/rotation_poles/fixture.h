#pragma once
#include "../mesh_fixture.h"
#include "../../source/rotation/gauss.h"
#include "../../source/mesh/partition.h"
#include "../../source/rotation/geometry.h"
#include "../../source/residual/residual_detail.h"
#include "../../source/rotation/motion.h"
#include <algorithm>
#include <array>
#include <vector>
#include <map>
#include <set>
#include <tuple>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <cstdlib>

namespace trial {
using V=aero::Coordinate;
using aero::dot3;
using aero::cross3;
const double tau=2.*std::acos(-1.);
const V ez={{0.,0.,1.}};

// Длина геометрического вектора в декартовом базисе.
inline double length(V v) {return std::sqrt(dot3(v,v));}

// Применяет поворот относительно z из первого базиса во второй.
inline V rot(V a,double c,double s) {aero::rotation::rotate_pair(a[0],a[1],c,s);return a;}
// Локальный цикл для ненулевой строки сеточной поправки.
struct Cycle {
    int i,j,k;      // Три вершины в положительном порядке.
    double c;       // Коэффициент для единичной угловой скорости.
};
}
using namespace aero;
using Id = MeshIndex;
using Triangle = std::array<Id,3>;
using Vec=Coordinate;
using Field=std::vector<Vec>;

// Добавляет тетраэдр с вершинами t, делит с соседом грань по тройке индексов.
// В single остаются только ещё не спаренные грани сетки d.
void append_tet(MeshData& d,std::map<Triangle,Id>& single,std::array<Id,4> t) {
    // Собирает точку по узловому номеру i.
    const auto point=[&](Id i){return Vec{{d.x[i],d.y[i],d.z[i]}};};
    const auto a=point(t[0]);
    if(dot3(cross3(point(t[1])-a,point(t[2])-a),point(t[3])-a)<0) std::swap(t[1],t[2]);
    for(auto f:{Triangle{{t[0],t[2],t[1]}},Triangle{{t[0],t[1],t[3]}},
                Triangle{{t[1],t[2],t[3]}},Triangle{{t[2],t[0],t[3]}}}) {
        auto key=f;
        std::sort(key.begin(),key.end());
        const auto it=single.find(key);
        if(it==single.end()) {
            const Id index=d.face_nodes.offsets.size()-1;
            single[key]=index;
            aero_test::mesh_fixture::append_face(d,f);
            d.cell_faces.indices.push_back(index);
            d.cell_face_orientation.push_back(1);
        } else {
            d.cell_faces.indices.push_back(it->second);
            d.cell_face_orientation.push_back(-1);
            single.erase(it);
        }
    }
    d.cell_faces.offsets.push_back(d.cell_faces.indices.size());
}
// Типы графа и строчки ограничений. Три узла цикла идут в порядке обхода.
using Edge=std::pair<Id,Id>;
using Access=std::vector<std::set<Id>>;
using Values=std::vector<double>;

// Возвращает номера узлов, уже доступных на каждом ребре. Берём обе строки EBR
// и два конца для сравнения с прежней постановкой задачи.
Access existing(const Mesh& mesh,unsigned order) {
    const auto m=mesh.view();
    Access a(m.edge_count);
    for(Id e=0;e<m.edge_count;++e) a[e]={m.edge_begin[e],m.edge_end[e]};
    ReconstructionOptions options;
    options.scheme=order==3?ReconstructionScheme::Ebr3:ReconstructionScheme::Ebr5;
    const auto rows=prepare_reconstruction(mesh,options);
    const auto st=rows.view();
    for(Id e=0;e<m.edge_count;++e) for(unsigned s=0;s<2;++s) {
        const auto row=st.linear_row(2*e+s);
        for(Id j=0;j<row.count;++j) a[e].insert(row.node(j));
    }
    return a;
}

// Индексирует неориентированные рёбра сетки m.
std::map<Edge,Id> edge_map(MeshView m) {
    std::map<Edge,Id> map;
    for(Id e=0;e<m.edge_count;++e) map[std::minmax(m.edge_begin[e],m.edge_end[e])]=e;
    return map;
}

// Порождает уникальные циклы. Для EBR используем путь i-j-k, если ребро
// i-j читает k, а j-k читает i. Этот граф нужен для контрольного опыта.
std::vector<Triangle> triangles(MeshView m,const Access& access) {
    std::map<Triangle,Triangle> cycles;
    const auto ids=edge_map(m);
    for(Id e=0;e<m.edge_count;++e) for(unsigned s=0;s<2;++s) {
        const Id i=s?m.edge_end[e]:m.edge_begin[e],j=s?m.edge_begin[e]:m.edge_end[e];
        for(Id k:access[e]) if(k>i && k!=j) {
            const auto p=ids.find(std::minmax(j,k));
            if(p==ids.end() || !access[p->second].count(i)) continue;
            Triangle t={{i,j,k}},key=t;
            std::sort(key.begin(),key.end());
            cycles.emplace(key,t);
        }
    }
    std::vector<Triangle> out;
    for(const auto& item:cycles) out.push_back(item.second);
    return out;
}
// Вклад узла в четыре тождества. Нормали и моменты относятся к базису ротора.
struct Ledger {
    Vec area{};         // Векторная сумма площадок.
    double grid=0.;     // Сумма расходов сетки при omega=1.
    Vec first{};        // Первый момент расхода сетки.
    Vec matrix[3]{};    // Момент физических площадок, единицы объёма.
    Vec unshifted[3]{}; // Тот же момент без перераспределения внутри блока.

    // Добавляет к моменту тензор S y^T. Флаг shift отмечает физическую поправку.
    void moment(Vec S,Vec y,bool shift=false) {
        for(int d=0;d<3;++d) {
            matrix[d]=matrix[d]+y*S[d];
            if(!shift) unshifted[d]=unshifted[d]+y*S[d];
        }
    }

    // Добавляет площадку со смещением y, нормалью S и интегралом g.
    void face(Vec S,Vec y,double g) {
        area=area+S;grid+=g;first=first+y*g;moment(S,y);
    }
};

// Квадратура Гаусса восьмого порядка по числу точек на [0,1].
// Для построения лент и сечений используем те же узлы и веса на [0,1].
using aero::rotation::gauss;

// Продолжение наружного треугольника до цилиндра по параллельным нормалям.
// Параметр y направлен вдоль хорды, второй параметр z — вдоль оси.
struct Lift {
    Vec e,t; // Нормаль к плоскости хорды и единичная касательная в плоскости xy.
    double d; // Расстояние от оси до плоскости хорды.

    // Вычисляет радиальную координату по хордовому параметру y.
    double top(double y) const {return std::sqrt(1.-y*y);}

    // Вносит в узел a вклад проекции треугольника (X,Y,Z) с основанием
    // площади A и добавляет соответствующую часть объёма к volume.
    void project(Ledger& a,double& volume,Vec X,Vec Y,Vec Z,double A) const {
        gauss([&](double u,double wu) {
            gauss([&](double v,double wv) {
                const auto p=X+(Y-X)*u+(Z-X)*((1.-u)*v);
                const double y=dot3(t,p),h=top(y),da=A*2.*(1.-u)*wu*wv;
                volume+=da*(h-d);
                a.face((e+t*(y/h))*da,p+e*(h-d)-X,0.);
            });
        });
    }

    // Замыкает часть верхнего или нижнего торца между половиной хорды и дугой.
    void cap(Ledger& a,Vec X,Vec Y) const {
        const double dy=std::abs(dot3(t,Y-X));
        gauss([&](double u,double w) {
            const auto p=X+(Y-X)*u;
            const double b=top(dot3(t,p))-d;
            a.face(trial::ez*(X[2]>0.?dy*b*w:-dy*b*w),p+e*(.5*b)-X,0.);
        });
    }

    // Лента от медианы грани к цилиндру. S и g меняют знак между узлами.
    // Базовый момент остаётся в середине ребра, разность до центра ленты
    // переносится по тому же ребру как постоянный тензор с обратным знаком.
    void ribbon(Ledger& a,Ledger& b,Vec X,Vec Y,Vec C) const {
        const auto mid=(X+Y)*.5,r=Y-X,dir=C-mid;
        auto normal=t*dir[2]-trial::ez*dot3(t,dir);
        if(dot3(normal,r)<0.) normal=normal*(-1.);
        gauss([&](double u,double w) {
            const Vec p=mid+dir*u;
            const double width=top(dot3(t,p))-d;
            const Vec center=p+e*(.5*width),S=normal*(w*width);
            const double g=dot3(cross3(trial::ez,center),S);
            a.face(S,r*.5,g);b.face(S*(-1.),r*(-.5),-g);
            a.moment(S,center-mid,true);b.moment(S,mid-center,true);
        });
    }
};
