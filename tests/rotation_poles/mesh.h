#pragma once
#include "gas.h"
#include <tuple>
#include <sstream>
namespace trial {
// Номера в фоновой решётке. Одна и та же нумерация используется для контроля
// со склеенными узлами и двух вариантов разреза.
struct Index3 {
    int i,j,k; // Радиус, угол и высота.
};

// Состояние одного узла в исходной нумерации.
struct Vertex {
    Index3 num;       // Индексы по параметрическим линиям.
    int seam;         // Биты бока и двух торцов даже у неразрезанной сетки.
    bool wall,far;    // Поверхность лопасти и удалённая граница.
    bool fixed() const {return wall || far;} // Нужен ли точный след в основном опыте.
};

// Один и тот же цилиндрический блок с секторами предыдущего опыта.
// zone=0 даёт единую сетку, +1 ротор, -1 внешнюю область.
struct Topology {
    int n,zone,nt;             // Масштаб, тип блока и число угловых делений.
    double h,delta;            // Шаг по радиусу и высоте и угловой шаг.
    std::vector<int> ids;      // Соответствие узлам фоновой решётки.
    std::vector<Vertex> tags;  // Метки собственных вершин.
    MeshData data;             // Тетраэдры, передаваемые в штатный конструктор aero.

    // Линейный индекс с единственным представителем на оси вращения.
    int slot(int i,int j,int k) const {return (i*nt+(i?(j+nt)%nt:0))*(5*n+1)+k;}
    // Номер вершины при заданном положении и дополнительном повороте на s секторов.
    int shift(int id,int s) const {
        const auto v=tags[id].num;
        return ids[slot(v.i,v.j+s,v.k)];
    }
    // Делает новый узел по трём индексам только при первом обращении.
    int add(int i,int j,int k) {
        int& id=ids[slot(i,j,k)];if(id>=0) return id;
        const double a=(j%nt)*delta;
        id=int(tags.size());
        const int mask=(i==3*n && k>=n && k<=4*n?1:0)|
            (k==n && i<=3*n?2:0)|(k==4*n && i<=3*n?4:0);
        const bool blade=i>=n && i<=2*n && j%(nt/2)<=n && k>=2*n && k<=3*n;
        tags.push_back({{i,i?j%nt:0,k},mask,blade,i==4*n || k==0 || k==5*n});
        data.x.push_back(i*h*std::cos(a));data.y.push_back(i*h*std::sin(a));data.z.push_back((k-2.5*n)*h);
        return id;
    }

    // Строит согласованный разрез призм на тетраэдры, включая замыкание по углу.
    // На каждом секторе направление диагонали повторяется, как и разбиение поверхности.
    // width ограничивает вспомогательную область полосой в указанное число слоёв.
    Topology(int scale,int block,int width=0):n(scale),zone(block),nt(12*n),h(1./(3*n)),delta(tau/nt),
         ids((4*n+1)*nt*(5*n+1),-1) {
        data.dimension=3;data.patch_names={"boundary"};
        std::map<Triangle,Id> unpaired;
        for(int i=0;i<4*n;++i) for(int j=0;j<nt;++j) for(int k=0;k<5*n;++k) {
            const bool inside=i<3*n && k>=n && k<4*n;
            if(width) {
                const int depth=inside?std::min({3*n-i,k-n+1,4*n-k}):std::max({i-3*n+1,n-k,k-4*n+1});
                if(depth>width) continue;
            }
            if((inside && zone<0) || (!inside && zone>0)) continue;
            if(i>=n && i<2*n && j%(nt/2)<n && k>=2*n && k<3*n) continue;
            Id x[2][4];
            for(int t=0;t<2;++t) {
                x[t][0]=Id(add(i,j,k+t));x[t][1]=Id(add(i+1,j,k+t));
                x[t][2]=Id(add(i+1,j+1,k+t));x[t][3]=Id(add(i,j+1,k+t));
            }
            for(int middle:{1,3}) {
                if(!i && middle==3) continue;
                const auto l=x[0],u=x[1];
                append_tet(data,unpaired,{{l[0],l[middle],l[2],u[2]}});
                append_tet(data,unpaired,{{l[0],l[middle],u[middle],u[2]}});
                append_tet(data,unpaired,{{l[0],u[0],u[middle],u[2]}});
            }
        }
        for(const auto& item:unpaired) {
            const auto v=item.first;
            const auto &a=tags[v[0]],&b=tags[v[1]],&c=tags[v[2]];
            if(!width && !((zone && (a.seam&b.seam&c.seam)) || (a.wall && b.wall && c.wall) ||
                 (a.far && b.far && c.far))) throw std::runtime_error("Открытая грань");
            data.boundary_faces.push_back(item.second);data.boundary_patch.push_back(0);
        }
    }
};

// Момент n x^T с индексом нормали по строке.
struct Matrix {
    V a[3]{}; // Строки момента.
    // Добавляет произведение нормали s и смещения x с весом w.
    void plus(V s,V x,double w=1.) {for(int k=0;k<3;++k) a[k]=a[k]+x*(s[k]*w);}
    // Суммирует два момента с множителем w у второго.
    void append(const Matrix& m,double w=1.) {for(int k=0;k<3;++k) a[k]=a[k]+m.a[k]*w;}
    // Переводит оба индекса в оси с заданным поворотом.
    Matrix turnBy(double c,double s) const {
        Matrix m;
        for(int k=0;k<3;++k) {V unit{};unit[k]=1.;m.plus(rot(unit,c,s),rot(a[k],c,s));}
        return m;
    }
};

// Агрегированная площадка или часть поверхности. b может принадлежать другой сетке.
struct Tile {
    int a=0,b=0,type=0; // Индексы узлов и номер поверхности.
    double area=0.;     // Скалярная площадь.
    V S{},x{};          // Интеграл нормали и первый момент площади.
    Matrix M;           // Интеграл тензора нормали и координаты.
    // Суммирует сечение меры w с нормалью dir и барицентром y.
    void add(double w,V dir,V y) {area+=w;S=S+dir*w;x=x+y*w;M.plus(dir,y,w);}
};

// Пересечение границы медианных участков с лучом угла t.
// На торце r=d/(a cos t + b sin t), на боку z=d+a cos t+b sin t.
struct Cut {
    double l,u,a,b,d; // Интервал углов и коэффициенты уравнения.
    int i,j;          // Два узла по разные стороны медианы.
    // Поворачивает участок и уравнение на phi вокруг оси.
    Cut shifted(double phi) const {
        const double c=std::cos(phi),s=std::sin(phi);
        double x=a,y=b;
        aero::rotation::rotate_pair(x,y,c,s);
        return {l+phi,u+phi,x,y,d,i,j};
    }
    // Координата r или z для заданного луча.
    double value(double c,double s,bool side) const {return side?d+a*c+b*s:d/(a*c+b*s);}
};

// Разбиение трёх поверхностей в одном угловом секторе.
struct Skin {
    std::vector<Cut> cut[3]; // Линии раздела медианных объёмов.
    int rim[3][2]{};         // Верхние концы прохода по z или радиусу.
    double h=0.;             // Угол исходного сектора.

    // Сохраняет только репрезентативный сектор. Граничные поверхности
    // обоих блоков совпадают при нулевом угле и повторяются периодически.
    Skin(const Topology& p,MeshView m):h(p.delta) {
        for(int k=0;k<3;++k) for(int j=0;j<2;++j)
            rim[k][j]=p.ids[p.slot(3*p.n,j,k==1?p.n:4*p.n)];
        for(Id f=0;f<m.boundary_face_count;++f) {
            auto v=m.face_nodes(m.boundary_faces[f]);
            const auto flag=p.tags[v[0]].seam&p.tags[v[1]].seam&p.tags[v[2]].seam;
            if(!p.zone || !flag) continue;
            const int type=flag==1?0:flag==2?1:2;
            const V C=(m.coordinate(v[0])+m.coordinate(v[1])+m.coordinate(v[2]))*(1./3.);
            const double sectorAngle=std::atan2(C[1],C[0]);
            if(!(sectorAngle>0. && sectorAngle<h)) continue;
            // На боку продолжение параллельно нормали хорды, а не радиусу.
            const V tangent={{-std::sin(.5*h),std::cos(.5*h),0.}};
            const double angle=type?sectorAngle:.5*h+std::asin(dot3(C,tangent));
            for(int j=0;j<3;++j) {
                const int i=int(v[j]),k=int(v[(j+1)%3]);
                const V x=(m.coordinate(i)+m.coordinate(k))*.5;
                const double l=type?std::atan2(x[1],x[0]):.5*h+std::asin(dot3(x,tangent));
                if(std::abs(angle-l)<1.e-13) continue;
                Cut q{std::min(l,angle),std::max(l,angle),0.,0.,0.,i,k};
                if(type==0) {
                    const V t={{-std::sin(.5*h),std::cos(.5*h),0.}};
                    const double slope=(C[2]-x[2])/dot3(t,C-x);
                    q.a=slope*t[0];q.b=slope*t[1];q.d=x[2]-slope*dot3(t,x);
                } else {
                    const V n=cross3(ez,C-x);
                    q.a=n[0];q.b=n[1];q.d=dot3(n,x);
                }
                cut[type].push_back(q);
            }
        }
    }
};

// Упорядоченные вдоль луча отсечки медианных участков.
using Line=std::vector<std::pair<double,int>>;

// Строит порядок владельцев от обода вглубь сектора. Постоянные угловые
// разрезы учитываются отдельными событиями в сортировке границ.
void traceLine(const std::vector<Cut>& list,int owner,double c,double s,double angle,bool side,Line& line) {
    line.clear();
    for(size_t j=0;j<list.size();++j) {
        const auto& q=list[j];
        if(angle>q.l && angle<q.u) line.push_back({q.value(c,s,side),int(j)});
    }
    std::sort(line.rbegin(),line.rend());
    for(auto& hit:line) {
        const auto& t=list[hit.second];
        if(t.i!=owner && t.j!=owner) {
            std::cerr<<std::setprecision(16)<<"side "<<side<<" angle "<<angle<<" owner "<<owner
                     <<" segment "<<t.i<<' '<<t.j<<" hit "<<hit.first<<std::endl;
            throw std::runtime_error("Сбой обхода медиан");
        }
        hit.second=owner;
        owner=owner==t.i?t.j:t.i;
    }
    line.push_back({side?-.5:0.,owner});
}

// Регистрирует углы пересечений двух линий внутри их общей проекции.
// В обоих случаях приводим уравнение к A cos(t)+B sin(t)+D=0.
void roots(std::vector<double>& events,Cut x,Cut y,bool side,double l,double u) {
    l=std::max(l,std::max(x.l,y.l));u=std::min(u,std::min(x.u,y.u));
    if(u<=l) return;
    const double a=side?x.a-y.a:x.d*y.a-y.d*x.a;
    const double b=side?x.b-y.b:x.d*y.b-y.d*x.b;
    const double d=side?x.d-y.d:0.;
    const double norm=std::hypot(a,b);
    if(!(norm>0.) || std::abs(d)>norm) return;
    const double center=std::atan2(b,a),h=std::acos(-d/norm);
    for(double t:{center-h,center+h}) {
        if(t<0.) t+=tau;
        if(t>l && t<u) events.push_back(t);
    }
}

// Разбивает пересечение двух секторов в системе A, правая сторона повёрнута на d.
// gauss интегрирует по углу, а по радиусу и высоте интегралы аналитические.
std::vector<Tile> sector(const Skin& A,const Skin& B,double d) {
    const double l=std::max(0.,d),u=std::min(A.h,B.h+d);
    std::vector<Tile> tiles;
    if(u-l<2.e-14) return tiles;
    for(int k=0;k<3;++k) {
        const auto& a=A.cut[k];
        std::vector<Cut> b;
        for(auto q:B.cut[k]) b.push_back(q.shifted(d));
        std::vector<double> events{l,u};
        // Концы радиальных медиан совпадают по углу с центрами треугольников
        // или с серединой хорды. Для второго случая явно вносим полушаг.
        const auto include=[&](double v){if(v>l && v<u) events.push_back(v);};
        include(.5*A.h);include(.5*B.h+d);
        for(const auto& x:a) {include(x.l);include(x.u);}
        for(const auto& y:b) {include(y.l);include(y.u);}
        for(const auto& x:a) for(const auto& y:b) roots(events,x,y,k==0,l,u);
        std::sort(events.begin(),events.end());
        Line left,right;
        std::map<std::pair<int,int>,Tile> result;
        for(size_t j=1;j<events.size();++j) {
            const double start=events[j-1],len=events[j]-start;
            if(len<5.e-14) continue;
            gauss([&](double t,double w) {
                const double angle=start+t*len,c=std::cos(angle),s=std::sin(angle);
                traceLine(a,A.rim[k][angle>.5*A.h],c,s,angle,!k,left);
                traceLine(b,B.rim[k][angle>d+.5*B.h],c,s,angle,!k,right);
                size_t p=0,q=0;double end=k?1.:.5;
                const V e={{c,s,0.}};
                while(p<left.size() && q<right.size()) {
                    const double x=left[p].first,y=right[q].first,begin=std::max(x,y);
                    if(end>begin) {
                        auto& z=result[{left[p].second,right[q].second}];
                        z.a=left[p].second;z.b=right[q].second;z.type=k;
                        const double h=w*len*(end-begin);
                        if(k==0) z.add(h,e,e+ez*(.5*(begin+end)));
                        else {
                            const double r=(2./3.)*(begin*begin+begin*end+end*end)/(begin+end);
                            const V normal=ez*(k==1?-1.:1.);
                            z.add(h*.5*(begin+end),normal,e*r+normal*.5);
                        }
                    }
                    if(x>=y) ++p;
                    if(y>=x) ++q;
                    end=begin;
                }
            });
        }
        for(const auto& item:result) if(item.second.area>1.e-24) tiles.push_back(item.second);
    }
    return tiles;
}

// Вызывает visit на каждом пересечении в исходных осях A. Участки B
// нумеруются по реальному повороту ротора phi, включая переход через 2 пи.
template<class F> void overlay(const Topology& a,const Topology& b,const Skin& A,const Skin& B,double phi,F visit) {
    const int base=int(std::floor(phi/a.delta));const double off=phi-base*a.delta;
    for(int shift=0;shift<2;++shift) {
        auto pieces=sector(A,B,shift*a.delta-off);
        for(int j=0;j<a.nt;++j) {
            const double c=std::cos(j*a.delta),s=std::sin(j*a.delta);
            for(const auto& t:pieces) {
                Tile z=t;z.a=a.shift(t.a,j);z.b=b.shift(t.b,j+base+shift);
                z.x=rot(t.x,c,s);z.S=rot(t.S,c,s);z.M=t.M.turnBy(c,s);
                visit(z);
            }
        }
    }
}
}
