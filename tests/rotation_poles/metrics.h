#pragma once
#include "mesh.h"
namespace trial {
// Элемент дополнительного физического потока через ребро на стыке.
struct Shift {
    int i,j;   // Упорядоченные концы ребра.
    Matrix P;  // Разность первого момента и значения в середине ребра.
};

// Геометрия с продолжением от хорд. Нормали и объёмы у внешнего блока
// получают противоположный знак при переходе к общей окружности.
struct Body {
    Topology p;                // Сетка и метки.
    Mesh mesh;                 // Рабочая связность aero.
    MeshView m;                // Геометрические дескрипторы.
    rotation::Geometry motion; // Единичное вращение для получения интегралов.
    MedianDual cv;             // Штатные медианные объёмы.
    Skin skin;                 // Линии раздела на трёх поверхностях.
    std::vector<V> S;          // Векторные площадки после продолжения.
    Values g,v;                // Расход при omega=1 и объём.
    std::vector<Shift> patch;  // Статические коррекции физического момента.
    std::vector<Triangle> extra; // Дополнительные тройки стыка.
    std::vector<Cycle> K;      // Постоянные коэффициенты кососимметричной части.
    int iterations=0;          // Число итераций подготовки.
    double errK=0.;           // Невязка на единицу объёма после подготовки.
    double maxK=0.;           // Максимум абсолютного коэффициента тройки.

    // Готовит объёмы и площадки в собственных осях при заданной зоне сетки.
    Body(int n,int zone):p(n,zone),mesh(std::move(p.data)),m(mesh.view()),
       motion(rotation::Block{"local",{{0.,0.,0.}},ez,1.}),cv(mesh,&motion),skin(p,m),
       S(m.edge_count),g(motion.flux.begin(),motion.flux.begin()+m.edge_count),
       v(cv.view().volumes,cv.view().volumes+m.node_count) {
        const auto view=cv.view();
        for(Id j=0;j<m.edge_count;++j) {
            const auto s=view.edge_areas[j];S[j]={{s.x,s.y,s.z}};
        }
        if(p.zone) bend();
    }

    // Для каждой граничной грани стыка добавляет интегралы на лентах и
    // постоянное перераспределение P. Каждая добавка применяется к паре узлов.
    void bend() {
        const auto ids=edge_map(m);
        std::map<Id,Matrix> M;
        for(Id f=0;f<m.boundary_face_count;++f) {
            const auto a=m.face_nodes(m.boundary_faces[f]);
            const unsigned type=p.tags[a[0]].seam&p.tags[a[1]].seam&p.tags[a[2]].seam;
            if(!type) continue;
            extra.push_back({{a[0],a[1],a[2]}});
            const Vec x[]={m.coordinate(a[0]),m.coordinate(a[1]),m.coordinate(a[2])};
            const Vec C=(x[0]+x[1]+x[2])*(1./3.);
            Vec Sf=cross3(x[1]-x[0],x[2]-x[0])*.5;
            if(dot3(C,Sf)<0.) Sf=Sf*(-1.);
            const double area=length(Sf);
            const auto e=Sf*(1./area);
            const Lift lift{e,cross3(ez,e),dot3(C,e)};
            V err[3]{};
            for(int j=0;j<3;++j) {
                const int k=(j+1)%3;
                const auto mid=(x[j]+x[k])*.5;
                const Id edge=ids.at(std::minmax(a[j],a[k]));
                if(type==1) {
                    Ledger u,w;
                    lift.ribbon(u,w,x[j],x[k],C);
                    const double orient=p.zone*(m.edge_begin[edge]==a[j]?1.:-1.);
                    S[edge]=S[edge]+u.area*orient;g[edge]+=u.grid*orient;
                    for(int t=0;t<3;++t) M[edge].a[t]=M[edge].a[t]+(u.matrix[t]-u.unshifted[t])*orient;
                }
                for(int q:{j,k}) {
                    err[q]=err[q]+(x[q==j?k:j]-x[q])*(1./24.)-((x[q]+mid+C)*(1./3.)-x[q])*(1./6.);
                    if(type==1) {
                        Ledger z;double addition=0.;
                        lift.project(z,addition,x[q],mid,C,area/6.);
                        v[a[q]]+=p.zone*addition;
                    }
                }
            }
            for(int j=0;j<3;++j) {
                const int k=(j+1)%3;const Id edge=ids.at(std::minmax(a[j],a[k]));
                M[edge].plus(Sf,err[j]-err[k],p.zone*(m.edge_begin[edge]==a[j]?1.:-1.)/3.);
            }
        }
        for(const auto& item:M) patch.push_back({int(m.edge_begin[item.first]),int(m.edge_end[item.first]),item.second});
    }

    // Остаток сеточного момента в единичном вращении. На истинном стыке g=0.
    Field target() const {
        Field b(v.size());
        for(Id i=0;i<m.node_count;++i) b[i]=cross3(ez,m.coordinate(i))*v[i];
        for(Id e=0;e<m.edge_count;++e) {
            const auto i=m.edge_begin[e],j=m.edge_end[e];
            const auto q=(m.coordinate(j)-m.coordinate(i))*(.5*g[e]);
            b[i]=b[i]-q;b[j]=b[j]-q;
        }
        for(size_t j=0;j<v.size();++j) if(p.tags[j].fixed()) b[j]=V{};
        return b;
    }

    // Оценивает достижение четвёртого тождества по собранным K и площадкам.
    double checkK() const {
        auto r=target();
        for(auto c:K) {
            const int a[]={c.i,c.j,c.k,c.i,c.j};
            for(int j=0;j<3;++j) r[a[j]]=r[a[j]]-(m.coordinate(a[j+1])-m.coordinate(a[j+2]))*c.c;
        }
        double err=0.;
        for(size_t i=0;i<v.size();++i) if(!p.tags[i].fixed()) err=std::max(err,length(r[i])/v[i]);
        return err;
    }

    Values edgeK; // Один статический коэффициент на штатное ребро EBR.
    // Готовит K для выбранной глубины колец. cancel задаёт нулевую строку в центрах.
    // ebr и strict управляют опорами контрольного опыта, compact выбирает граф потоков.
    void solve(int depth=-1,bool cancel=false,int ebr=3,bool strict=false,bool compact=false);
};

// Один столбец H для матрично-свободного решения.
struct Column {
    int i[3]; // Локальные номера участвующих вершин.
    V d[3];   // Разности двух других координат, нули у закреплённых вершин.
};

// Дополнительное уравнение для второй степени радиуса в узле i.
struct Radial {
    size_t col; // Номер цикла в матрице существующих опор.
    int i; // Номер ограничиваемого узла.
    double d; // Разность квадратов поперечных смещений двух опор в единицах шага.
};

// В точке r=0 скорость сетки равна нулю. Гасим всю строку G там,
// распределяя заданные значения -g/2 по треугольникам, содержащим центр.
// В графе соседей цикл (i,u,v) даёт +c узлу u и -c узлу v в строке i.
// Поэтому достаточно одного прохода от листьев остовного дерева к корню.
void closePole(const Body& a,int i,const std::vector<Triangle>& ts,std::vector<Cycle>& fixed) {
    std::map<int,std::vector<int>> adjacency;
    std::map<int,double> need;
    for(const auto& t:ts) for(int h=0;h<3;++h) if(int(t[h])==i) {
        const int u=int(t[(h+1)%3]),v=int(t[(h+2)%3]);
        adjacency[u].push_back(v);adjacency[v].push_back(u);
    }
    for(Id e=0;e<a.m.edge_count;++e) {
        const int u=int(a.m.edge_begin[e]),v=int(a.m.edge_end[e]);
        if(u==i) need[v]-=.5*a.g[e];
        if(v==i) need[u]+=.5*a.g[e];
    }
    for(const auto& x:need) if(x.second && !adjacency.count(x.first))
        throw std::runtime_error("Ребро центра вне графа циклов");
    std::map<int,int> parent;
    for(const auto& x:adjacency) if(!parent.count(x.first)) {
        const int root=x.first;
        std::vector<int> nodes{root};parent[root]=root;
        for(size_t h=0;h<nodes.size();++h) {
            const int j=nodes[h];
            for(int k:adjacency[j]) if(!parent.count(k)) {parent[k]=j;nodes.push_back(k);}
        }
        while(nodes.size()>1) {
            const int u=nodes.back(),v=parent[u];nodes.pop_back();
            fixed.push_back({i,u,v,need[u]});need[v]+=need[u];
        }
        if(std::abs(need[root])>1.e-12*a.v[i]) throw std::runtime_error("Несовместная компонента звезды");
    }
}

// Вращение требует единственной подготовки K на заданном графе. Все режимы
// EBR3 и EBR5 получают одни коэффициенты. Сопряжённые градиенты в множителях.
// Граф строится только по двум владельцам каждой строки потока EBR.
// Замкнутые обходы нужны при подготовке, в потоке читаются только концы ребра.
std::vector<Triangle> edgeLoops(MeshView m) {
    std::vector<std::vector<Id>> adj(m.node_count);
    for(Id e=0;e<m.edge_count;++e) {
        const Edge key=std::minmax(m.edge_begin[e],m.edge_end[e]);
        adj[key.first].push_back(key.second);
    }
    for(auto& row:adj) std::sort(row.begin(),row.end());
    std::vector<Triangle> loops;
    for(Id i=0;i<m.node_count;++i) for(Id j:adj[i]) for(Id k:adj[j])
        if(std::binary_search(adj[i].begin(),adj[i].end(),k)) loops.push_back({{i,j,k}});
    return loops;
}

// Подготавливает K один раз и контролирует результат на координатах.
void Body::solve(int depth,bool cancel,int ebr,bool strict,bool compact) {
    auto ts=compact?edgeLoops(m):triangles(m,existing(mesh,ebr));
    if(!strict && !compact) {
        // Только для воспроизведения прежнего варианта учитываем тройки стыка.
        std::set<Triangle> used;
        for(auto key:ts) {std::sort(key.begin(),key.end());used.insert(key);}
        for(auto key:extra) {
            std::sort(key.begin(),key.end());
            if(used.insert(key).second) ts.push_back(key);
        }
    }
    // Удаляем из неизвестных все тройки двух центров, их вклад уже известен.
    const auto pole=[&](int i){return cancel && !p.tags[i].num.i && p.tags[i].seam;};
    if(cancel) {
        if(!compact) throw std::runtime_error("Для нулевой строки нужен граф рёбер EBR");
        for(int i=0;i<int(v.size());++i) if(pole(i)) closePole(*this,i,ts,K);
        ts.erase(std::remove_if(ts.begin(),ts.end(),[&](const Triangle& t) {
            return pole(int(t[0])) || pole(int(t[1])) || pole(int(t[2]));
        }),ts.end());
    }
    std::vector<Column> H;
    std::vector<Matrix> gram(v.size());
    for(const auto& t:ts) {
        Column c{};
        for(int k=0;k<3;++k) {
            c.i[k]=int(t[k]);
            if(p.tags[t[k]].fixed()) continue;
            c.d[k]=m.coordinate(t[(k+1)%3])-m.coordinate(t[(k+2)%3]);
            gram[t[k]].plus(c.d[k],c.d[k]);
        }
        H.push_back(c);
    }
    for(size_t i=0;i<v.size();++i) if(!p.tags[i].fixed() && !pole(int(i))) {
        auto q=gram[i];const double det=dot3(q.a[0],cross3(q.a[1],q.a[2]));
        if(!(det>0.)) throw std::runtime_error("Дефицит ранга");
        for(int t=0;t<3;++t) gram[i].a[t]=cross3(q.a[(t+1)%3],q.a[(t+2)%3])*(1./det);
    }
    Field r=target(),d(v.size()),z(v.size()),y(v.size());
    for(const auto& c:K) {
        const int u[]={c.i,c.j,c.k,c.i,c.j};
        for(int h=0;h<3;++h) if(!p.tags[u[h]].fixed())
            r[u[h]]=r[u[h]]-(m.coordinate(u[h+1])-m.coordinate(u[h+2]))*c.c;
    }
    // depth=-1 воспроизводит исходную задачу, 0 добавляет ось, 1 ещё первое кольцо.
    // Линейные члены убраны с помощью уже наложенного четвёртого тождества.
    std::vector<Radial> radial;
    Values rem(v.size()),inv(v.size()),dir(v.size()),pre(v.size()),tmp(v.size());
    std::vector<int> active;
    if(depth>=0) {
        const auto selected=[&](int i){return p.tags[i].num.i<=depth && !p.tags[i].fixed() && !pole(i);};
        // Квадрат расстояния в поперечной плоскости. Деление на h служит масштабированием.
        const auto q=[&](int i,int j) {
            const auto dx=m.coordinate(j)-m.coordinate(i);
            return (dx[0]*dx[0]+dx[1]*dx[1])/p.h;
        };
        for(Id e=0;e<m.edge_count;++e) {
            const int i=int(m.edge_begin[e]),j=int(m.edge_end[e]);
            const double a=.5*g[e]*q(i,j);
            if(selected(i)) rem[i]-=a;
            if(selected(j)) rem[j]+=a;
        }
        for(const auto& c:K) {
            const int u[]={c.i,c.j,c.k,c.i,c.j};
            for(int h=0;h<3;++h) if(selected(u[h]))
                rem[u[h]]-=c.c*(q(u[h],u[h+1])-q(u[h],u[h+2]));
        }
        for(size_t l=0;l<H.size();++l) for(int h=0;h<3;++h) {
            const auto& t=H[l].i;
            const int i=t[h];if(!selected(i)) continue;
            const double dif=q(i,t[(h+1)%3])-q(i,t[(h+2)%3]);
            radial.push_back({l,i,dif});inv[i]+=dif*dif;
        }
        for(int i=0;i<int(v.size());++i) if(selected(i)) {
            if(!(inv[i]>0.)) throw std::runtime_error("Нет опор для второго момента");
            inv[i]=1./inv[i];active.push_back(i);
        }
    }
    Values coeff(ts.size()),h(ts.size());
    // Возвращает норму с весом обратной диагонали и сохраняет направление в z.
    const auto norm=[&](){
        double sum=0.;
        for(size_t i=0;i<v.size();++i) {
            for(int j=0;j<3;++j) z[i][j]=dot3(gram[i].a[j],r[i]);
            sum+=dot3(z[i],r[i]);
        }
        for(int i:active) {pre[i]=rem[i]*inv[i];sum+=rem[i]*pre[i];}
        if(!(sum>=0.) || !std::isfinite(sum)) throw std::runtime_error("Некорректная норма системы K");
        return sum;
    };
    double rr=norm();d=z;dir=pre;
    const double limit=rr*1.e-23;
    while(rr>limit) {
        if(++iterations>18000) throw std::runtime_error("Нет сходимости K");
        double square=0.;
        for(size_t l=0;l<H.size();++l) {
            const auto& c=H[l];
            double val=0.;
            for(int k=0;k<3;++k) val+=dot3(c.d[k],d[c.i[k]]);
            h[l]=val;
        }
        for(const auto& f:radial) h[f.col]+=dir[f.i]*f.d;
        for(double a:h) square+=a*a;
        if(!(square>0.) || !std::isfinite(square)) throw std::runtime_error("Вырождение системы K");
        const double alpha=rr/square;
        std::fill(y.begin(),y.end(),V{});
        for(size_t l=0;l<H.size();++l) {
            const auto& c=H[l];
            const double a=alpha*h[l];coeff[l]+=a;
            for(int k=0;k<3;++k) y[c.i[k]]=y[c.i[k]]+c.d[k]*a;
        }
        for(size_t i=0;i<v.size();++i) r[i]=r[i]-y[i];
        for(int i:active) tmp[i]=0.;
        for(const auto& f:radial) tmp[f.i]+=f.d*h[f.col];
        for(int i:active) rem[i]-=alpha*tmp[i];
        const double next=norm();
        for(int i:active) dir[i]=pre[i]+dir[i]*(next/rr);
        for(size_t i=0;i<v.size();++i) d[i]=z[i]+d[i]*(next/rr);
        rr=next;
    }
    for(size_t j=0;j<H.size();++j) {
        const auto& t=H[j];
        K.push_back({t.i[0],t.i[1],t.i[2],coeff[j]});
    }
    for(const auto& cycle:K) maxK=std::max(maxK,std::abs(cycle.c));
    errK=checkK();
    if(compact) {
        const auto keys=edge_map(m);edgeK.assign(m.edge_count,0.);
        for(const auto& cycle:K) {
            const Id u[]={Id(cycle.i),Id(cycle.j),Id(cycle.k),Id(cycle.i)};
            for(int t=0;t<3;++t) {
                const Id e=keys.at(std::minmax(u[t],u[t+1]));
                edgeK[e]+=m.edge_begin[e]==u[t]?cycle.c:-cycle.c;
            }
        }
    }
    if(!(errK<1.e-8)) throw std::runtime_error("Система K несовместна");
}

// Контроль реальных площадок и тензоров обеих сторон при произвольной фазе.
void validate(const Body& a,const Body& b,std::ostream& out) {
    double first=0.,third=0.,area=0.,raw=0.,minV=1.,vol=0.;
    const double angles[]={0.,.17,.54,1.,1.e-7,.99,4.432,1.5};
    for(double fraction:angles) {
        const double phi=a.p.delta*fraction,c=std::cos(phi),s=std::sin(phi);
        std::vector<Ledger> A(a.v.size()),B(b.v.size());
        double size[3]{};
        overlay(a.p,b.p,a.skin,b.skin,phi,[&](const Tile& z) {
            size[z.type]+=z.area;
            // Первые моменты в локальных осях относительно соответствующего узла.
            const auto fix=[](Ledger& l,V S,Matrix M,V x) {
                l.area=l.area+S;
                M.plus(S,x,-1.);
                for(int k=0;k<3;++k) l.matrix[k]=M.a[k]+l.matrix[k];
            };
            fix(A[z.a],z.S,z.M,a.m.coordinate(z.a));
            auto M=z.M.turnBy(c,s);
            for(auto& row:M.a) row=row*(-1.);
            fix(B[z.b],rot(z.S,c,s)*(-1.),M,b.m.coordinate(z.b));
        });
        for(int j=0;j<3;++j) area=std::max(area,std::abs(size[j]-tau*(j?.5:1.)));
        // Контроль всех внутренних узлов и обеих сторон стыка без физических границ.
        const auto inspect=[&](const Body& g,std::vector<Ledger>& L) {
            const auto m=g.m;
            for(Id i=0;i<m.edge_count;++i) {
                const auto x=m.edge_begin[i],y=m.edge_end[i];
                const auto r=(m.coordinate(y)-m.coordinate(x))*.5;
                L[x].face(g.S[i],r,0.);L[y].face(g.S[i]*(-1.),r*(-1.),0.);
            }
            for(Id i=0;i<m.node_count;++i) if(!g.p.tags[i].fixed()) {
                for(int j=0;j<3;++j) for(int k=0;k<3;++k)
                    raw=std::max(raw,std::abs(L[i].matrix[j][k]/g.v[i]-double(j==k)));
            }
            for(const auto& f:g.patch) for(int k=0;k<3;++k) {
                L[f.i].matrix[k]=L[f.i].matrix[k]+f.P.a[k];
                L[f.j].matrix[k]=L[f.j].matrix[k]-f.P.a[k];
            }
            for(Id i=0;i<m.node_count;++i) if(!g.p.tags[i].fixed()) {
                const auto& z=L[i];first=std::max(first,length(z.area));minV=std::min(minV,g.v[i]);
                for(int j=0;j<3;++j) for(int k=0;k<3;++k)
                    third=std::max(third,std::abs(z.matrix[j][k]/g.v[i]-double(j==k)));
            }
        };
        inspect(a,A);inspect(b,B);
    }
    double gcl=0.;Values flux(a.v.size());
    for(Id e=0;e<a.m.edge_count;++e) {flux[a.m.edge_begin[e]]+=a.g[e];flux[a.m.edge_end[e]]-=a.g[e];}
    for(size_t j=0;j<a.v.size();++j) {
        vol+=a.v[j];
        if(!a.p.tags[j].fixed()) gcl=std::max(gcl,std::abs(flux[j]));
    }
    std::ostringstream line;line<<std::setprecision(12)<<a.p.n<<','<<a.v.size()<<','<<b.v.size()<<','
       <<a.m.cell_count+b.m.cell_count<<','<<a.K.size()<<','<<a.iterations<<','<<a.maxK<<','<<vol<<','
       <<minV<<','<<area<<','<<first<<','<<gcl<<','<<raw<<','<<third<<','<<a.errK;
    out<<line.str()<<std::endl;
    if(!(minV>0. && area<1.e-8 && first<1.e-9 && third<1.e-8 && gcl<1.e-10))
        throw std::runtime_error("Ошибка замыкания");
}
}
