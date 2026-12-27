#pragma once
#include "metrics.h"
#include <memory>
namespace trial {
// Набор переключателей отдельных диагностических опытов.
struct Setup {
    std::string mode; // Один режим или комбинация ключей, например slide-wave-half.
    int n,order; // Масштаб сетки и запрашиваемый порядок EBR.
    // Проверяет присутствие указанного ключа в имени опыта.
    bool has(const char* key) const {return mode.find(key)!=std::string::npos;}
    // Слитная сетка нужна для опорного расчёта без разреза.
    bool joined() const {return has("join");}
    // Полностью неподвижная сетка нужна для отделения влияния разреза.
    bool moving() const {return !has("cut") && !has("static");}
    // Формирует штатный шаблон, сохраняя информацию о понижениях на каждой стороне.
    ReconstructionStencil make(const Mesh& mesh) const {
        ReconstructionOptions o;o.scheme=order==3?ReconstructionScheme::Ebr3:ReconstructionScheme::Ebr5;
        return prepare_reconstruction(mesh,o);
    }
};

// Возвращает копию строки из плоского массива консервативных переменных.
inline Gas getGas(const Values& u,int i) {
    Gas q;std::copy_n(&u[5*i],5,q.begin());return q;
}

// Физические потоки через площадки единичной площади по трём осям.
using Tensor=std::array<Gas,3>;
// Вычисляет тензор потока по состоянию q для поправки первого момента.
inline Tensor physical(Gas q) {
    const double p=pressure(q);Tensor f;
    for(int d=0;d<3;++d) {
        const double u=q[d+1]/q[0];
        for(int k=0;k<5;++k) f[d][k]=q[k]*u;
        f[d][d+1]+=p;f[d][4]+=p*u;
    }
    return f;
}

// Одна опора одностороннего МНК.
struct Weight {
    int j; // Индекс соседа.
    V w;   // Коэффициент в обратных единицах длины.
};

// Расширение граничного узла, существующее только на стыке.
struct Trace {
    std::vector<Weight> row; // Статические веса градиента.
    V u[5]{}; // Производные консервативного состояния.
    V f[3][5]{}; // Производные физических потоков по трём осям.

    // Готовит МНК с весом, обратным квадрату длины ребра. Контролирует ранг.
    void prepare(MeshView m,int i) {
        V M[3]{};
        for(auto& t:row) {
            const V dx=m.coordinate(t.j)-m.coordinate(i);
            t.w=dx*(1./dot3(dx,dx));
            for(int d=0;d<3;++d) M[d]=M[d]+t.w*dx[d];
        }
        const double det=dot3(M[0],cross3(M[1],M[2]));
        if(!(det>0.)) throw std::runtime_error("Неполный ранг МНК");
        for(auto& t:row) {
            const V w=t.w;
            for(int d=0;d<3;++d) t.w[d]=dot3(w,cross3(M[(d+1)%3],M[(d+2)%3]))/det;
        }
    }

    // Заполняет производные в узле i по текущему плоскому массиву состояний.
    void update(const Values& state,int i) {
        const Gas q=getGas(state,i);const Tensor flux=physical(q);
        for(int k=0;k<5;++k) {
            u[k]=V{};for(int d=0;d<3;++d) f[d][k]=V{};
        }
        for(const auto& t:row) {
            const Gas y=getGas(state,t.j);const Tensor F=physical(y);
            for(int k=0;k<5;++k) {
                u[k]=u[k]+t.w*(y[k]-q[k]);
                for(int d=0;d<3;++d) f[d][k]=f[d][k]+t.w*(F[d][k]-flux[d][k]);
            }
        }
    }

    // Свёртка момента площадки с градиентом тензора потока.
    Gas shift(const Matrix& M) const {
        Gas y{};
        for(int d=0;d<3;++d) for(int k=0;k<5;++k) y[k]+=dot3(M.a[d],f[d][k]);
        return y;
    }
};

// Состояние решаемой области и её штатная реберная реконструкция.
struct Part:Body {
    Setup opt; // Параметры данного опыта.
    bool spin,wave; // Вращение координат и перенос угловой гармоники.
    Values u,old,rhs; // Газ текущей стадии и начала шага, сумма выходящих потоков.
    ReconstructionStencil st; // Статический штатный EBR.
    std::vector<residual_detail::Surface> faces; // Площадки рёбер в формате aero.
    residual_detail::Geometry geo{}; // Невладеющий вид для расчёта потока.
    std::vector<int> seam,near,idx; // Узлы стыка, маска соседства, номер строки МНК.
    std::vector<Trace> grad; // Градиенты стыка для текущей стадии.
    int sides=0,avg=0,third=0; // Число сторон в узлах стыка, из них усреднения и EBR3.

    // Создаёт подзадачу заданной зоны и подготавливает не зависящие от времени данные.
    Part(Setup o,int zone):Body(o.n,zone),opt(o),spin(zone>=0 && o.moving()),wave(o.has("wave")),
        u(v.size()*5),old(u.size()),rhs(u.size()),st(o.make(mesh)),faces(m.edge_count),near(v.size()),idx(v.size(),-1) {
        const int depth=o.has("hub")?o.n:o.has("core")?o.n-1:o.has("two")?2:o.has("ring")?1:o.has("rad")?0:-1;
        if(spin && !o.has("noK")) solve(depth,o.has("cancel"),o.has("own")?o.order:3,o.has("strict"),o.has("edges"));
        geo.dim=3;geo.nodes=m.node_count;geo.edges=geo.faces=m.edge_count;
        geo.surfaces=faces.data();geo.stencil=st.view();
        geo.options=ResidualOptions(ResidualVariables::Characteristic,ResidualSolver::Roe,gammaGas);
        for(int i=0;i<int(v.size());++i) {
            set(i,0.);
            if(p.tags[i].seam) {idx[i]=int(seam.size());seam.push_back(i);}
        }
        grad.resize(seam.size());
        for(Id e=0;e<m.edge_count;++e) {
            auto& z=faces[e];z.begin=m.edge_begin[e];z.end=m.edge_end[e];
            residual_detail::project_surface(z,CvVector{S[e][0],S[e][1],S[e][2]},3,ResidualFrame());
            for(int h=0;h<2;++h) {
                const int i=int(h?z.end:z.begin),j=int(h?z.begin:z.end);
                if(idx[i]<0) continue;
                grad[idx[i]].row.push_back({j,V{}});near[j]=1;
                const auto scheme=st.data().side_scheme[2*e+h];++sides;
                avg+=scheme==ReconstructionSideScheme::EdgeAverage;
                third+=scheme==ReconstructionSideScheme::Ebr3;
            }
        }
        for(int i:seam) grad[idx[i]].prepare(m,i);
    }

    // Подставляет точный газ в узле i в локальном базисе времени t.
    void set(int i,double t) {
        const auto q=exact(m.coordinate(i),t,wave,spin);std::copy(q.begin(),q.end(),&u[i*5]);
    }

    // Односторонний след в точке x для участка узла i.
    Gas trace(int i,V x) const {
        Gas q=getGas(u,i);const V dx=x-m.coordinate(i);
        for(int k=0;k<5;++k) q[k]+=dot3(grad[idx[i]].u[k],dx);
        return q;
    }

    // Добавляет поток с указанным знаком к выходящему балансу узла i.
    void add(int i,const Gas& f,double sign) {for(int k=0;k<5;++k) rhs[5*i+k]+=sign*f[k];}

    // Вычисляет штатный интегральный поток всех внутренних рёбер и добавки K и P.
    void assemble(const residual_detail::Geometry* extended=nullptr,
                  const std::vector<unsigned char>* flags=nullptr) {
        std::fill(rhs.begin(),rhs.end(),0.);
        using Form=residual_detail::FixedVariables<ResidualVariables::Characteristic>;
        for(Id e=0;e<m.edge_count;++e) {
            EulerFluxResult ans{};const auto& z=faces[e];
            const auto& active=extended && !(*flags)[e]?*extended:geo;
            if(!residual_detail::integrated_edge_flux<true,Form,true,true>(active,e,u.data(),ans,spin?g[e]/z.measure:0.))
                throw std::runtime_error("Ошибка штатного потока на ребре "+std::to_string(e));
            for(int k=0;k<5;++k) {
                // После сложения циклов на ребре для K достаточно значений в его концах.
                const double flux=edgeK.empty()?ans.flux[k]:ans.flux[k]-edgeK[e]*(u[5*z.begin+k]+u[5*z.end+k]);
                rhs[5*z.begin+k]+=flux;rhs[5*z.end+k]-=flux;
            }
        }
        if(edgeK.empty()) for(const auto& c:K) for(int k=0;k<5;++k) {
            const int a=5*c.i+k,b=5*c.j+k,d=5*c.k+k;
            rhs[a]-=c.c*(u[b]-u[d]);rhs[b]-=c.c*(u[d]-u[a]);rhs[d]-=c.c*(u[a]-u[b]);
        }
        if(!p.zone) return;
        for(int i:seam) grad[idx[i]].update(u,i);
        if(!opt.has("noP")) for(const auto& z:patch) {
            const auto l=grad[idx[z.i]].shift(z.P),r=grad[idx[z.j]].shift(z.P);
            Gas f;
            for(int k=0;k<5;++k) f[k]=.5*(l[k]+r[k]);
            add(z.i,f,1.);add(z.j,f,-1.);
        }
    }

    // Применяет поворот абсолютного импульса на стадии row шага от t до t+dt.
    void advance(Stage row,double t,double dt,bool save) {
        const aero::rotation::Stage moving(row,{ez,spin?1.:0.},dt);
        const double next=t+row.forward_weight*(row.time_fraction+1.)*dt;
        const bool pin=opt.has("pin");
        for(int i=0;i<int(v.size());++i) {
            if(p.tags[i].fixed() || (pin && idx[i]>=0)) {set(i,next);continue;}
            if(!aero::rotation::advance_gas(moving,5,&old[5*i],&u[5*i],&rhs[5*i],v[i],dt,&u[5*i],save))
                throw std::runtime_error("Ошибка обновления газа");
        }
    }
};

#include "crossing.h"

// Прибавляет единый поток пересечения в обоих базисах с разными знаками.
void exchange(Part& a,Part& b,double t) {
    const double phi=a.spin?t:0.,c=std::cos(phi),s=std::sin(phi);
    const bool truth=a.opt.has("truth"),cov=!a.opt.has("noP");
    overlay(a.p,b.p,a.skin,b.skin,phi,[&](const Tile& z) {
        const V x=z.x*(1./z.area);
        const auto l=truth?exact(x,t,a.wave,a.spin):a.trace(z.a,x);
        const auto r=truth?l:turn(b.trace(z.b,rot(x,c,s)),c,-s);
        EulerFluxResult ans{};
        if(roe_conservative(3u,l.data(),r.data(),z.S.values,gammaGas,&ans)!=EulerStatus::Success)
            throw std::runtime_error("Недопустимый след Роу");
        Gas f;const double measure=length(z.S);
        for(int k=0;k<5;++k) f[k]=ans.flux[k]*measure;
        if(!z.type && cov) {
            Matrix M=z.M;M.plus(z.S,x,-1.);
            const auto left=a.grad[a.idx[z.a]].shift(M);
            const auto right=turn(b.grad[b.idx[z.b]].shift(M.turnBy(c,s)),c,-s);
            for(int k=0;k<5;++k) f[k]+=.5*(left[k]+right[k]);
        }
        a.add(z.a,f,1.);b.add(z.b,turn(f,c,s),-1.);
    });
}

// Контроль отклонения от точного состояния в объёмной норме.
struct Error {
    double sum=0.,vol=0.,peak=0.; // Взвешенная сумма квадратов, объём, максимум по компонентам.
    // Учитывает ошибку err в узле объёма v.
    void put(const Gas& err,double v) {
        vol+=v;
        for(double x:err) {sum+=v*x*x;peak=std::max(peak,std::abs(x));}
    }
    // Возвращает среднеквадратичную ошибку на рассматриваемой части сетки.
    double l2() const {return vol>0.?std::sqrt(sum/vol):0.;}
};

// Непересекающиеся группы узлов для разделения источников ошибки.
struct Sample {
    int block=0,componentMax=0; // Область и компонента максимальной ошибки.
    Index3 where{}; // Положение максимума в параметрической решётке.
    Error pole[4],ring,axial; // По центру на торец и сторону, первое кольцо и ось вне стыка.
    double centerFields[5]{}; // Максимум по четырём центрам для каждой компоненты.
    Error all,side,cap,rim,layer,bulk,inside,outside,component[5]; // Поле, локальные и покомпонентные нормы.
    // Измеряет состояние или невязку точного стационарного решения в момент t.
    void add(const Part& a,double t,bool residual) {
        for(int i=0;i<int(a.v.size());++i) {
            const Vertex& tag=a.p.tags[i];if(tag.fixed()) continue;
            const auto ref=exact(a.m.coordinate(i),t,a.wave,a.spin);
            const auto q=getGas(a.u,i);Gas e{};
            for(int k=0;k<5;++k) e[k]=residual?a.rhs[5*i+k]/a.v[i]:q[k]-ref[k];
            if(residual && a.spin) {
                e[1]-=q[2];e[2]+=q[1];
                if(profile==Profile::Affine) {
                    const auto y=rot(a.m.coordinate(i),std::cos(t),std::sin(t));
                    const double dr=-.1*y[1]-.2*y[0];
                    e[0]+=dr;e[3]+=.4*dr;e[4]+=.08*dr;
                }
            }
            const double v=a.v[i];
            for(int k=0;k<5;++k) if(std::abs(e[k])>all.peak) {
                block=a.p.zone;where=tag.num;componentMax=k;
                all.peak=std::abs(e[k]);
            }
            if(tag.seam && !tag.num.i) {
                pole[(a.p.zone<0?2:0)+(tag.seam==4)].put(e,v);
                for(int k=0;k<5;++k) centerFields[k]=std::max(centerFields[k],std::abs(e[k]));
            }
            if(tag.seam && tag.num.i==1) ring.put(e,v);
            if(!tag.seam && !tag.num.i) axial.put(e,v);
            all.put(e,v);
            (tag.seam==1?side:tag.seam>0?(tag.seam&1?rim:cap):a.near[i]?layer:bulk).put(e,v);
            (a.p.zone<0?outside:inside).put(e,v);
            for(int k=0;k<5;++k) component[k].put(Gas{{e[k]}},v);
        }
    }

    // Записывает измерение в таблицу, оставляя раздельные вклады в квадрат нормы.
    void write(std::ostream& out,const Part& a,const Part* b,int step,double t) {
        const int sides=a.sides+(b?b->sides:0);
        out<<a.opt.mode<<','<<a.opt.order<<','<<a.opt.n<<','<<step<<','<<t<<','<<sides
           <<','<<a.avg+(b?b->avg:0)<<','<<a.third+(b?b->third:0)<<','<<all.l2()<<','<<all.peak;
        for(const auto& group:{side,cap,rim,layer,bulk,inside,outside})
            out<<','<<group.l2()<<','<<group.peak<<','<<group.sum/std::max(all.sum,1.e-300);
        for(const auto& q:component) out<<','<<q.l2();
        out<<','<<block<<','<<where.i<<','<<where.j<<','<<where.k<<','<<componentMax;
        double maxPole=0.;
        for(const auto& z:pole) {maxPole=std::max(maxPole,z.peak);out<<','<<z.peak;}
        out<<','<<maxPole<<','<<ring.peak<<','<<axial.peak;
        for(double q:centerFields) out<<','<<q;
        out<<','<<a.errK<<','<<a.iterations<<std::endl;
    }
};

// Выводит заголовок таблицы ошибок.
void header(std::ostream& out) {
    out<<"mode,order,n,step,t,sides,avg,ebr3,l2,peak";
    for(auto g:{"side","cap","rim","layer","bulk","inner","outer"}) out<<','<<g<<','<<g<<"Max,"<<g<<"Share";
    out<<",rho,mx,my,mz,E,zone,i,j,k,field,loA,hiA,loB,hiB,pole,ring,axial,pRho,pX,pY,pZ,pE,id4,iterations\n";
}

// Только на оси обе копии узла навсегда имеют одинаковые координаты и w=0.
// Приводит балансы в одни оси, объединяет объёмы и возвращает каждую долю.
void coupleCenters(Part& a,Part& b,double t) {
    const double c=std::cos(t),s=std::sin(t);
    for(int k:{a.p.n,4*a.p.n}) {
        const int i=a.p.ids[a.p.slot(0,0,k)],j=b.p.ids[b.p.slot(0,0,k)];
        const auto x=getGas(a.rhs,i),y=turn(getGas(b.rhs,j),c,-s);
        Gas df;
        for(int d=0;d<5;++d) df[d]=(y[d]*a.v[i]-x[d]*b.v[j])/(a.v[i]+b.v[j]);
        a.add(i,df,1.);b.add(j,turn(df,c,s),-1.);
    }
}

// Элемент строки чисто сеточного переноса в центре. Коэффициенты от K и g/2
// собираются единожды. Диагональ g/2 суммируется в ноль в свободной строке.
struct GridEntry {
    int node; // Номер вершины ротора.
    double coeff; // Ориентированный объём при единичной угловой скорости.
};

// Две части физической дивергенции в осях ротора, в единицах U за время.
struct PoleTerms {
    Gas xy{}; // Поперечные производные с двух первых колец.
    Gas z{};  // Осевая производная по паре ближайших узлов.
};

// Дополнительный оператор на двух неподвижных точках. Сеточный перенос
// полностью сохраняется, заменяется лишь оставшаяся часть суммарного баланса.
struct Polar {
    // Статические данные для объединения двух контрольных объёмов на оси.
    struct End {
        int i,j; // Совпадающие узлы двух сеток в собственных нумерациях.
        int k,sign; // Индекс плоскости и направление от неё к внешней сетке.
        std::vector<GridEntry> row; // Статическая строка G+K в центре ротора.
    };
    std::vector<End> ends; // Нижняя и верхняя плоскость.

    // Готовит строки по имеющимся тройкам и рёбрам, не меняет K.
    void prepare(const Part& a,const Part& b) {
        for(int k:{a.p.n,4*a.p.n}) {
            const int i=a.p.ids[a.p.slot(0,0,k)],j=b.p.ids[b.p.slot(0,0,k)];
            End z{i,j,k,k==a.p.n?-1:1,{}};
            std::map<int,double> w;
            for(Id e=0;e<a.m.edge_count;++e) {
                const int u=int(a.m.edge_begin[e]),v=int(a.m.edge_end[e]);
                if(i==u) w[v]+=.5*a.g[e];
                if(i==v) w[u]-=.5*a.g[e];
            }
            for(const auto& cycle:a.K) {
                const int t[]={cycle.i,cycle.j,cycle.k,cycle.i,cycle.j};
                for(int l=0;l<3;++l) if(t[l]==i) {
                    w[t[l+1]]+=cycle.c;w[t[l+2]]-=cycle.c;
                }
            }
            for(const auto& e:w) z.row.push_back({e.first,e.second});
            ends.push_back(z);
        }
    }

    // Возвращает данные узла i для формулы центра на стадии t.
    // В контрольном опыте заменяется только чтение. Поле блока не перезаписывается.
    static Gas read(const Part& a,int i,double t,bool analytic) {
        return analytic?exact(a.m.coordinate(i),t,a.wave,a.spin):getGas(a.u,i);
    }

    // Вычисляет поперечную дивергенцию по первому кольцу в осях блока на стадии t.
    // Флаг analytic включает подстановку точного решения при чтении кольца.
    // Суммирование по углу воспроизводит линейные производные и гасит квадратичные.
    static Gas lateral(const Part& a,int k,double t,bool analytic) {
        Gas y{};
        for(int j=0;j<a.p.nt;++j) {
            const int i=a.p.ids[a.p.slot(1,j,k)];const V u=a.m.coordinate(i);
            const auto F=physical(read(a,i,t,analytic));
            for(int d=0;d<5;++d) y[d]+=u[0]*F[0][d]+u[1]*F[1][d];
        }
        for(auto& val:y) val*=2./(a.p.nt*a.p.h*a.p.h);
        return y;
    }

    // Вносит консервативную разность в центр и с обратным знаком по кольцу.
    // Сравнение потоков выполняется в базисе ротора, t задаёт фазу сетки.
    // При запросе сохраняет оба слагаемых до перераспределения в массиве terms.
    void correct(Part& a,Part& b,double t,std::array<PoleTerms,2>* terms=nullptr) const {
        const double c=std::cos(t),s=std::sin(t);
        const bool refxy=a.opt.has("refxy"),refz=a.opt.has("refz");
        for(const auto& z:ends) {
            const int l=a.p.ids[a.p.slot(0,0,z.k-z.sign)],r=b.p.ids[b.p.slot(0,0,z.k+z.sign)];
            const auto F=physical(read(a,l,t,refz)),H=physical(turn(read(b,r,t,refz),c,-s));
            const auto x=lateral(a,z.k,t,refxy),y=turn(lateral(b,z.k,t,refxy),c,-s);
            const auto ra=getGas(a.rhs,z.i),rb=turn(getGas(b.rhs,z.j),c,-s);
            const double vol=a.v[z.i]+b.v[z.j];
            Gas change{};
            for(int d=0;d<5;++d) {
                const double dz=z.sign*(H[2][d]-F[2][d])/(2.*a.p.h);
                const double dr=.5*(x[d]+y[d]);
                if(terms) {
                    PoleTerms& rates=(*terms)[z.sign>0?1:0];
                    rates.xy[d]=dr;
                    rates.z[d]=dz;
                }
                change[d]=vol*(dr+dz)-ra[d]-rb[d];
            }
            if(a.spin) for(auto v:z.row) for(int d=0;d<5;++d)
                change[d]-=v.coeff*(a.u[5*v.node+d]-a.u[5*z.i+d]);
            const auto other=turn(change,c,s);
            a.add(z.i,change,.5);b.add(z.j,other,.5);
            for(int j=0;j<a.p.nt;++j) {
                a.add(a.p.ids[a.p.slot(1,j,z.k)],change,-.5/a.p.nt);
                b.add(b.p.ids[b.p.slot(1,j,z.k)],other,-.5/b.p.nt);
            }
        }
    }
};

#include "influence.h"

// Выполняет SSPRK3 и сохраняет срезы в out. Необязательный поток detail получает
// разложение ошибки в неподвижных осях после каждого законченного шага.
void integrate(Setup o,std::ostream& out,std::ostream* detail=nullptr) {
    const bool split=o.has("split");
    if(split || o.has("refxy") || o.has("refz")) checkInfluenceMode(o);
    if(split && !detail) throw std::invalid_argument("Не задан поток детализации");
    std::unique_ptr<Influence> influence(split?new Influence:nullptr);
    Part a(o,o.joined()?0:1);
    std::unique_ptr<Part> b(o.joined()?nullptr:new Part(o,-1));
    const auto stages=aero::explicit_detail::ssprk3_stages();
    Connector contact;
    if(b) contact.prepare(a,*b);
    Polar polar;
    if(b && o.has("central")) polar.prepare(a,*b);
    const bool full=o.has("full");
    const int steps=(full?120:12)*o.n*o.n*(o.has("half")?2:1);
    const double dt=(full?tau:.24)/steps;
    for(int it=0;it<steps;++it) {
        for(unsigned j=0;j<stages.count;++j) {
            const auto row=stages.data[j];
            const double t=dt*(it+row.time_fraction);
            if(b) {
                contact.assemble(a,*b,t);
                exchange(a,*b,t);
                if(o.has("central")) polar.correct(a,*b,a.spin?t:0.,split?&influence->rates:nullptr);
                if(split) influence->advance(row,t,dt,!j);
                if(o.has("glue")) coupleCenters(a,*b,a.spin?t:0.);
            } else a.assemble();
            if(!it && !j && !a.wave) {
                Sample r;r.add(a,0.,true);if(b) r.add(*b,0.,true);
                r.write(out,a,b.get(),0,0.);
            }
            a.advance(row,dt*it,dt,!j);if(b) b->advance(row,dt*it,dt,!j);
        }
        if(split) influence->write(*detail,polar,a,*b,it+1,dt*(it+1));
        if((it+1)%(steps/(full?12:3))==0) {
            const double t=dt*(it+1);
            Sample r;r.add(a,t,false);if(b) r.add(*b,t,false);
            r.write(out,a,b.get(),it+1,t);
            if(it+1==steps) std::cerr<<o.mode<<' '<<o.order<<' '<<o.n<<' '<<r.all.l2()<<' '<<r.all.peak
                <<" missing "<<contact.maxMissing<<std::endl;
        }
    }
}
}
