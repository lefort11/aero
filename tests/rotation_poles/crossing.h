#pragma once
// Этот файл подключается в пространстве trial после определения Part.
// Расширение актуально для одинаковых цилиндрических сеток опыта.
// Угловой сдвиг не меняет ни высоту, ни радиус опорного узла.

// Геометрия точки виртуального слоя, расположенной на горизонтальной грани.
// После поворота точка попадает в один из двух треугольников соседней призмы.
struct Support {
    int pos[3]{}; // Локальные номера вершин на принимающей данные стороне поиска.
    double weight[3]{}; // Барицентрические веса.
    // Находит опоры виртуальной вершины t в соседней сетке p при сдвиге base+phase.
    // При пересечении с телом или выходе за хордовый край возвращает false.
    bool locate(const Topology& p,Index3 t,int base,double phase,double sn,double sp) {
        const int i=t.i,j=t.j+base,k=t.k;
        // Выдаёт индекс на данном радиусе и луче либо признак отсутствия вершины.
        const auto id=[&](int r,int a){return r<=4*p.n?p.ids[p.slot(r,a,k)]:-1;};
        if(!i || phase==0.) {
            pos[0]=pos[1]=pos[2]=id(i,j);weight[0]=1.;weight[1]=weight[2]=0.;
            return pos[0]>=0;
        }
        // В косоугольном базисе двух лучей вершины имеют координаты
        // (i,0), (i+1,0), (0,i+1), (0,i). Диагональ совпадает с Topology.
        const double x=i*sn,y=i*sp,extra=x+y-i;
        if(i>=4*p.n) return false;
        const int sector=(j%p.nt+p.nt)%p.nt;
        if(p.zone>0 && i>=p.n && i<2*p.n && sector%(p.nt/2)<p.n && k>2*p.n && k<3*p.n)
            return false;
        if(extra>=y/(i+1)) {
            pos[0]=id(i,j);pos[1]=id(i+1,j);pos[2]=id(i+1,j+1);
            weight[0]=1.-extra;weight[1]=extra-y/(i+1);weight[2]=y/(i+1);
        } else {
            pos[0]=id(i,j);pos[1]=id(i,j+1);pos[2]=id(i+1,j+1);
            weight[0]=x/i;weight[1]=1.-extra-x/i;weight[2]=extra;
        }
        return pos[0]>=0 && pos[1]>=0 && pos[2]>=0;
    }
    // Считывает газ с грани в осях донора.
    Gas read(const Part& b) const {
        Gas q{};
        for(int h=0;h<3;++h) for(int k=0;k<5;++k) q[k]+=weight[h]*b.u[5*pos[h]+k];
        return q;
    }
};

// Временная сетка только для построения опор. При радиусе поиска в L слоёв
// начало ребра может быть в L-1 слоях от стыка, конец в L, дальняя опора в 2L.
struct Strip {
    Topology p; // Узлы и тетраэдры полосы в общей нулевой фазе.
    Mesh mesh; // Сетка для геометрического поиска опор.
    MeshView m; // Связность сетки полосы.
    ReconstructionStencil st; // Штатные строки, включая опоры противоположной стороны.
    std::vector<Trace> grad; // Веса для опыта с двусторонним МНК.
    std::vector<int> idx; // Отображение узлов стыка в массив весов.

    // Создаёт полосу для заданного порядка, без контрольных объёмов и решения.
    explicit Strip(const Setup& o):p(o.n,0,o.has("allmesh")?0:(o.order==3?2:4)),
        mesh(std::move(p.data)),m(mesh.view()),st(o.make(mesh)),idx(p.tags.size(),-1) {
        if(!o.has("wide")) return;
        for(size_t i=0;i<idx.size();++i) if(p.tags[i].seam) {idx[i]=int(grad.size());grad.emplace_back();}
        for(Id e=0;e<m.edge_count;++e) {
            const auto i=m.edge_begin[e],j=m.edge_end[e];
            if(idx[i]>=0) grad[idx[i]].row.push_back({int(j),V{}});
            if(idx[j]>=0) grad[idx[j]].row.push_back({int(i),V{}});
        }
        for(size_t i=0;i<idx.size();++i) if(idx[i]>=0) grad[idx[i]].prepare(m,int(i));
    }
};

// Строки EBR с продолжением шаблона через границу блока. Штатный поток читает
// прежний формат CSR, опоры соседнего блока получают номера после локальных узлов.
struct Halo {
    std::vector<Id> starts,ids; // Границы строк и номера опор.
    Values factors; // Безразмерные коэффициенты удвоенных приращений EBR.
    std::vector<Index3> ghosts; // Координаты необходимых виртуальных вершин.
    std::vector<std::vector<Id>> readers; // Рёбра, которым нужна каждая опора.
    std::vector<std::vector<int>> traces; // Следы, использующие данную опору.
    std::vector<std::vector<Weight>> spare; // Запасной вариант строки МНК.
    std::vector<unsigned char> local,next; // Текущие и требуемые откаты к одностороннему следу.
    std::vector<unsigned char> flags; // 0 продолжение, 1 старые строки.
    residual_detail::Geometry geo{}; // Вид для вызова штатной реконструкции.
    size_t missed=0; // Количество опор вне сетки на последней стадии.

    // Копирует только требуемые строки оператора на продолженной решётке.
    // ref используется на подготовке, затем освобождается. Решение с ref не берётся.
    void prepare(Part& a,const Strip& ref,const std::map<Edge,Id>& keys) {
        std::vector<int> numbers(ref.p.tags.size(),-1);
        for(int j=0;j<int(a.v.size());++j) {
            const auto t=a.p.tags[j].num;
            const int pos=ref.p.ids[ref.p.slot(t.i,t.j,t.k)];
            if(pos>=0) numbers[pos]=j;
        }
        const auto& d=ref.st.data();
        starts.push_back(0);flags.assign(a.m.edge_count,0);
        auto owner=[&](Id i){const auto t=a.p.tags[i].num;return Id(ref.p.ids[ref.p.slot(t.i,t.j,t.k)]);};
        for(Id e=0;e<a.m.edge_count;++e) {
            const Id l=a.m.edge_begin[e],rgt=a.m.edge_end[e];
            if(!a.opt.has("allmesh") && a.idx[l]<0 && a.idx[rgt]<0 &&
               (a.opt.order==3 || (!a.near[l] && !a.near[rgt]))) {
                const auto& base=a.st.data();
                for(Id r=2*e;r<2*e+2;++r) {
                    for(Id h=base.offsets[r];h<base.offsets[r+1];++h) {
                        ids.push_back(base.nodes[h]);factors.push_back(base.weights[h]);
                    }
                    starts.push_back(Id(ids.size()));
                }
                continue;
            }
            const Id i=owner(a.m.edge_begin[e]),j=owner(a.m.edge_end[e]);
            const auto key=keys.at(std::minmax(i,j));const bool reverse=ref.m.edge_begin[key]!=i;
            for(Id h=0;h<2;++h) {
                const auto row=2*key+(reverse?1-h:h);
                for(Id r=d.offsets[row];r<d.offsets[row+1];++r) {
                    const Id orig=d.nodes[r];int& index=numbers[orig];
                    if(index<0) {
                        index=int(a.v.size()+ghosts.size());
                        ghosts.push_back(ref.p.tags[orig].num);readers.emplace_back();
                    }
                    ids.push_back(Id(index));factors.push_back((reverse?-1.:1.)*d.weights[r]);
                    if(size_t(index)>=a.v.size()) readers[size_t(index)-a.v.size()].push_back(e);
                }
                starts.push_back(Id(ids.size()));
            }
        }
        // Для следов можно взять ту же звезду соседей, что и при склейке.
        // Весовая строка МНК задана в осях получателя и не меняется с фазой.
        if(a.opt.has("wide")) {
            spare.resize(a.seam.size());traces.resize(ghosts.size());
            local.resize(spare.size());next.resize(spare.size());
            for(int i:a.seam) {
                const int h=a.idx[i];auto& row=a.grad[h].row;
                spare[h].swap(row);row=ref.grad[ref.idx[owner(Id(i))]].row;
                for(auto& term:row) {
                    int& j=numbers[term.j];
                    if(j<0) {
                        j=int(a.v.size()+ghosts.size());ghosts.push_back(ref.p.tags[term.j].num);
                        readers.emplace_back();traces.emplace_back();
                    }
                    term.j=j;
                    if(size_t(j)>=a.v.size()) traces[size_t(j)-a.v.size()].push_back(h);
                }
            }
        }
        a.u.resize(5*(a.v.size()+ghosts.size()));
        geo=a.geo;geo.nodes=geo.stencil.node_count=Id(a.u.size()/5);
        geo.stencil.offsets=starts.data();geo.stencil.nodes=ids.data();geo.stencil.weights=factors.data();
    }

    // Заполняет опоры текущими значениями, переводит абсолютный импульс в оси a.
    // Положительный угол означает переход из координат блока a в координаты b.
    void fetch(Part& a,const Part& b,double phi) {
        int base=int(std::floor(phi/a.p.delta));double phase=phi-base*a.p.delta;
        if(phase<2.e-14) phase=0.;
        if(a.p.delta-phase<2.e-14) {phase=0.;++base;}
        const double c=std::cos(phi),s=std::sin(phi),den=std::sin(a.p.delta);
        const double sn=std::sin(a.p.delta-phase)/den,sp=std::sin(phase)/den;
        if(missed) for(auto& q:flags) if(q==1) q=0;
        missed=0;
        std::fill(next.begin(),next.end(),0);
        for(size_t h=0;h<ghosts.size();++h) {
            Support donor;
            if(!donor.locate(b.p,ghosts[h],base,phase,sn,sp)) {
                ++missed;
                for(auto e:readers[h]) flags[e]=1;
                if(!traces.empty()) for(int i:traces[h]) next[i]=1;
                continue;
            }
            const auto q=turn(donor.read(b),c,-s);
            std::copy(q.begin(),q.end(),a.u.begin()+5*(a.v.size()+h));
        }
        for(size_t h=0;h<next.size();++h) if(local[h]!=next[h]) {
            spare[h].swap(a.grad[h].row);local[h]=next[h];
        }
    }
};

// Однократная геометрическая подготовка и передача виртуальных опор на стадии.
struct Connector {
    Halo A,B; // Расширения обоих шаблонов.
    size_t maxMissing=0; // Максимум пропущенных опор по стадиям.

    // Готовит строки на полосе тетраэдров и освобождает временную сетку.
    void prepare(Part& a,Part& b) {
        Strip ref(a.opt);
        const auto keys=edge_map(ref.m);
        A.prepare(a,ref,keys);B.prepare(b,ref,keys);
    }

    // Получает данные из соседнего блока при фазе текущей стадии и собирает потоки.
    void assemble(Part& a,Part& b,double t) {
        const double phi=a.spin?t:0.;
        A.fetch(a,b,phi);B.fetch(b,a,-phi);
        maxMissing=std::max(maxMissing,A.missed+B.missed);
        a.assemble(&A.geo,&A.flags);b.assemble(&B.geo,&B.flags);
    }
};
