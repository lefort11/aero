#pragma once
// Подключается после Polar в пространстве trial. У двух выбранных профилей
// оба точных слагаемых дивергенции в центре равны нулю по отдельности.
// В этих условиях можно измерять накопленный вклад каждого источника ошибки.
void checkInfluenceMode(const Setup& o) {
    if(o.joined() || !o.moving() || !o.has("central") || !o.has("glue") ||
       !o.has("edges") || !o.has("cancel") || o.has("verify") || o.has("pin") ||
       o.has("noK") || profile!=Profile::Rotor)
        throw std::invalid_argument("Для анализа нужен вращающийся стык с central, glue, cancel и edges");
}

// Накопление двух частей ошибки без обратной связи с интегратором.
// В таблицу попадают знаковые величины, чтобы не потерять взаимную компенсацию.
struct Influence {
    std::array<PoleTerms,2> rates{}; // Дивергенции в осях A для текущей стадии.
    std::array<PoleTerms,2> start{}; // Оба вклада в начале шага в неподвижных осях.
    std::array<PoleTerms,2> value{}; // Накопленные изменения U в неподвижных осях.

    // На каждой стадии row поворачивает дивергенции из базиса момента t.
    // Интегрирует их с тем же шагом dt и знаком, что и у исходной невязки.
    // На первой стадии first сохраняет оба значения в начале физического шага.
    void advance(Stage row,double t,double dt,bool first) {
        if(first) start=value;
        const double c=std::cos(t),s=std::sin(t);
        for(size_t p=0;p<rates.size();++p) {
            for(auto member:{&PoleTerms::xy,&PoleTerms::z}) {
                const Gas rate=turn(rates[p].*member,c,s);
                Gas& u=value[p].*member;
                const Gas& old=start[p].*member;
                for(int d=0;d<5;++d) u[d]=row.combine(old[d],u[d]-dt*rate[d]);
            }
        }
    }

    // Записывает названия столбцов в поток out. Конечный индекс поля равен 4.
    static void header(std::ostream& out) {
        out<<"mode,order,n,step,t,cap,field,xy,z,errA,errB,ringMax,axisMax\n";
    }

    // Возвращает ошибку узла i блока g на момент t в неподвижном базисе.
    static Gas error(const Part& g,int i,double t) {
        const auto ref=exact(g.m.coordinate(i),t,g.wave,g.spin);
        Gas e=getGas(g.u,i);
        for(int d=0;d<5;++d) e[d]-=ref[d];
        return g.spin?turn(e,std::cos(t),std::sin(t)):e;
    }

    // Покомпонентно обновляет максимум модулей ошибок по одной группе соседей.
    static void include(Gas& peak,const Gas& e) {
        for(int d=0;d<5;++d) peak[d]=std::max(peak[d],std::abs(e[d]));
    }

    // Сохраняет оба торца и обе копии центра на шаге step в момент t.
    // axisMax учитывает только два соседа по оси, ringMax — два первых кольца.
    void write(std::ostream& out,const Polar& polar,const Part& a,const Part& b,int step,double t) const {
        for(const auto& end:polar.ends) {
            const auto& u=value[end.sign>0?1:0];
            const Gas x=error(a,end.i,t),y=error(b,end.j,t);
            Gas ring{},axis{};
            for(const Part* g:{&a,&b}) {
                const int k=end.k+(g==&a?-end.sign:end.sign);
                include(axis,error(*g,g->p.ids[g->p.slot(0,0,k)],t));
                for(int j=0;j<g->p.nt;++j)
                    include(ring,error(*g,g->p.ids[g->p.slot(1,j,end.k)],t));
            }
            for(int d=0;d<5;++d)
                out<<a.opt.mode<<','<<a.opt.order<<','<<a.p.n<<','<<step<<','<<t<<','
                   <<end.sign<<','<<d<<','<<u.xy[d]<<','<<u.z[d]<<','<<x[d]<<','<<y[d]
                   <<','<<ring[d]<<','<<axis[d]<<'\n';
        }
    }
};
