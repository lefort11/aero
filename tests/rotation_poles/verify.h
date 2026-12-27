#pragma once
#include "experiment.h"
namespace trial {
// Независимый контроль действия сеточного оператора на скалярном поле.
// В первые две части входит перенос через середины рёбер и косая поправка.
Values gridAction(const Part& a,const Values& q,bool midpoint) {
    Values y(q.size());
    if(midpoint) for(Id e=0;e<a.m.edge_count;++e) {
        const auto i=a.m.edge_begin[e],j=a.m.edge_end[e];
        const double f=.5*a.g[e]*(q[i]+q[j]);
        y[i]+=f;y[j]-=f;
    }
    for(const auto& z:a.K) {
        y[z.i]+=z.c*(q[z.j]-q[z.k]);
        y[z.j]+=z.c*(q[z.k]-q[z.i]);
        y[z.k]+=z.c*(q[z.i]-q[z.j]);
    }
    return y;
}

// Контролирует интегральный баланс, кососимметрию, все четыре тождества и
// воспроизведение r^2 на выбранном подмножестве после однократной подготовки.
void testMoments(const Part& a,const Part& b,std::ostream& out) {
    Values q(a.v.size()),s(q.size()),x(q.size());
    for(size_t i=0;i<q.size();++i) {
        const auto r=a.m.coordinate(i);q[i]=r[0]*r[0]+r[1]*r[1];
        x[i]=std::sin(7.*double(i)+.9);s[i]=std::cos(1.7*double(i));
    }
    const auto y=gridAction(a,q,true),Kx=gridAction(a,x,false),Ks=gridAction(a,s,false);
    const auto one=gridAction(a,Values(q.size(),1.),false);
    double polar=0.,first=0.,others=0.,constant=0.;
    long double skew=0.,sum=0.;
    for(size_t i=0;i<q.size();++i) {
        sum+=Kx[i];skew+=x[i]*Ks[i]+s[i]*Kx[i];constant=std::max(constant,std::abs(one[i]));
        if(a.p.tags[i].fixed()) continue;
        const int radius=a.p.tags[i].num.i;
        double& err=!radius?polar:radius==1?first:others;
        err=std::max(err,std::abs(y[i])/a.v[i]);
    }
    std::ostringstream result;validate(a,b,result);
    const std::string line=result.str();
    out<<a.opt.mode<<','<<a.opt.order<<','<<line.substr(0,line.find_first_of("\r\n"))<<','
       <<polar<<','<<first<<','<<others<<','<<constant<<','<<sum<<','<<skew<<std::endl;
}

// Гладкий контакт в косом направлении. На полюсе есть ненулевая
// производная по всем трём осям и ненулевые члены третьего порядка.
// Производная берётся при фиксированной точке в абсолютных осях.
Gas tilted(V x,double t,bool derivative) {
    const V v={{.38,-.16,.27}},w={{1.3,-.74,1.14}};
    const V y=x-v*t;const double f=dot3(w,y)+.4;
    const double rho=derivative?-.125*dot3(w,v)*std::cos(f)-.04*(v[0]*y[1]+v[1]*y[0]):
        1.+.125*std::sin(f)+.04*y[0]*y[1];
    return {{rho,rho*v[0],rho*v[1],rho*v[2],.5*rho*dot3(v,v)+(derivative?0.:1./(gammaGas-1.))}};
}

// Проверка локальной аппроксимации при фиксированном физическом времени.
// Угол блоков меняется независимо от времени профиля.
void tiltedProbe(Part& a,Part& b,Connector& contact,const Polar& polar,std::ostream& out) {
    const double time=.35;
    for(double phase:{0.,.07,.23,.37,.5,.75,.99,1.35}) {
        const double t=phase*a.p.delta,c=std::cos(t),s=std::sin(t);
        for(Part* g:{&a,&b}) for(int i=0;i<int(g->v.size());++i) {
            const V x=g->m.coordinate(i);
            const auto q=g==&a?turn(tilted(rot(x,c,s),time,false),c,-s):tilted(x,time,false);
            std::copy(q.begin(),q.end(),g->u.begin()+5*i);
        }
        contact.assemble(a,b,t);exchange(a,b,t);
        if(a.opt.has("central")) polar.correct(a,b,t);
        if(a.opt.has("glue")) coupleCenters(a,b,t);
        out<<a.opt.mode<<','<<a.opt.order<<','<<a.p.n<<",tilted,"<<phase;
        for(Part* g:{&a,&b}) for(int k:{a.p.n,4*a.p.n}) {
            const int i=g->p.ids[g->p.slot(0,0,k)];
            const auto exactRate=tilted(g->m.coordinate(i),time,true);
            Gas f=getGas(g->rhs,i);if(g==&a) f=turn(f,c,s);
            double peak=0.;
            for(int d=0;d<5;++d) peak=std::max(peak,std::abs(f[d]/g->v[i]+exactRate[d]));
            out<<','<<peak;
        }
        out<<",,,,"<<contact.maxMissing<<std::endl;
    }
}

// Проверка на разных углах. В расчёт каждой фазы подставляется аналитический
// газ в узлах. Передаётся поток с численными следами, как в опыте за оборот.
void phaseProbe(Part& a,Part& b,std::ostream& out) {
    Connector contact;contact.prepare(a,b);
    Polar polar;if(a.opt.has("central")) polar.prepare(a,b);
    for(Profile f:{Profile::Affine,Profile::Quadratic,Profile::Rigid,Profile::Rotor}) {
        profile=f;
        for(double phase:{0.,.07,.23,.37,.5,.75,.99,1.35}) {
            const double t=phase*a.p.delta;
            for(Part* g:{&a,&b}) for(int i=0;i<int(g->v.size());++i) g->set(i,t);
            contact.assemble(a,b,t);exchange(a,b,t);
            if(a.opt.has("central")) polar.correct(a,b,t);
            if(a.opt.has("glue")) coupleCenters(a,b,t);
            Sample r;r.add(a,t,true);r.add(b,t,true);
            const auto name=f==Profile::Affine?"linear":f==Profile::Rigid?"rigid":f==Profile::Quadratic?"quadratic":"swirl";
            out<<a.opt.mode<<','<<a.opt.order<<','<<a.p.n<<','<<name<<','<<phase;
            for(const auto& z:r.pole) out<<','<<z.peak;
            out<<','<<r.ring.peak<<','<<r.axial.peak<<','<<r.all.peak<<','<<contact.maxMissing<<std::endl;
        }
    }
    profile=Profile::Rotor;
    tiltedProbe(a,b,contact,polar,out);
}
}
