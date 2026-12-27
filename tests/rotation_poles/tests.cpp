#include "../test_suite.h"
#include "verify.h"

namespace {
using namespace trial;
using aero_test::require;
using aero_test::require_close;
const char mode[]="link-wide-ring-glue-central-cancel-edges"; // Проверяемая комбинация опыта.

// Проверяет действие коэффициентов на рёбрах независимо от разложения по циклам.
// Сравнивает все узлы, включая закреплённые, и баланс в арифметике double.
void checkEdges(const Part& a) {
    require(a.edgeK.size()==a.m.edge_count,"Missing EBR edge coefficients");
    Values q(a.v.size()),action(q.size()),constant(q.size());
    for(size_t i=0;i<q.size();++i) q[i]=std::sin(1.7*double(i)+.2);
    const auto reference=gridAction(a,q,false);
    for(Id e=0;e<a.m.edge_count;++e) {
        const Id i=a.m.edge_begin[e],j=a.m.edge_end[e];
        const double f=a.edgeK[e]*(q[i]+q[j]);
        action[i]+=f; action[j]-=f;
        constant[i]+=2.*a.edgeK[e]; constant[j]-=2.*a.edgeK[e];
        for(Id p:{i,j}) if(a.p.tags[p].seam && a.p.tags[p].num.i==0)
            require_close((.5*a.g[e]+a.edgeK[e])/a.v[p],0.,1.e-9,true);
    }
    double sum=0.,energy=0.;
    for(size_t i=0;i<q.size();++i) {
        require_close(action[i],reference[i],1.e-12,true);
        require_close(constant[i],0.,1.e-12,true);
        sum+=action[i]; energy+=q[i]*action[i];
    }
    require_close(sum,0.,1.e-12,true);
    require_close(energy,0.,1.e-12,true);
}

// Суммирует изменение баланса блока от сохранённой стадии в его собственных осях.
Gas difference(const Part& g,const Values& before) {
    Gas result{};
    for(size_t i=0;i<g.v.size();++i)
        for(int d=0;d<5;++d) result[d]+=g.rhs[5*i+d]-before[5*i+d];
    return result;
}

// Проверяет пять законов сохранения на косой волне при ненулевом угле.
// Сравнивает обе копии каждого центра только после перевода импульса в общие оси.
void checkBalance() {
    Setup o{mode,2,5};
    Part a(o,1),b(o,-1);
    Connector contact; contact.prepare(a,b);
    Polar polar; polar.prepare(a,b);
    const double t=.17,c=std::cos(t),s=std::sin(t);
    for(Part* g:{&a,&b}) for(int i=0;i<int(g->v.size());++i) {
        const V x=g->m.coordinate(i);
        const auto q=g==&a?turn(tilted(rot(x,c,s),.35,false),c,-s):tilted(x,.35,false);
        std::copy(q.begin(),q.end(),g->u.begin()+5*i);
    }
    contact.assemble(a,b,t);
    require(contact.maxMissing>0,"Coarse EBR5 must exercise the fallback");
    // Откат должен исключить недоступные узлы из всех строк, где они требуются.
    const auto checkFallback=[](const Part& part,const Part& other,const Halo& halo,double phi) {
        const int base=int(std::floor(phi/part.p.delta));
        const double phase=phi-base*part.p.delta,den=std::sin(part.p.delta);
        for(size_t h=0;h<halo.ghosts.size();++h) {
            Support donor;
            if(donor.locate(other.p,halo.ghosts[h],base,phase,
                            std::sin(part.p.delta-phase)/den,std::sin(phase)/den)) continue;
            for(Id e:halo.readers[h]) require(halo.flags[e]==1,"EBR row still uses a missing donor");
            for(int i:halo.traces[h]) require(halo.local[i]==1,"Trace still uses a missing donor");
        }
    };
    checkFallback(a,b,contact.A,t); checkFallback(b,a,contact.B,-t);
    exchange(a,b,t);
    const Values left=a.rhs,right=b.rhs;
    const Values stateA=a.u,stateB=b.u,coefficients=a.edgeK;
    const char* suffix[]={"","-refxy","-refz","-refxy-refz"};
    std::array<PoleTerms,2> control{};
    for(int test=0;test<4;++test) {
        // Во всех четырёх случаях начальный численный газ и балансы одинаковы.
        a.rhs=left; b.rhs=right;
        a.opt.mode=b.opt.mode=std::string(mode)+suffix[test];
        std::array<PoleTerms,2> terms{};
        polar.correct(a,b,t,&terms);
        if(!test) control=terms;
        require(a.u==stateA && b.u==stateB && a.edgeK==coefficients,"Diagnostic changed gas or K");
        for(size_t p=0;p<terms.size();++p) for(int d=0;d<5;++d) {
            require_close(terms[p].xy[d],(test&1)?0.:control[p].xy[d],1.e-12,true);
            require_close(terms[p].z[d],(test&2)?0.:control[p].z[d],1.e-12,true);
        }
        coupleCenters(a,b,t);
        const auto x=turn(difference(a,left),c,s),y=difference(b,right);
        for(int d=0;d<5;++d) require_close(x[d]+y[d],0.,1.e-12,true);
        require(polar.ends.size()==2,"Both caps must be coupled");
        for(const auto& z:polar.ends) {
            const auto u=turn(getGas(a.rhs,z.i),c,s),v=getGas(b.rhs,z.j);
            for(int d=0;d<5;++d) require_close(u[d]/a.v[z.i],v[d]/b.v[z.j],1.e-11,true);
        }
    }
    for(const auto& term:control) {
        require(std::abs(term.xy[0])>1.e-5,"Missing transverse signal");
        require(std::abs(term.z[0])>1.e-5,"Missing axial signal");
    }
}

// Разделяет контрольную строку стенда, сохраняя пустые поля косой волны.
std::vector<std::string> columns(const std::string& line) {
    std::istringstream input(line);
    std::vector<std::string> items;
    std::string field;
    while(std::getline(input,field,',')) items.push_back(field);
    return items;
}

// Возвращает максимальную невязку в четырёх копиях центров на сетке n.
// Проверяет тождества и неподвижность K при восьми поворотах каждого поля.
double checkLevel(int n,int order) {
    Setup o{mode,n,order};
    Part a(o,1),b(o,-1);
    checkEdges(a);
    const auto saved=a.edgeK;
    std::ostringstream metrics;
    testMoments(a,b,metrics);
    const auto row=columns(metrics.str());
    require(row.size()==23,"Incomplete moment report");
    for(int j:{12,13,15,16,17,18,20,21,22}) require_close(std::stod(row[j]),0.,1.e-9,true);
    std::stringstream phases;
    phases<<std::setprecision(16);
    phaseProbe(a,b,phases);
    require(saved==a.edgeK,"K changed with sliding phase");
    double peak=0.;
    std::string line;
    std::map<std::string,int> counts;
    while(std::getline(phases,line)) {
        const auto fields=columns(line);
        require(fields.size()==13,"Incomplete phase report");
        // На n=2 часть виртуальных опор EBR5 выходит за внешний край.
        // В остальных случаях ни одна строка не должна требовать отката.
        if(order!=5 || n!=2) require(fields[12]=="0","Missing EBR donor");
        ++counts[fields[3]];
        for(int j=5;j<=8;++j) {
            const double error=std::stod(fields[j]);
            require(std::isfinite(error),"Nonfinite pole residual");
            if(fields[3]=="tilted") peak=std::max(peak,error);
            else require_close(error,0.,1.e-9,true);
        }
        if(fields[3]=="linear") require_close(std::stod(fields[11]),0.,1.e-8,true);
    }
    for(const auto name:{"linear","quadratic","rigid","swirl","tilted"})
        require(counts[name]==8,"Incomplete phase sweep");
    return peak;
}

// Проверяет локальный порядок на точном решении для указанной схемы.
void checkOrder(int order) {
    const double coarse=checkLevel(2,order),fine=checkLevel(3,order);
    const double rate=std::log(coarse/fine)/std::log(1.5);
    require(rate>1.97 && rate<2.03,"Expected order two at both poles");
}

// Два ортогональных вклада импульса после четверти оборота проверяют знак
// невязки и направление перехода в неподвижные оси независимо от геометрии.
void checkSplitFrame() {
    Influence record;
    record.rates[0].xy[1]=2.;
    record.rates[1].z[2]=4.;
    record.advance(explicit_detail::first_euler_stage(),tau/4.,.25,true);
    require_close(record.value[0].xy[2],-.5,1.e-12,true);
    require_close(record.value[1].z[1],1.,1.e-12,true);
    require_close(record.value[1].xy[2],0.,1.e-12,true);
    require_close(record.value[0].z[1],0.,1.e-12,true);
    aero_test::expect_error<std::invalid_argument>([]{
        checkInfluenceMode({"link-split",2,3});
    },"","Invalid configuration accepted");
}

// Сверяет разложение со всеми пятью компонентами в обеих копиях центров после
// каждого физического шага. Снятие диагностики обязано сохранять исходную историю.
void checkSplitIntegration() {
    std::stringstream reference,history,detail;
    reference<<std::setprecision(16);
    history<<std::setprecision(16);
    detail<<std::setprecision(16);
    const std::string original=std::string(mode)+"-wave";
    integrate({original,2,5},reference);
    integrate({original+"-split",2,5},history,&detail);
    std::string line,baseline;
    while(std::getline(history,line)) {
        require(bool(std::getline(reference,baseline)),"Unexpected history row");
        line.erase(original.size(),6);
        require(line==baseline,"Passive split changed numerical solution");
    }
    require(!std::getline(reference,baseline),"Missing history row");
    int count=0;
    double signal=0.;
    while(std::getline(detail,line)) {
        const auto f=columns(line);
        require(f.size()==13 && std::stoi(f[3])==1+count/10,"Incomplete time step");
        require(std::stoi(f[5])==(count%10<5?-1:1) && std::stoi(f[6])==count%5,"Wrong cap or field");
        const double x=std::stod(f[7]),z=std::stod(f[8]);
        for(int i:{9,10}) require_close(std::stod(f[i]),x+z,1.e-11,true);
        for(int i:{11,12}) require(std::stod(f[i])>=0.,"Invalid support error");
        signal=std::max(signal,std::min(std::abs(x),std::abs(z)));
        ++count;
    }
    require(count==480 && signal>1.e-6,"Empty split diagnostic");
}

// Короткое интегрирование с реальным обменом на стадиях SSPRK3 и потоком Роу.
void checkStages() {
    std::stringstream history;
    integrate({mode,2,3},history);
    std::string line;
    int count=0;
    while(std::getline(history,line)) {
        const auto data=columns(line);
        require(data.size()==55,"Incomplete stage report");
        for(int i:{8,9,45}) require(std::isfinite(std::stod(data[i])),"Nonfinite solution");
        if(++count==4) require_close(std::stod(data[4]),.24,1.e-12,true);
    }
    require(count==4,"Unexpected number of time samples");
}
}

// Регистрирует независимые проверки математического стенда.
int main() {
    aero_test::TestSuite suite;
    aero_test::add_test(suite,"EBR3 poles, moments and phase sweep",[]{checkOrder(3);});
    aero_test::add_test(suite,"EBR5 poles, moments and phase sweep",[]{checkOrder(5);});
    aero_test::add_test(suite,"Conservation in common axes",checkBalance);
    aero_test::add_test(suite,"Moving SSPRK3 stages",checkStages);
    aero_test::add_test(suite,"Pole split in fixed axes",checkSplitFrame);
    aero_test::add_test(suite,"SSPRK3 budget and passive observation",checkSplitIntegration);
    return aero_test::run_tests(suite," rotation pole tests passed");
}
