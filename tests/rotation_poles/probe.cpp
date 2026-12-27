#include "verify.h"

// Имя опыта, префикс CSV, уровень и порядок. Нулевые номера включают всю серию.
int main(int argc,char** argv) try {
    const std::string mode=argc>1?argv[1]:"full-link",tag=argc>2?argv[2]:"run";
    const int scale=argc>3?std::atoi(argv[3]):0,order=argc>4?std::atoi(argv[4]):0;
    if((scale!=0 && (scale<2 || scale>5)) || (order && order!=3 && order!=5))
        throw std::invalid_argument("Допустимы n=2..5, EBR3 и EBR5. Ноль включает серию.");
    if(mode.find("join")!=std::string::npos && mode.find("verify")!=std::string::npos)
        throw std::invalid_argument("Проверка стыка требует двух блоков");
    std::ofstream out(tag+".csv");
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out<<std::setprecision(13);
    if(mode.find("rigid")!=std::string::npos) trial::profile=trial::Profile::Rigid;
    if(mode.find("quad")!=std::string::npos) trial::profile=trial::Profile::Quadratic;
    const trial::Setup options{mode,scale,order};
    if(options.has("split") || options.has("refxy") || options.has("refz"))
        trial::checkInfluenceMode(options);
    if(mode.find("verify")!=std::string::npos) {
        std::ofstream phases(tag+"-phases.csv");
        phases.exceptions(std::ios::failbit|std::ios::badbit);
        phases<<std::setprecision(13);
        phases<<"mode,order,n,field,phase,loA,hiA,loB,hiB,ring,axial,all,missing\n";
        out<<"mode,order,n,inner,outer,tets,cycles,iterations,maxK,volume,minV,area,id1,id2,raw3,id3,id4,r2axis,r2ring,r2rest,K1,sum,skew\n";
        for(int n=scale?scale:2;n<=(scale?scale:4);++n)
            for(int k:{3,5}) if(!order || k==order) {
                trial::Setup o{mode,n,k};
                trial::Part a(o,1),b(o,-1);
                trial::testMoments(a,b,out);trial::phaseProbe(a,b,phases);
            }
        return 0;
    }
    std::ofstream detail;
    if(options.has("split")) {
        detail.open(tag+"-split.csv");
        detail.exceptions(std::ios::failbit|std::ios::badbit);
        detail<<std::setprecision(16);
        trial::Influence::header(detail);
    }
    trial::header(out);
    for(int n=scale?scale:2;n<=(scale?scale:4);++n)
        for(int k:{3,5}) if(!order || k==order)
            trial::integrate({mode,n,k},out,options.has("split")?&detail:nullptr);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
