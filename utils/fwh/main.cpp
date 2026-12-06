#include "piece.h"
#include "table_writer.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../../source/aero/rank_gpu.h"
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include <iomanip>
#include <iostream>

namespace aero {
namespace fwh {
namespace {
// Складывает локальные давления на корневом ранге порциями, допустимыми для MPI count.
void reduce_table(const Processes& world,std::vector<double>& table) {
#ifdef AERO_WITH_MPI
    if (world.size>1) for (size_t i=0;i<table.size();) {
        const int n=static_cast<int>(std::min<size_t>(INT_MAX,table.size()-i));
        double* data=table.data()+i;
        MPI_Reduce(world.rank ? data : MPI_IN_PLACE,data,n,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
        i+=static_cast<size_t>(n);
    }
#else
    (void)world;
    (void)table;
#endif
}

// Публикует полностью записанную таблицу. Точность сохраняет все цифры double при чтении.
void write_table(const Settings& s,const Surface& surface,Term term,const double* p,const std::vector<double>& times) {
    const auto path=s.directory+table_name(surface,term);
    TableWriter table(path,s.names);
    for (size_t row=0;row<times.size();++row)
        table.row(times[row],p+row*s.names.size());
    table.finish();
    table.publish();
    std::cout<<path<<" ("<<times.size()<<" samples)\n";
}

// Выполняет все куски на одной сетке наблюдения, согласуя ошибки до каждого обмена.
void run(const Processes& world,const std::string& path) {
    Settings s;
    world.local([&] { s=read_settings(path); });
#ifdef _OPENMP
    if (s.threads) omp_set_num_threads(s.threads);
#else
    if (s.threads>1) throw FieldError("omp_ntr > 1 requires an OpenMP build");
#endif
    int device=-1;
    if (s.cuda) {
#if defined(AERO_WITH_KOKKOS_GPU) && !defined(AERO_WITH_HIP)
        device=select_rank_gpu(world,s.devices);
#else
        throw FieldError("backend = cuda requires KOKKOS_BACKEND=cuda");
#endif
    }
    if (!world.rank) std::cout<<"FW-H "<<(s.cuda ? "CUDA" : "CPU")<<", MPI ranks = "<<world.size<<"\n";
    std::vector<Piece> pieces;
    double first=s.tmin,last=s.tmax;
    world.local([&] {
        pieces.reserve(s.surfaces.size());
        for (const auto& config:s.surfaces) {
            pieces.emplace_back(config,world,s);
            const auto& ref=pieces.back().reference();
            const auto& initial=pieces.front().reference();
            if (ref.rho!=initial.rho || ref.p!=initial.p || ref.perturbations!=initial.perturbations)
                throw FieldError(config.label+": incompatible reference states across surfaces");
            pieces.back().restrict_times(s,first,last);
        }
    });
    first=world.reduce_double(first,true);
    last=world.minimum(last);
    std::vector<double> pressure;
    std::vector<double> observations;
    world.local([&] {
        if (first>last || !std::isfinite(last-first)) throw FieldError("No common observer time window for all surfaces and microphones");
        const double steps=std::floor((last-first)/s.dt);
        if (!std::isfinite(steps) || steps>=static_cast<double>(pressure.max_size()/s.names.size()/s.terms.size()))
            throw FieldError("Observer table too large");
        size_t rows=static_cast<size_t>(steps)+1;
        if (rows>1 && std::fma(static_cast<double>(rows-1),s.dt,first)>last) --rows;
        if (rows>1 && first+s.dt<=first) throw FieldError("dt below time resolution");
        pressure.resize(rows*s.names.size()*s.terms.size());
        observations.resize(rows);
        for (size_t j=0;j<rows;++j) observations[j]=std::fma(static_cast<double>(j),s.dt,first);
    });
    for (size_t i=0;i<pieces.size();++i) {
        world.local([&] {
            std::fill(pressure.begin(),pressure.end(),0.);
            pieces[i].integrate(s,observations,device,pressure);
        });
        reduce_table(world,pressure);
        world.local([&] {
            if (!world.rank) for (size_t t=0;t<s.terms.size();++t)
                write_table(s,s.surfaces[i],s.terms[t],pressure.data()+t*observations.size()*s.names.size(),observations);
        });
    }
}
}
}
}

// Точка входа CPU, CUDA и MPI. Только ведущий процесс печатает ошибку расчёта.
int main(int argc,char** argv) {
    try {
        aero::Processes world(argc,argv);
        try {
            if (argc!=2) throw std::invalid_argument("Usage: fwh INPUT.txt");
            aero::fwh::run(world,argv[1]);
            return 0;
        } catch (const std::exception& e) {
            if (!world.rank) std::cerr<<"fwh: "<<e.what()<<'\n';
            return 1;
        }
    } catch (const std::exception& e) {
        std::cerr<<"fwh: "<<e.what()<<'\n';
        return 1;
    }
}
