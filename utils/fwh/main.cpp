#include "piece.h"
#include "progress.h"
#include "../../source/parallel/backend.h"
#include "scratch.h"
#include "table_writer.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../../source/aero/rank_gpu.h"
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include <iomanip>
#include <iostream>
#include <limits>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace aero {
namespace fwh {
// Возвращает ширину терминала в столбцах для форматирования отчёта.
size_t terminal_columns() {
#ifdef _WIN32
    CONSOLE_SCREEN_BUFFER_INFO info{};
    const HANDLE out=GetStdHandle(STD_OUTPUT_HANDLE);
    if (GetConsoleScreenBufferInfo(out,&info))
        return static_cast<size_t>(info.srWindow.Right-info.srWindow.Left+1);
    // MSYS2 и Git Bash могут подключать псевдотерминал через именованный канал.
    if (GetFileType(out)!=FILE_TYPE_PIPE) return 0;
    alignas(FILE_NAME_INFO) char data[2048];
    auto* name=reinterpret_cast<FILE_NAME_INFO*>(data);
    if (GetFileInformationByHandleEx(out,FileNameInfo,name,sizeof(data))) {
        const std::wstring path(name->FileName,name->FileNameLength/sizeof(wchar_t));
        if (path.find(L"-pty")!=std::wstring::npos &&
            (path.find(L"msys-")!=std::wstring::npos || path.find(L"cygwin-")!=std::wstring::npos)) return 80;
    }
    return 0;
#else
    if (!isatty(STDOUT_FILENO)) return 0;
    winsize size{};
    return ioctl(STDOUT_FILENO,TIOCGWINSZ,&size)==0 && size.ws_col ? size.ws_col : 80;
#endif
}

namespace {
// Печатает три компоненты координатного вектора.
void print_vector(const Coordinate& v) {
    std::cout<<"("<<v[0]<<", "<<v[1]<<", "<<v[2]<<")";
}

// Выводит фактические параметры интегрирования, число процессов и выбранное устройство.
void print_settings(const Settings& s,int ranks,int device) {
    std::cout<<std::setprecision(15)<<"Input [fwh]\n";
    for (const auto& option:s.options) std::cout<<"  "<<option<<'\n';
    std::cout<<"Effective settings\n  FW-H "<<(s.cuda ? gpu_backend_label : "CPU")<<", MPI ranks = "<<ranks;
#ifdef _OPENMP
    std::cout<<", OpenMP max threads = "<<omp_get_max_threads();
#endif
    if (device>=0) std::cout<<", rank 0 device = "<<device;
    std::cout<<"\n  c0 = "<<s.medium.sound<<", Mach vector = ";
    print_vector(s.medium.mach);
    std::cout<<", wind = ";
    print_vector(s.medium.wind);
    std::cout<<"\n  dt = "<<s.dt<<", terms =";
    for (const auto term:s.terms)
        std::cout<<" "<<(term==Term::Total ? "total" : term==Term::Far ? "1/r" : "1/r2");
    std::cout<<"\n  surfaces = "<<s.surfaces.size()<<", microphones = "<<s.names.size()<<"\n";
    for (size_t i=0;i<s.names.size();++i) {
        std::cout<<"    "<<s.names[i]<<" = ";
        print_vector(s.microphones[i]);
        std::cout<<'\n';
    }
    std::cout<<std::flush;
}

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
}

// Выполняет все куски на одной сетке наблюдения, согласуя ошибки до каждого обмена.
void run(const Processes& world,const std::string& path,const std::string& scratch_dir) {
    Settings s;
    if (!world.rank) std::cout<<"Reading settings: "<<path<<std::endl;
    world.local([&] { s=read_settings(path); });
#ifdef _OPENMP
    if (s.threads) omp_set_num_threads(s.threads);
#else
    if (s.threads>1) throw FieldError("omp_ntr > 1 requires an OpenMP build");
#endif
    int device=-1;
    if (s.cuda) {
#ifdef AERO_WITH_KOKKOS_GPU
        device=select_rank_gpu(world,s.devices);
#else
        throw FieldError("GPU backend requires a CUDA or HIP build");
#endif
    }
    if (!world.rank) print_settings(s,world.size,device);
    Scratch scratch;
    if (!scratch_dir.empty()) scratch.prepare(s,world,scratch_dir);
    std::vector<Piece> pieces;
    double first=-std::numeric_limits<double>::infinity(),last=std::numeric_limits<double>::infinity();
    size_t total_points=0;
    world.local([&] {
        pieces.reserve(s.surfaces.size());
        for (const auto& config:s.surfaces) {
            if (!world.rank) {
                std::cout<<"[Read "<<pieces.size()+1<<"/"<<s.surfaces.size()<<"] "<<config.label;
                if (config.normals=="inside") {
                    std::cout<<"  inside = ";
                    print_vector(config.inside);
                }
                std::cout<<std::endl;
            }
            pieces.emplace_back(config,world,s);
            total_points+=pieces.back().local_points()*config.sources.size();
            const auto& ref=pieces.back().reference();
            const auto& initial=pieces.front().reference();
            if (ref.rho!=initial.rho || ref.p!=initial.p || ref.perturbations!=initial.perturbations)
                throw FieldError(config.label+": incompatible reference states across surfaces");
            pieces.back().restrict_times(s,first,last);
        }
    });
    first=world.reduce_double(first,true);
    last=world.minimum(last);
    if (!world.rank) std::cout<<"Common observer window (auto): ["<<first<<", "<<last<<"]"<<std::endl;
    first=std::max(first,s.tmin);
    last=std::min(last,s.tmax);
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
    size_t passes=0,pass=0;
    for (const auto& surface:s.surfaces) passes+=surface.sources.size();
    if (!world.rank) {
        std::cout<<"Output grid: ["<<observations.front()<<", "<<observations.back()<<"], dt = "<<s.dt
                 <<", samples = "<<observations.size()<<", tables = "<<passes*s.terms.size()
                 <<"\nIntegration progress by completed points"<<(world.size>1 ? " on MPI rank 0" : "")<<std::endl;
    }
    Progress progress(!world.rank,total_points);
    for (size_t i=0;i<pieces.size();++i) for (const auto& source:s.surfaces[i].sources) {
        auto table=s.surfaces[i];
        if (!source.empty()) table.label+="_"+source;
        world.local([&] {
            progress.begin(++pass,passes,table.label,pieces[i].local_points());
            std::fill(pressure.begin(),pressure.end(),0.);
            pieces[i].integrate(s,observations,device,pressure,progress,world,source);
        });
        reduce_table(world,pressure);
        world.local([&] {
            if (!world.rank) for (size_t t=0;t<s.terms.size();++t) {
                progress.writing(table_name(table,s.terms[t]));
                write_table(s,table,s.terms[t],pressure.data()+t*observations.size()*s.names.size(),observations);
            }
            progress.finish();
        });
    }
    if (!scratch_dir.empty()) world.local([&]{pieces.clear();});
    if (!world.rank) std::cout<<"FW-H complete: "<<passes*s.terms.size()<<" tables saved."<<std::endl;
}
}
}
}

// Точка входа CPU, GPU и MPI. Только ведущий процесс печатает ошибку расчёта.
int main(int argc,char** argv) {
    try {
        aero::Processes world(argc,argv);
        try {
            if (argc!=2 && !(argc==4 && std::string(argv[2])=="--scratch" && *argv[3]))
                throw std::invalid_argument("Usage: fwh INPUT.txt [--scratch DIR]");
            aero::fwh::run(world,argv[1],argc==4 ? argv[3] : "");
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
