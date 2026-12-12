#include "piece.h"
#include "progress.h"
#include "../../source/io/submesh.h"
#include "../../source/parallel/parallel_for.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../../source/parallel/device_arrays.h"
#ifndef AERO_WITH_HIP
#include <cuda_runtime_api.h>
#endif
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sstream>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include <atomic>
#include <chrono>
#include <exception>
#include <fstream>
#include <future>
#include <mutex>
#include <numeric>

namespace aero {
namespace fwh {
namespace {
// Проверяет произведение размеров перед выделением буфера.
size_t product(size_t a,size_t b) {
    if (b && a>std::numeric_limits<size_t>::max()/b) throw FieldError("FW-H array size overflow");
    return a*b;
}

// Одновременно с копией на GPU блок остаётся в оперативной памяти процесса.
size_t available_ram() {
#ifdef _WIN32
    MEMORYSTATUSEX info{};
    info.dwLength=sizeof(info);
    if (GlobalMemoryStatusEx(&info)) return static_cast<size_t>(info.ullAvailPhys);
#elif defined(__linux__)
    std::ifstream mem("/proc/meminfo");
    std::string line;
    while (std::getline(mem,line)) {
        if (line.compare(0,13,"MemAvailable:")!=0) continue;
        size_t kib=0;
        if (std::istringstream(line.substr(13))>>kib) return product(kib,1024);
    }
#endif
    return 0;
}

// Размер выбирается после загрузки на карту таблицы давления и временных сеток.
size_t block_points(const Settings& s,const Processes& world,int device,size_t width,size_t points,
                    size_t workers,Progress& progress,size_t& cache_budget) {
    const size_t mib=1024*1024;
    const size_t target=s.block_mib ? s.block_mib : (device>=0 ? 4096 : 64);
    size_t budget=product(target,mib);
    const size_t ram=available_ram();
    const size_t host_limit=ram/2/static_cast<size_t>(world.size);
    if (ram) budget=std::min(budget,host_limit);
    else if (!s.block_mib) budget=std::min(budget,64*mib);
    size_t free_gpu=0;
#if defined(AERO_WITH_KOKKOS_GPU) && !defined(AERO_WITH_HIP)
    if (device>=0) {
        size_t total=0;
        auto error=cudaSetDevice(device);
        if (error==cudaSuccess) error=cudaMemGetInfo(&free_gpu,&total);
        if (error!=cudaSuccess)
            throw FieldError(std::string("Cannot query free CUDA memory: ")+cudaGetErrorString(error));
        budget=std::min(budget,free_gpu/2);
    }
#endif
    if (!points) return 1;
    const size_t block=std::min(points,std::max<size_t>(1,budget/width));
    // В оперативной памяти остаётся не меньше половины доступного объёма.
    // Кэш не меняет размер блока интеграла и порядок суммирования.
    if (host_limit>budget && block<points)
        cache_budget=std::min(host_limit-budget,product(4,std::min(budget,4096*mib)));
    const size_t blocks=1+(points-1)/block;
    if (!world.rank) {
        std::ostringstream plan;
        if (device>=0 && blocks>1) plan<<"CUDA pipeline, ";
        plan<<blocks<<(blocks==1 ? " block" : " blocks")<<", "<<block<<" points/block, "
            <<budget/mib<<" MiB, "<<workers<<" readers";
        if (device>=0) plan<<", free GPU "<<free_gpu/mib<<" MiB";
        if (ram) plan<<", RAM "<<ram/mib<<" MiB";
        if (width>budget) plan<<" (one point exceeds budget)";
        progress.plan(plan.str());
    }
    return block;
}

// Непересекающиеся компоненты ячеек объединяются по общему ребру.
class Components {
    std::vector<MeshIndex> parent_; // Корень компоненты для каждой ячейки.
public:
    // Изначально каждая ячейка образует свою компоненту.
    explicit Components(MeshIndex n):parent_(n) { std::iota(parent_.begin(),parent_.end(),MeshIndex(0)); }
    // Сжимает цепочку до представителя связной компоненты.
    MeshIndex root(MeshIndex i) {
        while (parent_[i]!=i) { parent_[i]=parent_[parent_[i]]; i=parent_[i]; }
        return i;
    }
    // Объединяет инцидентные ребру ячейки.
    void join(MeshIndex i,MeshIndex j) { parent_[root(i)]=root(j); }
};

// Для замкнутой компоненты знак даёт ориентированный объём. На открытом куске
// точка должна однозначно задавать внутреннюю сторону. Разворот всегда целиком по компоненте.
std::vector<int> orientations(MeshView mesh,const Surface& config) {
    std::vector<int> sign(mesh.cell_count,config.normals=="flip" ? -1 : 1);
    if (config.normals!="inside") return sign;
    Components connected(mesh.cell_count);
    const auto none=mesh.cell_count;
    std::vector<MeshIndex> owner(mesh.face_count,none);
    for (MeshIndex i=0;i<mesh.cell_count;++i) {
        const auto cell=mesh.cell(i);
        for (auto edge:cell.face_ids()) {
            if (owner[edge]==none) owner[edge]=i;
            else connected.join(i,owner[edge]);
        }
    }
    // Для каждой компоненты собираем тройной объём и знаки проекций открытых граней.
    struct Side {
        double volume=0.;                  // Сумма A·(y-inside).
        bool open=false;                   // Есть граничное ребро.
        bool positive=false,negative=false;// Есть значимые отклонения по обе стороны.
    };
    std::vector<Side> sides(mesh.cell_count);
    for (MeshIndex i=0;i<mesh.boundary_face_count;++i) sides[connected.root(owner[mesh.boundary_faces[i]])].open=true;
    for (MeshIndex i=0;i<mesh.cell_count;++i) {
        const auto g=surface_element(mesh,i);
        const auto r=g.center-config.inside;
        const double v=dot3(g.area,r);
        const double tol=64.*std::numeric_limits<double>::epsilon()*coordinate_length(g.area)*coordinate_length(r);
        auto& side=sides[connected.root(i)];
        side.volume+=v;
        side.positive|=v>tol;
        side.negative|=v< -tol;
    }
    for (MeshIndex i=0;i<mesh.cell_count;++i) {
        const auto& side=sides[connected.root(i)];
        if (side.volume==0. || (side.open && side.positive==side.negative))
            throw FieldError(config.label+": ambiguous inside for component; specify normals = mesh or flip");
        sign[i]=side.volume>0. ? 1 : -1;
    }
    return sign;
}

// Квадратура по центрам либо узловая квадратура по треугольникам веера.
// Из трёх равных долей треугольника доля вспомогательного центра распределяется между вершинами.
std::vector<SurfaceElement> quadrature(MeshView mesh,const Surface& config,FieldLocation location,size_t first,size_t end,
                                       std::vector<int>* orientation) {
    const auto sign=orientations(mesh,config);
    std::vector<SurfaceElement> result(end-first);
    if (orientation) orientation->resize(end-first);
    if (location==FieldLocation::Cell) {
        parallel_for(result.size(),[&](size_t j) {
            auto g=surface_element(mesh,first+j);
            g.area=g.area*sign[first+j];
            if (orientation) (*orientation)[j]=sign[first+j];
            result[j]=g;
        });
        return result;
    }
    for (size_t j=first;j<end;++j) result[j-first].center=mesh.coordinate(j);
    // Общие узлы получают суммы векторов площадей соседей в фиксированном порядке.
    nodal_surface_areas(mesh,first,end,[&](MeshIndex i){return sign[i];},[&](size_t node,const Coordinate& weight,int side) {
        result[node].area=result[node].area+weight;
        if (orientation) {
            int& saved=(*orientation)[node];
            if (saved && saved!=side)
                throw FieldError(config.label+": inside gives opposite signs at a shared source node; use CELL or separate the pieces");
            saved=side;
        }
    });
    return result;
}
}

static std::unique_ptr<FieldHistoryReader> open_history(const std::string& path,
        const FieldHistoryReader::IndexProgress& progress={}) {
    FieldReadLimits limits;
    // Выборочное чтение не выделяет полный кадр. Строковые ограничения заголовка сохраняются.
    limits.max_payload_bytes=limits.max_decoded_bytes=std::numeric_limits<std::int64_t>::max();
    return std::unique_ptr<FieldHistoryReader>(new FieldHistoryReader(path,limits,progress));
}

Piece::Segment::Segment(const std::string& filename,const FieldSnapshot& geometry,const Settings& settings,bool report):path(filename) {
    const auto copy=settings.scratch_paths.find(path);
    read_path=copy==settings.scratch_paths.end() ? path : copy->second;
    const auto start=std::chrono::steady_clock::now();
    HistoryProgress progress(report,"Opening",path);
    file=open_history(read_path,[&](std::uint64_t done,std::uint64_t total){progress.update(done,total);});
    slow_index=read_path==path && std::chrono::steady_clock::now()-start>std::chrono::seconds(1);
    const auto& metadata=file->metadata();
    if (metadata.counts!=geometry.counts || metadata.dimension!=geometry.dimension || metadata.mesh_sha256!=geometry.mesh_sha256)
        throw FieldError(path+": surface mesh SHA-256 or counts mismatch");
    if (!file->frames()) throw FieldError(path+": no complete frames in history");
    first=file->stamp(0);
    progress.finish();
}

void Piece::Segment::append_knots(std::vector<Knot>& knots,double cutoff,HistoryProgress& progress) {
    // Первый кадр сохранённого сегмента заведомо раньше cutoff. Его метка уже прочитана.
    auto previous=first;
    knots.push_back({first.second,0.,0.,0.});
    for (frames=1;frames<file->frames();++frames) {
        const auto stamp=file->stamp(frames);
        if (stamp.second<=previous.second || stamp.first<=previous.first)
            throw FieldError(path+": frame time and step must increase within a history file");
        if (stamp.second>=cutoff) break;
        knots.push_back({stamp.second,0.,0.,0.});
        previous=stamp;
        progress.update(frames+1,file->frames());
    }
    // После сбоя конец старого файла может быть оборван. Его безопасно пропустить,
    // когда до него уже встретился полный кадр, замещённый следующим файлом.
    if (frames==file->frames() && file->incomplete_tail())
        throw FieldError(path+": unfinished history tail");
}

Piece::Piece(const Surface& config,const Processes& world,const Settings& settings) {
    const bool mapped=config.mesh.size()>=8 && config.mesh.substr(config.mesh.size()-8)==".submesh";
    if (!world.rank) std::cout<<"  Reading mesh: "<<config.mesh<<std::endl;
    Mesh mesh=mapped ? Submesh::read(config.mesh).mesh : Mesh::read(config.mesh);
    if (mesh.view().dimension!=2) throw FieldError(config.label+": FW-H requires a surface in three dimensions");
    const FieldSnapshot geometry(mesh);
    if (!world.rank) std::cout<<"    cells = "<<mesh.view().cell_count<<", normals = "<<config.normals<<std::endl;
    // Каждый recover заменяет весь хвост с момента своего первого кадра. Если он
    // начался раньше нескольких уже перечисленных продолжений, они выпадают целиком.
    for (const auto& path:config.history) {
        if (!world.rank) std::cout<<"  Opening history: "<<path<<std::endl;
        Segment segment(path,geometry,settings,!world.rank);
        if (!world.rank) {
            std::cout<<"    "<<segment.file->frames()<<" complete frames, first step = "<<segment.first.first
                     <<", t = "<<segment.first.second<<", fields:";
            for (const auto& field:segment.file->metadata().fields) std::cout<<" "<<field.name;
            std::cout<<std::endl;
        }
        while (!segments_.empty() && segments_.back().first.second>=segment.first.second) {
            if (!world.rank) std::cout<<"    Superseded by restart: "<<segments_.back().path<<std::endl;
            segments_.pop_back();
        }
        segments_.push_back(std::move(segment));
    }
    const auto location=segments_.front().file->metadata().fields.front().location;
    bool compact=false;
    for (size_t i=0;i<segments_.size();++i) {
        auto& segment=segments_[i];
        const auto& path=segment.path;
        const auto& metadata=segment.file->metadata();
        const auto& ref=segment.file->reference();
        if (metadata.fields.front().location!=location || ref.rho!=reference().rho ||
            ref.p!=reference().p || ref.perturbations!=reference().perturbations) throw FieldError(path+": incompatible history segments");
        compact=compact || ref.kind!=HistoryKind::Primitive;
        if (ref.kind==HistoryKind::FixedNear &&
            (settings.terms.size()!=1 || settings.terms.front()!=Term::Near))
            throw FieldError(path+": only terms = 1/r2 is available (mass source absent)");
        if (fixed_wind(ref.kind)) {
            const double tolerance=1.e-12*std::max(coordinate_length(ref.wind),coordinate_length(settings.medium.wind));
            if (coordinate_length(ref.wind-settings.medium.wind)>tolerance)
                throw FieldError(path+": fwh.txt wind differs from the recorded source wind");
        }
        for (size_t c=0;c<source_columns(ref.kind);++c) {
            const char* name=source_name(ref.kind,c);
            const auto it=std::find_if(metadata.fields.begin(),metadata.fields.end(),[&](const Field& f){return f.name==name;});
            if (it==metadata.fields.end()) throw FieldError(path+": missing field "+name);
            segment.columns.push_back(static_cast<size_t>(it-metadata.fields.begin()));
        }
        const double cutoff=i+1<segments_.size() ? segments_[i+1].first.second : std::numeric_limits<double>::infinity();
        if (!world.rank) std::cout<<"  Indexing: "<<path<<std::endl;
        HistoryProgress progress(!world.rank,"Indexing",path);
        segment.append_knots(knots_,cutoff,progress);
        progress.finish();
        if (!world.rank) std::cout<<"    Using "<<segment.frames<<"/"<<segment.file->frames()
                                 <<" frames, t = ["<<segment.first.second<<", "<<knots_.back().time<<"]"<<std::endl;
    }
    if (knots_.size()<3) throw FieldError(config.label+": at least three history samples are required");
    for (size_t i=0;i+2<knots_.size();++i) {
        auto& k=knots_[i];
        k.inv01=1./(knots_[i+1].time-k.time);
        k.inv12=1./(knots_[i+2].time-knots_[i+1].time);
        k.inv02=1./(knots_[i+2].time-k.time);
    }
    const size_t count=geometry.entity_count(location), ranks=static_cast<size_t>(world.size);
    if (!world.rank) std::cout<<"  Detected: "<<(location==FieldLocation::Cell ? "CELL" : "NODE")
                             <<", points = "<<count<<", frames = "<<knots_.size()
                             <<", rho_inf = "<<reference().rho<<", p_inf = "<<reference().p<<std::endl;
    const size_t rank=static_cast<size_t>(world.rank);
    const auto boundary=[&](size_t r){return (count/ranks)*r+std::min(count%ranks,r);};
    begin_=boundary(rank);
    points_=quadrature(mesh.view(),config,location,begin_,boundary(rank+1),compact ? &orientation_ : nullptr);
}

void Piece::restrict_times(const Settings& settings,double& first,double& last) const {
    for (const auto& mic:settings.microphones) for (const auto& point:points_) {
        const double delay=propagation(settings.medium,mic-point.center).delay;
        first=std::max(first,knots_.front().time+delay);
        last=std::min(last,knots_.back().time+delay);
    }
}

size_t Piece::prepare_cache(size_t budget,size_t block,size_t workers) {
    // В AEROFH03/04 один сжатый блок содержит до 32768 строк одного поля.
    // Делители этой длины не пересекают лишних границ при частичном кэшировании.
    const size_t chunk=32768;
    if (!budget || block>=chunk) return 0;
    const size_t scratch=product(workers,sizeof(double)); // буфер декодирования на поток
    if (budget<=scratch) return 0;
    size_t bytes=scratch;
    for (const auto& segment:segments_) if (segment.file->compressed()) {
        const auto precision=segment.file->metadata().fields.front().precision;
        const size_t stride=product(segment.columns.size(),precision==FieldPrecision::Float32 ? sizeof(float) : sizeof(double));
        if (segment.frames>(budget-bytes)/stride) return 0;
        bytes+=segment.frames*stride;
    }
    if (bytes==scratch) return 0;
    size_t width=chunk;
    while (width && std::min(width,points_.size())>budget/bytes) width/=2;
    if (width<=block) return 0;
    width=std::min(width,points_.size());
    try {
        for (auto& segment:segments_) if (segment.file->compressed())
            segment.cache.allocate(width,segment.frames,segment.columns.size(),
                                   segment.file->metadata().fields.front().precision==FieldPrecision::Float32);
    } catch (const std::bad_alloc&) {
        for (auto& segment:segments_) segment.cache=HistoryCache{};
        return 0;
    }
    return width*bytes;
}

void Piece::read_frame(FieldHistoryReader& file,const Segment& segment,size_t frame,const Medium& medium,
                       size_t offset,size_t count,double* raw,Source* output) const {
    const auto& ref=file.reference();
    const auto width=segment.columns.size();
    for (size_t c=0;c<width;++c)
        segment.cache.read(file,frame,segment.columns[c],c,begin_,begin_+points_.size(),begin_+offset,count,
                           raw+c*count,raw+width*count);
    for (size_t i=0;i<count;++i) {
        for (size_t c=0;c<width;++c) if (!std::isfinite(raw[c*count+i])) throw FieldError("Nonfinite surface field");
        const auto& area=points_[offset+i].area;
        auto& out=output[i];
        if (ref.kind==HistoryKind::Primitive) {
            const Coordinate v={{raw[count+i],raw[2*count+i],raw[3*count+i]}};
            out=sources(raw[i],v,raw[4*count+i],area,medium.wind,ref.rho,ref.p,ref.perturbations);
        } else {
            const int sign=orientation_[offset+i];
            out.q=width==4 ? sign*raw[i] : 0.;
            for (size_t d=0;d<3;++d) out.b[d]=sign*raw[(width-3+d)*count+i];
            if (ref.kind==HistoryKind::Flux) out=from_flux(out,area,medium.wind,ref.rho);
        }
    }
}

// На медленном диске одновременные переходы между десятками диапазонов кадров
// дороги. При достаточном объёме памяти подводим данные в файловый кэш ОС
// последовательным проходом. Проверку формата и целостности выполняет штатный читатель.
static void warm_history(const std::string& path,Progress& progress) {
    std::ifstream input(path,std::ios::binary|std::ios::ate);
    const auto length=input.tellg();
    if (length<=0 || static_cast<size_t>(length)>available_ram()/2) return;
    input.seekg(0);
    std::vector<char> buffer(1024*1024);
    size_t done=0;
    while (input) {
        input.read(buffer.data(),buffer.size());
        done+=static_cast<size_t>(input.gcount());
        if (done%(16*buffer.size())==0) progress.scanning(path,done,static_cast<size_t>(length));
    }
}

void Piece::read_sources(const Medium& medium,size_t offset,size_t count,Progress& progress,std::vector<Source>& samples) {
    samples.resize(product(count,knots_.size()));
    size_t base=0,number=0;
    for (auto& segment:segments_) {
        ++number;
        if (!offset && segment.slow_index) warm_history(segment.path,progress);
        progress.reading(offset,number,segments_.size(),segment.path,0,segment.frames);
        const int threads=static_cast<int>(segment.readers.size()+1);
        const auto& mesh_hash=segment.file->metadata().mesh_sha256;
        size_t done=0;
        std::mutex reporting;
        std::atomic<bool> failed{false};
        std::exception_ptr error;
        // У каждого потока свой файловый курсор, декодер и непрерывный диапазон кадров.
        // Адрес источника определяется номером кадра и не зависит от порядка чтения.
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(static,1) if(threads>1)
#endif
        for (int lane=0;lane<threads;++lane) {
            try {
                auto& reader=lane ? segment.readers[lane-1] : segment.file;
                if (!reader) {
                    reader=open_history(segment.read_path);
                    if (reader->frames()<segment.frames || reader->stamp(0)!=segment.first ||
                        reader->metadata().mesh_sha256!=mesh_hash)
                        throw FieldError(segment.path+": history changed after indexing");
                }
                std::vector<double> raw(product(segment.columns.size(),count)+segment.cache.width());
                const size_t first=segment.frames*lane/threads;
                const size_t end=segment.frames*(lane+1)/threads;
                for (size_t j=first;j<end && !failed.load(std::memory_order_relaxed);) {
                    const size_t batch=std::min<size_t>(32,end-j);
                    for (size_t k=0;k<batch;++k,++j)
                        read_frame(*reader,segment,j,medium,offset,count,raw.data(),samples.data()+(base+j)*count);
                    // Суммируем завершённые кадры даже после окончания работы первого потока.
                    std::lock_guard<std::mutex> lock(reporting);
                    done+=batch;
                    progress.reading(offset,number,segments_.size(),segment.path,done,segment.frames);
                }
            } catch (...) {
                if (!failed.exchange(true)) error=std::current_exception();
            }
        }
        if (error) std::rethrow_exception(error);
        base+=segment.frames;
    }
}

void Piece::integrate(const Settings& s,const std::vector<double>& observations,int device,std::vector<double>& pressure,
                      Progress& progress,const Processes& world) {
    const size_t m=s.microphones.size();
    // История большого куска читается пространственными блоками. На процесс
    // одновременно нужен один блок источников и геометрии, независимо от площади поверхности.
    size_t threads=1;
#ifdef _OPENMP
    threads=static_cast<size_t>(omp_get_max_threads());
#endif
    size_t workers=1;
    for (auto& segment:segments_) {
        const size_t n=std::min(threads,segment.frames);
        segment.slow_index=segment.slow_index && world.size==1 && n>1 &&
                           segment.file->compressed() && segment.frames==segment.file->frames();
        segment.readers.resize(n-1);
        workers=std::max(workers,n);
    }
    // Временные буферы потоков освобождаются до построения лучей.
    const size_t width=sizeof(Source)*knots_.size()+std::max(sizeof(Ray)*m+5*sizeof(double),workers*5*sizeof(double));
    const auto inv_step=static_cast<double>(knots_.size()-1)/(knots_.back().time-knots_.front().time);
    const double* times=observations.data();
#ifdef AERO_WITH_KOKKOS_GPU
    gpu::DeviceArrays permanent;
    permanent.device=device;
    double* gpu_pressure=nullptr;
    const Knot* gpu_knots=nullptr;
    if (device>=0 && !points_.empty()) {
        gpu_pressure=permanent.upload(pressure);
        gpu_knots=permanent.upload(knots_);
        times=permanent.upload(observations);
    }
#endif
    size_t cache_budget=0;
    const size_t block=block_points(s,world,device,width,points_.size(),workers,progress,cache_budget);
    const size_t cached=prepare_cache(cache_budget,block,workers);
    if (cached) progress.cache(cached);
    using Clock=std::chrono::steady_clock;
    const bool pipeline=device>=0 && points_.size()>block;
    double read_seconds=0.,wait_seconds=0.;
    std::vector<Source> samples;
    const auto read=[&](size_t offset,size_t count) {
        const auto start=Clock::now();
        read_sources(s.medium,offset,count,progress,samples);
        read_seconds+=std::chrono::duration<double>(Clock::now()-start).count();
    };
    // get() переносит ошибки чтения в основной поток. При исключении на GPU
    // деструктор future дожидается чтения до уничтожения захваченных объектов.
    std::future<void> pending;
    for (size_t offset=0;offset<points_.size();offset+=block) {
        const size_t count=std::min(block,points_.size()-offset);
        const auto start=Clock::now();
        if (pending.valid()) pending.get();
        else read(offset,count);
        wait_seconds+=std::chrono::duration<double>(Clock::now()-start).count();
        progress.integrating(offset,count);
        std::vector<Ray> rays(product(count,m));
        parallel_for(rays.size(),[&](size_t j) {
            rays[j]=propagation(s.medium,s.microphones[j/count]-points_[offset+j%count].center);
        });
        const size_t rows=observations.size()*m;
        Integral integral{samples.data(),rays.data(),knots_.data(),knots_.size(),count,m,times,inv_step,Term::Total};
#ifdef AERO_WITH_KOKKOS_GPU
        if (device>=0) {
            gpu::DeviceArrays tile;
            tile.device=device;
            integral.source=tile.upload(samples);
            integral.rays=tile.upload(rays);
            integral.knots=gpu_knots;
#ifndef AERO_WITH_HIP
            const size_t next=offset+count;
            if (next<points_.size()) {
                // После завершения копирования CUDA читает только данные tile.
                // Освобождаем лучи и повторно используем samples на CPU.
                const auto error=cudaDeviceSynchronize();
                if (error!=cudaSuccess)
                    throw FieldError(std::string("FW-H upload: ")+cudaGetErrorString(error));
                std::vector<Ray>().swap(rays);
                pending=std::async(std::launch::async,read,next,std::min(block,points_.size()-next));
            }
#endif
            for (size_t t=0;t<s.terms.size();++t) {
                integral.term=s.terms[t];
                device_work::check(aero_fwh_integrate(device,integral,rows,gpu_pressure+t*rows));
            }
            progress.integrated(offset+count);
            continue;
        }
#endif
        parallel_for(pressure.size(),[&](size_t entry) {
            auto selected=integral;
            selected.term=s.terms[entry/rows];
            const auto row=entry%rows;
            double sum=0.;
            for (size_t i=0;i<count;++i) sum+=selected.contribution(row,i);
            pressure[entry]+=sum;
        },1);
        progress.integrated(offset+count);
    }
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_pressure) gpu::checked(gpu::copy(pressure.data(),gpu_pressure,pressure.size()*sizeof(double),gpu::Copy::ToHost));
#endif
    for (auto& segment:segments_) {
        segment.readers.clear();
        segment.cache=HistoryCache{};
    }
    progress.timing(read_seconds,wait_seconds,pipeline);
}
}
}
