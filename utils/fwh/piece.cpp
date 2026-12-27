#include "piece.h"
#include "../../source/mesh/disjoint_set.h"
#include "progress.h"
#include "../../source/io/submesh.h"
#include "../../source/parallel/parallel_for.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../../source/parallel/device_arrays.h"
#endif
#include "../../source/parallel/backend.h"
#include "../../source/parallel/host_memory.h"
#include <sstream>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <atomic>
#include <cstring>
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
    const auto available=host_memory::query().available;
    return available==host_memory::missing ? 0 : static_cast<size_t>(available);
}

// Ограничивает размер рабочего блока с учётом доступной оперативной и видеопамяти.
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
#ifdef AERO_WITH_KOKKOS_GPU
    if (device>=0) {
        size_t total=0;
        gpu::checked(gpu::select(device),"FW-H select device: ");
        // Сохраняем исходную разбивку на блоки и порядок суммирования по данным драйвера.
        gpu::checked(gpu::driver_memory_info(&free_gpu,&total),"Cannot query free GPU memory: ");
        budget=std::min(budget,free_gpu/2);
    }
#endif
    if (!points) return 1;
    size_t block=std::min(points,std::max<size_t>(1,budget/width));
    // У промежуточного блока не оставляем неполную группу со своим буфером сумм.
    if (block<points && block>=group_size) block-=block%group_size;
    // В оперативной памяти остаётся не меньше половины доступного объёма.
    // Кэш не меняет размер блока интеграла и порядок суммирования.
    if (host_limit>budget && block<points)
        cache_budget=std::min(host_limit-budget,product(4,std::min(budget,4096*mib)));
    const size_t blocks=1+(points-1)/block;
    if (!world.rank) {
        std::ostringstream plan;
        if (device>=0 && blocks>1) plan<<gpu_backend_label<<" pipeline, ";
        plan<<blocks<<(blocks==1 ? " block" : " blocks")<<", "<<block<<" points/block, "
            <<budget/mib<<" MiB, "<<workers<<" readers";
        if (device>=0) plan<<", free GPU "<<free_gpu/mib<<" MiB";
        if (ram) plan<<", RAM "<<ram/mib<<" MiB";
        if (width>budget) plan<<" (one point exceeds budget)";
        progress.plan(plan.str());
    }
    return block;
}


// Для замкнутой компоненты знак даёт ориентированный объём. На открытом куске
// точка должна однозначно задавать внутреннюю сторону. Разворот всегда целиком по компоненте.
std::vector<int> orientations(MeshView mesh,const Surface& config) {
    std::vector<int> sign(mesh.cell_count,config.normals=="flip" ? -1 : 1);
    if (config.normals!="inside") return sign;
    DisjointSet<MeshIndex> connected(mesh.cell_count);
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

// Открывает многокадровый файл сегмента и проверяет его совместимость с поверхностью.
static std::unique_ptr<FieldHistoryReader> open_history(const std::string& path,
        const FieldHistoryReader::IndexProgress& progress={}) {
    FieldReadLimits limits;
    // Выборочное чтение не выделяет полный кадр. Строковые ограничения заголовка сохраняются.
    limits.max_payload_bytes=limits.max_decoded_bytes=std::numeric_limits<std::int64_t>::max();
    return std::unique_ptr<FieldHistoryReader>(new FieldHistoryReader(path,limits,progress));
}

// Открывает сегмент истории и проверяет его привязку к сетке и составу источников.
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

// Дополняет общую временную сетку узлами данного сегмента истории.
void Piece::Segment::append_times(std::vector<double>& times,const Segment* next,HistoryProgress& progress) {
    const double cutoff=next?next->first.second:std::numeric_limits<double>::infinity();
    // Первый кадр сохранённого сегмента заведомо раньше cutoff. Его метка уже прочитана.
    auto previous=first;
    times.push_back(first.second);
    for (frames=1;frames<file->frames();++frames) {
        const auto stamp=file->stamp(frames);
        if (stamp.second<=previous.second || stamp.first<=previous.first)
            throw FieldError(path+": frame time and step must increase within a history file");
        if (stamp.second>=cutoff) break;
        times.push_back(stamp.second);
        previous=stamp;
        progress.update(frames+1,file->frames());
    }
    // Допускаем оборванный хвост, если продолжение уже перекрыло кадры
    // либо содержит непосредственно следующий физический шаг. При пропуске
    // хотя бы одного шага достоверно восстановить частоту записи нельзя.
    const bool adjacent=next && next->first.first>previous.first && next->first.first-previous.first==1;
    if (frames==file->frames() && file->incomplete_tail() && !adjacent)
        throw FieldError(path+": unfinished history tail");
}

// Подготавливает локальную часть поверхности и согласует последовательность сегментов истории.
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
    if (!config.sources.front().empty() && !wall_history(reference().kind))
        throw FieldError(config.label+": sources requires an fwh_wall history");
    bool compact=false;
    for (size_t i=0;i<segments_.size();++i) {
        auto& segment=segments_[i];
        const auto& path=segment.path;
        const auto& metadata=segment.file->metadata();
        const auto& ref=segment.file->reference();
        if (!(ref.motion==reference().motion) ||
            ((wall_history(ref.kind) || wall_history(reference().kind)) && ref.kind!=reference().kind))
            throw FieldError(path+": incompatible FW-H motion or wall history");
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
        const auto* next=i+1<segments_.size()?&segments_[i+1]:nullptr;
        if (!world.rank) std::cout<<"  Indexing: "<<path<<std::endl;
        HistoryProgress progress(!world.rank,"Indexing",path);
        segment.append_times(times_,next,progress);
        progress.finish();
        if (!world.rank) std::cout<<"    Using "<<segment.frames<<"/"<<segment.file->frames()
                                 <<" frames, t = ["<<segment.first.second<<", "<<times_.back()<<"]"<<std::endl;
    }
    if (times_.size()<4) throw FieldError(config.label+": cubic FW-H requires at least four history samples");
    const auto& motion=reference().motion;
    if (!world.rank) std::cout<<"    Motion: "<<(motion.attached() ? "rotation" : "stationary")
                             <<", omega = "<<motion.omega<<std::endl;
    const size_t count=geometry.entity_count(location), ranks=static_cast<size_t>(world.size);
    if (!world.rank) std::cout<<"  Detected: "<<(location==FieldLocation::Cell ? "CELL" : "NODE")
                             <<", points = "<<count<<", frames = "<<times_.size()
                             <<", rho_inf = "<<reference().rho<<", p_inf = "<<reference().p<<std::endl;
    const size_t rank=static_cast<size_t>(world.rank);
    const auto boundary=[&](size_t r){return (count/ranks)*r+std::min(count%ranks,r);};
    begin_=boundary(rank);
    points_=quadrature(mesh.view(),config,location,begin_,boundary(rank+1),compact ? &orientation_ : nullptr);
}

// Ограничивает интервал наблюдений доступным диапазоном времени источников.
void Piece::restrict_times(const Settings& settings,double& first,double& last) {
    const auto& law=reference().motion;
    const Knot initial{times_.front(),spin(law,times_.front()),{}};
    const Knot final{times_.back(),spin(law,times_.back()),{}};
    const auto& medium=settings.medium;
    const double axial=dot3(medium.wind,law.axis);
    const double transverse=coordinate_length(medium.wind-law.axis*axial);
    const double min_speed=medium.sound-coordinate_length(medium.wind);
    for (const auto& mic:settings.microphones) {
        double low=std::numeric_limits<double>::infinity(),high=0.;
        for (const auto& point:points_) {
            double radius=0.;
            auto start=point.center,finish=point.center;
            if (law.attached()) {
                start=position(law,initial,point.center);
                finish=position(law,final,point.center);
                radius=coordinate_length(cross3(law.axis,point.center-law.center));
                // Дозвуковое движение относительно среды гарантирует единственность
                // времени излучения во всех направлениях в течение полного оборота.
                if (!(std::hypot(axial,transverse+radius*std::abs(law.omega))<medium.sound))
                    throw FieldError("FW-H rotation requires subsonic panel motion relative to the medium");
            }
            const auto ray=propagation(medium,mic-start);
            const auto end=law.attached() ? propagation(medium,mic-finish) : ray;
            if (!std::isfinite(ray.inv_s) || !std::isfinite(end.inv_s) || !std::isfinite(ray.delay+end.delay))
                throw FieldError("Microphone coincides with source or invalid distance");
            first=std::max(first,initial.time+ray.delay);
            last=std::min(last,final.time+end.delay);
            const double margin=law.omega==0. ? 0. : 2.*radius/min_speed;
            low=std::min(low,ray.delay-margin);
            high=std::max(high,ray.delay+margin);
        }
        delays_.emplace_back(std::max(0.,low),high);
    }
}

// Распределяет бюджет в байтах между кэшами сегментов и возвращает занятый объём.
size_t Piece::prepare_cache(size_t budget,size_t block,size_t workers,size_t frames) {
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
        const size_t rows=std::min(frames,segment.frames);
        if (stride>(budget-bytes)/rows) return 0;
        bytes+=rows*stride;
    }
    if (bytes==scratch) return 0;
    size_t width=chunk;
    while (width && std::min(width,points_.size())>budget/bytes) width/=2;
    if (width<=block) return 0;
    width=std::min(width,points_.size());
    try {
        for (auto& segment:segments_) if (segment.file->compressed())
            segment.cache.allocate(width,std::min(frames,segment.frames),segment.columns.size(),
                                   segment.file->metadata().fields.front().precision==FieldPrecision::Float32);
    } catch (const std::bad_alloc&) {
        for (auto& segment:segments_) segment.cache=HistoryCache{};
        return 0;
    }
    return width*bytes;
}

// Читает участок кадра и записывает подготовленные источники в выходной массив.
void Piece::read_frame(FieldHistoryReader& file,const Segment& segment,size_t frame,const Medium& medium,
                       size_t offset,size_t count,const Knot& knot,double* raw,Source* output) const {
    const auto& ref=file.reference();
    const auto width=segment.columns.size();
    for (size_t c=0;c<width;++c)
        segment.cache.read(file,frame,segment.columns[c],c,begin_,begin_+points_.size(),begin_+offset,count,
                           raw+c*count,raw+width*count);
    for (size_t i=0;i<count;++i) {
        for (size_t c=0;c<width;++c) if (!std::isfinite(raw[c*count+i])) throw FieldError("Nonfinite surface field");
        const auto& area=points_[offset+i].area;
        auto& out=output[i];
        if (ref.kind==HistoryKind::WallForce) {
            // Сила стенки в исходных осях уже проинтегрирована по узловой площадке.
            // Здесь меняется только знак при развороте нормалей и затем базис.
            const double sign=thickness_ ? 0. : orientation_[offset+i];
            out={0.,{{sign*raw[i],sign*raw[count+i],sign*raw[2*count+i]}}};
        } else if (ref.kind==HistoryKind::Wall) {
            // Нормаль уже направлена от тела к газу. Непроницаемость задаёт J=0.
            out={0.,thickness_ ? Coordinate{} : area*raw[i]};
        } else if (ref.kind==HistoryKind::Primitive) {
            const Coordinate v={{raw[count+i],raw[2*count+i],raw[3*count+i]}};
            if (ref.motion.attached())
                out=moving_flux(raw[i],v,raw[4*count+i],area,dot3(ref.motion.velocity(points_[offset+i].center),area),ref.p);
            else out=sources(raw[i],v,raw[4*count+i],area,medium.wind,ref.rho,ref.p,ref.perturbations);
        } else {
            const int sign=orientation_[offset+i];
            out.q=width==4 ? sign*raw[i] : 0.;
            for (size_t d=0;d<3;++d) out.b[d]=sign*raw[(width-3+d)*count+i];
        }
        if (ref.motion.attached()) {
            const auto axis=ref.motion.axis;
            out.b=knot.turn.apply(axis,out.b);
            if (ref.kind!=HistoryKind::FixedNear && !loading_) {
                const auto velocity=knot.turn.apply(axis,ref.motion.velocity(points_[offset+i].center));
                out=moving_sources(out,knot.turn.apply(axis,area),velocity,medium.wind,ref.rho);
            }
        } else if (ref.kind==HistoryKind::Flux || (wall_history(ref.kind) && !loading_))
            out=from_flux(out,area,medium.wind,ref.rho);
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

// Загружает временной ряд источников для count точек со смещением offset.
void Piece::read_sources(const Medium& medium,size_t offset,size_t count,Progress& progress,
                         size_t first,size_t end,const Knot* knots,Source* samples) {
    size_t base=0,number=0;
    for (auto& segment:segments_) {
        ++number;
        if (base>=end) break;
        if (base+segment.frames<=first) { base+=segment.frames; continue; }
        const size_t from=std::max(first,base)-base;
        const size_t until=std::min(end-base,segment.frames);
        if (!from && !offset && segment.slow_index) warm_history(segment.path,progress);
        const int threads=static_cast<int>(std::min(until-from,segment.readers.size()+1));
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
                const size_t start=from+(until-from)*lane/threads;
                const size_t stop=from+(until-from)*(lane+1)/threads;
                for (size_t j=start;j<stop && !failed.load(std::memory_order_relaxed);) {
                    const size_t batch=std::min<size_t>(32,stop-j);
                    for (size_t k=0;k<batch;++k,++j)
                        read_frame(*reader,segment,j,medium,offset,count,knots[base+j-first],raw.data(),samples+(base+j-first)*count);
                    // Суммируем завершённые кадры даже после окончания работы первого потока.
                    std::lock_guard<std::mutex> lock(reporting);
                    done+=batch;
                    progress.reading(offset,number,segments_.size(),segment.path,from+done,segment.frames);
                }
            } catch (...) {
                if (!failed.exchange(true)) error=std::current_exception();
            }
        }
        if (error) std::rethrow_exception(error);
        base+=segment.frames;
    }
}

// Наблюдаемые индексы для пакета [a,b]. Ограничиваем поиск заведомыми
// границами задержки, принадлежность конкретной площадке определяет Cursor.
static Span reception(const std::vector<double>& times,double a,double b,std::pair<double,double> delay) {
    const auto first=std::lower_bound(times.begin(),times.end(),a+delay.first);
    const auto end=std::upper_bound(first,times.end(),b+delay.second);
    return {size_t(first-times.begin()),size_t(end-times.begin())};
}

// Владелец группы на CPU последовательно суммирует площадки в своей строке.
// Временами владеет пара (группа, микрофон), поэтому синхронизация внутри прохода не нужна.
template<bool Moving>
static void host_integrate(const Integral& in,size_t width,double* partial,double* pressure) {
    const auto groups=group_count(in.count);
    parallel_for(groups*in.microphones,[&](size_t task) {
        const auto m=task/groups;
        const auto range=in.ranges[m];
        const size_t start=(task%groups)*group_size,stop=std::min(start+group_size,in.count);
        auto* sum=partial+task*width;
        std::fill_n(sum,range.end-range.first,0.);
        for (size_t i=start;i<stop;++i) {
            Cursor<Moving> cursor;
            cursor.start(in,i,m);
            for (size_t j=range.first;j<range.end;++j)
                sum[j-range.first]+=cursor.value(in,in.times[j]);
        }
    },1);
    parallel_for(in.microphones,[&](size_t m) {
        const auto range=in.ranges[m];
        for (size_t j=range.first;j<range.end;++j)
            collect_groups(in,width,partial,pressure,m,j);
    },1);
}

// Сначала перебираем интервалы эмиссии, затем блоки площадок. Соседние пакеты
// перекрываются только по опорным кадрам. Каждым интервалом владеет ровно один пакет.
void Piece::integrate(const Settings& s,const std::vector<double>& observations,int device,std::vector<double>& pressure,
                      Progress& progress,const Processes& world,const std::string& source) {
    thickness_=source=="thickness";
    loading_=source=="loading";
    if (points_.empty()) return;
    const size_t m=s.microphones.size(),rows=product(m,observations.size());
    const size_t intervals=times_.size()-1;
    const size_t step=std::min<size_t>(256,intervals),capacity=std::min(step+3,times_.size());
    std::vector<Knot> knots(capacity);
    const size_t packets=1+(intervals-1)/step;
    size_t threads=1;
#ifdef _OPENMP
    threads=static_cast<size_t>(omp_get_max_threads());
#endif
    size_t workers=1;
    for (auto& segment:segments_) {
        const size_t n=std::min(threads,std::min(segment.frames,capacity));
        segment.slow_index=segment.slow_index && world.size==1 && n>1 &&
                           segment.file->compressed() && segment.frames==segment.file->frames();
        segment.readers.resize(n-1);
        workers=std::max(workers,n);
    }
    // Не резервируем полную историю микрофона для каждой группы. При очень малом dt
    // делим диапазон прихода ещё раз на полосы и запускаем их в той же очереди.
    size_t stride=1;
    for (size_t a=0;a<intervals;a+=step) {
        const size_t b=std::min(a+step,intervals);
        for (const auto& delay:delays_) {
            const auto span=reception(observations,times_[a],times_[b],delay);
            stride=std::max(stride,std::min<size_t>(1024,span.end-span.first));
        }
    }
    const size_t partial_width=product(m,stride);
    const size_t per_point=product(capacity,sizeof(Source))+sizeof(Coordinate)+
        product(workers,5*sizeof(double))+product(partial_width,sizeof(double))/group_size;
    size_t cache_budget=0;
    const size_t block=block_points(s,world,device,per_point,points_.size(),workers,progress,cache_budget);
    const size_t blocks=1+(points_.size()-1)/block;
    const size_t cached=prepare_cache(cache_budget,block,workers,capacity);
    if (cached) progress.cache(cached);
    const size_t scratch=product(group_count(block),partial_width);
    std::vector<double> partial(device<0 ? scratch : 0);
    std::vector<Coordinate> centers(block);
    std::vector<Span> spans(m),ranges(m);
    std::vector<Source> samples(product(block,capacity));
    Integral data{};
    data.motion=reference().motion;
    data.medium=s.medium;
    data.microphones=m;
    data.times=observations.data();
    data.mics=s.microphones.data();
    data.points=centers.data();
    data.ranges=ranges.data();
    data.source=samples.data();
    double* result=pressure.data();
    double* sums=partial.data();
#ifdef AERO_WITH_KOKKOS_GPU
    gpu::DeviceArrays storage;
    storage.device=device;
    Source* gpu_sources=nullptr;
    Coordinate* gpu_centers=nullptr;
    Span* gpu_ranges=nullptr;
    Knot* gpu_knots=nullptr;
    if (device>=0) {
        result=storage.upload(pressure);
        sums=storage.allocate<double>(scratch);
        data.times=storage.upload(observations);
        data.mics=storage.upload(s.microphones);
        data.points=gpu_centers=storage.allocate<Coordinate>(block);
        data.ranges=gpu_ranges=storage.allocate<Span>(m);
        data.source=gpu_sources=storage.allocate<Source>(samples.size());
        data.knots=gpu_knots=storage.allocate<Knot>(capacity);
    }
#endif
    using Clock=std::chrono::steady_clock;
    const size_t jobs=product(packets,blocks);
    const bool pipeline=device>=0 && jobs>1;
    double read_seconds=0.,wait_seconds=0.;
    // Для последнего короткого пакета сохраняем четыре опоры даже на одном интервале.
    const auto left=[&](size_t a) { return std::min(a ? a-1 : 0,times_.size()-4); };
    const auto right=[&](size_t a) { return std::min(a+step+2,times_.size()); };
    // После выгрузки на GPU хостовый массив свободен для опережающего чтения.
    // Если все точки помещаются в один блок, три соседних кадра переносим без чтения.
    const auto read=[&](size_t job) {
        const auto start=Clock::now();
        const size_t a=(job/blocks)*step,offset=(job%blocks)*block;
        const size_t count=std::min(block,points_.size()-offset);
        const size_t lo=left(a);
        // На следующем пространственном блоке пакет тот же. Пока читатель готовит
        // следующий пакет, GPU обращается только к своей копии узлов.
        if (!offset) for (size_t j=lo;j<right(a);++j) {
            Knot& k=knots[j-lo];
            k.time=times_[j];
            if (data.motion.attached()) k.turn=spin(data.motion,k.time);
            else if (j+3<right(a)) k.inverse=spacing(k.time,times_[j+1],times_[j+2],times_[j+3]);
        }
        size_t keep=0;
        if (blocks==1 && a) {
            keep=right(a-step)-lo;
            std::memmove(samples.data(),samples.data()+(lo-left(a-step))*count,keep*count*sizeof(Source));
        }
        read_sources(s.medium,offset,count,progress,lo+keep,right(a),knots.data()+keep,samples.data()+keep*count);
        read_seconds+=std::chrono::duration<double>(Clock::now()-start).count();
    };
    std::future<void> pending;
    for (size_t job=0;job<jobs;++job) {
        const size_t a=(job/blocks)*step,b=std::min(a+step,intervals);
        const size_t offset=(job%blocks)*block;
        const auto start=Clock::now();
        if (pending.valid()) pending.get();
        else read(job);
        wait_seconds+=std::chrono::duration<double>(Clock::now()-start).count();
        data.count=std::min(block,points_.size()-offset);
        data.frames=right(a)-left(a);
        data.begin=a-left(a);
        data.end=b-left(a);
        data.final=b==intervals;
        progress.integrating(offset,data.count);
        if (!offset) {
            for (size_t mi=0;mi<m;++mi)
                spans[mi]=reception(observations,times_[a],times_[b],delays_[mi]);
        }
        if (blocks!=1 || !job) for (size_t i=0;i<data.count;++i) centers[i]=points_[offset+i].center;
#ifdef AERO_WITH_KOKKOS_GPU
        if (device>=0) {
            if (!offset) gpu::checked(gpu::copy(gpu_knots,knots.data(),data.frames*sizeof(Knot),gpu::Copy::ToDevice));
            if (blocks!=1 || !job) gpu::checked(gpu::copy(gpu_centers,centers.data(),data.count*sizeof(Coordinate),gpu::Copy::ToDevice));
            gpu::checked(gpu::copy(gpu_sources,samples.data(),data.frames*data.count*sizeof(Source),gpu::Copy::ToDevice));
            if (job+1<jobs) {
                gpu::checked(gpu::wait_all(),"FW-H upload: ");
                pending=std::async(std::launch::async,read,job+1);
            }
        } else
#endif
            data.knots=knots.data();
        for (size_t shift=0;;shift+=stride) {
            size_t width=0;
            for (size_t mi=0;mi<m;++mi) {
                const auto span=spans[mi];
                const size_t first=std::min(span.first+shift,span.end);
                ranges[mi]={first,std::min(span.end,first+stride)};
                width=std::max(width,ranges[mi].end-first);
            }
            if (!width) break;
#ifdef AERO_WITH_KOKKOS_GPU
            if (device>=0) gpu::checked(gpu::copy(gpu_ranges,ranges.data(),m*sizeof(Span),gpu::Copy::ToDevice));
#endif
            for (size_t t=0;t<s.terms.size();++t) {
                data.term=s.terms[t];
                double* table=result+t*rows;
#ifdef AERO_WITH_KOKKOS_GPU
                if (device>=0) device_work::check(aero_fwh_integrate(device,data,width,sums,table));
                else
#endif
                if (data.motion.attached()) host_integrate<true>(data,width,sums,table);
                else host_integrate<false>(data,width,sums,table);
            }
        }
        progress.integrated((job+1)*points_.size()/jobs);
    }
#ifdef AERO_WITH_KOKKOS_GPU
    if (device>=0) gpu::checked(gpu::copy(pressure.data(),result,pressure.size()*sizeof(double),gpu::Copy::ToHost));
#endif
    for (auto& segment:segments_) {
        segment.readers.clear();
        segment.cache=HistoryCache{};
    }
    progress.timing(read_seconds,wait_seconds,pipeline);
}
}
}
