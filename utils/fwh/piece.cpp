#include "piece.h"
#include "../../source/io/submesh.h"
#include "../../source/parallel/parallel_for.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../../source/parallel/device_arrays.h"
#endif
#include <numeric>

namespace aero {
namespace fwh {
namespace {
// Проверяет произведение размеров перед выделением буфера.
size_t product(size_t a,size_t b) {
    if (b && a>std::numeric_limits<size_t>::max()/b) throw FieldError("FW-H array size overflow");
    return a*b;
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

Piece::Segment::Segment(const std::string& filename,const FieldSnapshot& geometry):path(filename) {
    FieldReadLimits limits;
    // Выборочное чтение не выделяет полный кадр. Строковые ограничения заголовка сохраняются.
    limits.max_payload_bytes=limits.max_decoded_bytes=std::numeric_limits<std::int64_t>::max();
    file.reset(new FieldHistoryReader(path,limits));
    const auto& metadata=file->metadata();
    if (metadata.counts!=geometry.counts || metadata.dimension!=geometry.dimension || metadata.mesh_sha256!=geometry.mesh_sha256)
        throw FieldError(path+": surface mesh SHA-256 or counts mismatch");
    if (!file->frames()) throw FieldError(path+": no complete frames in history");
    first=file->stamp(0);
}

void Piece::Segment::append_knots(std::vector<Knot>& knots,double cutoff) {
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
    }
    // После сбоя конец старого файла может быть оборван. Его безопасно пропустить,
    // когда до него уже встретился полный кадр, замещённый следующим файлом.
    if (frames==file->frames() && file->incomplete_tail())
        throw FieldError(path+": unfinished history tail");
}

Piece::Piece(const Surface& config,const Processes& world,const Settings& settings) {
    const bool mapped=config.mesh.size()>=8 && config.mesh.substr(config.mesh.size()-8)==".submesh";
    Mesh mesh=mapped ? Submesh::read(config.mesh).mesh : Mesh::read(config.mesh);
    if (mesh.view().dimension!=2) throw FieldError(config.label+": FW-H requires a surface in three dimensions");
    const FieldSnapshot geometry(mesh);
    // Каждый recover заменяет весь хвост с момента своего первого кадра. Если он
    // начался раньше нескольких уже перечисленных продолжений, они выпадают целиком.
    for (const auto& path:config.history) {
        Segment segment(path,geometry);
        while (!segments_.empty() && segments_.back().first.second>=segment.first.second)
            segments_.pop_back();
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
        segment.append_knots(knots_,cutoff);
    }
    if (knots_.size()<3) throw FieldError(config.label+": at least three history samples are required");
    for (size_t i=0;i+2<knots_.size();++i) {
        auto& k=knots_[i];
        k.inv01=1./(knots_[i+1].time-k.time);
        k.inv12=1./(knots_[i+2].time-knots_[i+1].time);
        k.inv02=1./(knots_[i+2].time-k.time);
    }
    const size_t count=geometry.entity_count(location), ranks=static_cast<size_t>(world.size);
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

std::vector<Source> Piece::read_sources(const Medium& medium,size_t offset,size_t count) {
    std::vector<Source> samples(product(count,knots_.size()));
    std::vector<double> raw(product(5,count));
    size_t index=0;
    for (auto& segment:segments_) for (size_t j=0;j<segment.frames;++j,++index) {
        const auto& ref=segment.file->reference();
        const auto width=segment.columns.size();
        for (size_t c=0;c<width;++c) segment.file->read_range(j,segment.columns[c],begin_+offset,count,raw.data()+c*count);
        for (size_t i=0;i<count;++i) {
            for (size_t c=0;c<width;++c) if (!std::isfinite(raw[c*count+i])) throw FieldError("Nonfinite surface field");
            const auto& area=points_[offset+i].area;
            auto& out=samples[index*count+i];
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
    return samples;
}

void Piece::integrate(const Settings& s,const std::vector<double>& observations,int device,std::vector<double>& pressure) {
    const size_t m=s.microphones.size();
    // История большого куска читается пространственными блоками. На процесс
    // одновременно нужен один блок источников и геометрии, независимо от площади поверхности.
    const size_t budget=64*1024*1024;
    const size_t width=sizeof(Source)*knots_.size()+sizeof(Ray)*m+5*sizeof(double);
    const size_t block=std::max<size_t>(1,budget/width);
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
#else
    (void)device;
#endif
    for (size_t offset=0;offset<points_.size();offset+=block) {
        const size_t count=std::min(block,points_.size()-offset);
        const auto samples=read_sources(s.medium,offset,count);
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
            for (size_t t=0;t<s.terms.size();++t) {
                integral.term=s.terms[t];
                device_work::check(aero_fwh_integrate(device,integral,rows,gpu_pressure+t*rows));
            }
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
    }
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_pressure) gpu::checked(gpu::copy(pressure.data(),gpu_pressure,pressure.size()*sizeof(double),gpu::Copy::ToHost));
#endif
}
}
}
