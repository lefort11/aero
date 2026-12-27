#include "../parallel/mpi_records.h"
#include "partition_output.h"
#include "../io/history/wall_panels.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../parallel/device_work.h"
#endif
#include "../mesh/surface_geometry.h"
#include "../io/settings.h"
#include "../io/visualization/zone_files.h"
#include "../parallel/parallel_for.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <set>
#include <sstream>

namespace aero {
namespace {
// Невладеющее представление данных, общих для всех специализаций одного кадра поверхности.
struct SurfaceFrameRows {
    const std::vector<size_t>& offsets;         // Смещения строк с переменным числом доноров.
    const std::vector<SurfaceWeight>& weights;  // Доноры и коэффициенты в порядке суммирования.
    const double* values;                       // Все выходные величины каждого донора идут подряд.
    size_t field_count, count;                  // Число столбцов и число точек на поверхности.
};

// Интерполирует подготовленные значения доноров в столбцы файла. Для обычных наборов
// FW-H ширина известна компилятору. Остальные комбинации используют тот же цикл с переменной шириной.
template<size_t FixedWidth, size_t Donors,class Store>
void interpolate_surface(const SurfaceFrameRows& frame,const Store& store) {
    const size_t width = FixedWidth ? FixedWidth : frame.field_count;
    const size_t count = frame.count;
    const auto& weights = frame.weights;
    constexpr size_t capacity = FixedWidth ? FixedWidth : size_t(history::End);
    // Внутри блока один поток пишет смежные элементы каждого столбца.
    constexpr size_t block_size = 128;
    const size_t blocks = count / block_size + (count % block_size != 0);
    parallel_for(blocks, [&](size_t block) {
        const size_t stop = std::min(count, (block + 1) * block_size);
        for (size_t i = block * block_size; i < stop; ++i) {
            const auto first = Donors ? i * Donors : frame.offsets[i];
            const auto end = Donors ? first + Donors : frame.offsets[i+1];
            const auto* row = frame.values + weights[first].node * width;
            if (end == first + 1 && weights[first].weight == 1.) {
                store(i,row,width);
                continue;
            }
            // Сохраняем исходный порядок доноров и записываем каждую сумму в кадр один раз.
            std::array<double, capacity> sums;
            std::fill_n(sums.begin(), width, 0.);
            for (size_t j = first; j < end; ++j) {
                row = frame.values + weights[j].node * width;
                for (size_t c = 0; c < width; ++c) sums[c] += weights[j].weight * row[c];
            }
            store(i,sums.data(),width);
        }
    }, 8);
}

// На однородной сетке компилятор знает число доноров. На смешанной используются сохранённые смещения.
template<size_t Width,class Store>
void interpolate_columns(size_t donors, const SurfaceFrameRows& frame,const Store& store) {
    switch (donors) {
    case 1: interpolate_surface<Width,1>(frame,store); break;
    case 4: interpolate_surface<Width,4>(frame,store); break;
    case 8: interpolate_surface<Width,8>(frame,store); break;
    default: interpolate_surface<Width,0>(frame,store);
    }
}

using mpi_records::pack;
// Извлекает T в позиции pos (байты), сохраняя текст ошибки разметки поверхности.
template<class T> T unpack(const std::string& bytes,size_t& pos) {
    return mpi_records::take<T,FieldError>(bytes,pos,"Incomplete MPI surface mapping");
}

// Ключи стенок живут отдельно от путей к файлам поверхностей и датчиков.
std::string surface_key(const OutputZone& zone) {
    if (zone.fwh_wall()) return std::string(1,'\0')+zone.name;
    return zone.monitor ? zone.monitor->points : zone.submesh;
}

// Передаёт на нулевой ранг только выбранную стенку. Грань посылает владелец
// её младшего узла. Обход из газа обращаем, чтобы получить нормаль от тела к газу.
Processes::Messages wall_faces(const MeshPartition& part,const Processes& world,
                               const BoundaryPatches& patches,const std::string& label) {
    Processes::Messages send(world.size);
    world.local([&] {
        const auto mesh=part.mesh.view();
        std::map<MeshIndex,int> faces;
        for (MeshIndex i=0;i<mesh.boundary_face_count;++i) {
            const auto p=mesh.boundary_patch[i];
            if (p>=part.physical_patches || part.mesh.data().patch_names[p]!=label) continue;
            if (!solid_wall(patches.by_patch[p].type())) throw FieldError("Expected solid FW-H wall: "+label);
            const auto f=mesh.boundary_faces[i];
            const auto ids=mesh.face_nodes(f);
            const auto n=*std::min_element(ids.begin(),ids.end());
            if (part.node_owners[n]==world.rank) faces.emplace(f,0);
        }
        // Знак относительно единственной внутренней ячейки однозначен даже на срезе MPI.
        for (MeshIndex c=0;c<mesh.cell_count && !faces.empty();++c) {
            const auto ids=mesh.cell_faces(c);
            for (MeshIndex j=0;j<ids.size;++j) {
                auto it=faces.find(ids[j]);
                if (it!=faces.end()) it->second=mesh.face_orientation(c,j);
            }
        }
        for (const auto& face:faces) {
            const auto ids=mesh.face_nodes(face.first);
            pack(send[0],world.size==1 ? face.first : part.faces[face.first]);
            pack(send[0],MeshIndex(ids.size));
            for (MeshIndex j=0;j<ids.size;++j) {
                const auto n=ids[face.second>0 ? ids.size-1-j : j];
                pack(send[0],part.nodes[n]);
                pack(send[0],mesh.coordinate(n));
            }
        }
    });
    if (world.size>1) return world.exchange(send);
    return send;
}

// Строит в исходном порядке граней сетку стенки и прямые ссылки rows на узлы газа.
// Рёбра смежных многоугольников общие. Открытые кромки образуют один граничный патч.
Mesh wall_surface(const Processes::Messages& input,std::vector<SurfaceStencil>& rows,const std::string& label) {
    std::map<MeshIndex,std::vector<MeshIndex>> faces;
    std::map<MeshIndex,Coordinate> coordinates;
    for (const auto& message:input) for (size_t pos=0;pos<message.size();) {
        auto& ring=faces[unpack<MeshIndex>(message,pos)];
        const auto count=unpack<MeshIndex>(message,pos);
        for (MeshIndex j=0;j<count;++j) {
            const auto node=unpack<MeshIndex>(message,pos);
            ring.push_back(node);
            coordinates[node]=unpack<Coordinate>(message,pos);
        }
    }
    if (faces.empty()) throw FieldError("Empty or unknown FW-H wall: "+label);
    MeshData data;
    data.dimension=2;
    std::map<MeshIndex,MeshIndex> index;
    for (const auto& item:coordinates) {
        index.emplace(item.first,rows.size());
        rows.push_back({{item.first,1.}});
        data.x.push_back(item.second[0]);
        data.y.push_back(item.second[1]);
        data.z.push_back(item.second[2]);
    }
    std::map<std::pair<MeshIndex,MeshIndex>,MeshIndex> edges;
    std::vector<unsigned> incident;
    for (const auto& face:faces) {
        const auto& ring=face.second;
        for (size_t j=0;j<ring.size();++j) {
            const auto a=index.at(ring[j]),b=index.at(ring[(j+1)%ring.size()]);
            const auto edge=edges.emplace(std::minmax(a,b),edges.size());
            if (edge.second) {
                data.face_nodes.indices.push_back(std::min(a,b));
                data.face_nodes.indices.push_back(std::max(a,b));
                data.face_nodes.offsets.push_back(data.face_nodes.indices.size());
                incident.push_back(0);
            }
            const auto id=edge.first->second;
            ++incident[id];
            data.cell_faces.indices.push_back(id);
            data.cell_face_orientation.push_back(a<b ? 1 : -1);
        }
        data.cell_faces.offsets.push_back(data.cell_faces.indices.size());
    }
    for (MeshIndex i=0;i<incident.size();++i) if (incident[i]==1) {
        data.boundary_faces.push_back(i);
        data.boundary_patch.push_back(0);
    }
    if (!data.boundary_faces.empty()) data.patch_names.push_back("rim");
    return Mesh(std::move(data));
}

// Для Cp проверяем одну общую грань. В грубой сетке все вершины ячейки
// могут лежать на разных стенках, хотя сама точка находится внутри газа.
class WallFaces {
    const MeshPartition& part_; // Исходная геометрия и глобальные номера вершин.
    std::multimap<MeshIndex,MeshIndex> by_node_; // Кандидаты по одному из доноров.

public:
    // Индекс строится только при наличии датчиков давления на стенке.
    WallFaces(const MeshPartition& part,const BoundaryPatches& patches) : part_(part) {
        const auto mesh=part.mesh.view();
        for (MeshIndex f=0;f<mesh.boundary_face_count;++f) {
            const auto patch=mesh.boundary_patch[f];
            if (patch>=part.physical_patches || !solid_wall(patches.by_patch[patch].type())) continue;
            const auto face=mesh.boundary_faces[f];
            for (auto node:mesh.face_nodes(face)) by_node_.emplace(part.nodes[node],face);
        }
    }

    // Веса на границе определяются только вершинами проверяемой стеночной грани.
    bool contains(const SurfaceStencil& row) const {
        if (row.empty()) return false;
        // У точки на грани вес центра ячейки может отличаться от нуля
        // на ошибку округления. Проверка метки не меняет ни одного веса.
        const auto anchor=std::max_element(row.begin(),row.end(),[](const SurfaceWeight& a,const SurfaceWeight& b) {
            return a.weight<b.weight;
        });
        const auto candidates=by_node_.equal_range(anchor->node);
        for (auto it=candidates.first;it!=candidates.second;++it) {
            const auto face=part_.mesh.view().face_nodes(it->second);
            if (std::all_of(row.begin(),row.end(),[&](const SurfaceWeight& w) {
                return w.weight<=surface_weight_tolerance() ||
                       std::any_of(face.begin(),face.end(),[&](MeshIndex n){return part_.nodes[n]==w.node;});
            })) return true;
        }
        return false;
    }
};

// Ищем на каждом разделе только в принадлежащих ему ячейках. Обмен шаблонами выполняется один раз.
template<class Position>
std::vector<SurfaceStencil> locate_points(const SurfaceLocator& locator, MeshIndex count, const Position& position,
                                         const Processes& world, const std::string& path, const char* kind, const WallFaces* wall=nullptr) {
    Processes::Messages send(world.size);
    std::vector<SurfaceStencil> rows;
    world.local([&] {
        rows.resize(count);
        std::vector<MeshIndex> cells(count);
        parallel_for(count,[&](size_t i) {
            cells[i]=locator.locate(position(i),rows[i]);
            if (wall && !wall->contains(rows[i])) rows[i].clear();
        });
        if (world.size>1) {
            for (size_t i=0;i<count;++i) if (!rows[i].empty()) {
                pack(send[0],MeshIndex(i));
                pack(send[0],cells[i]);
                pack(send[0],MeshIndex(rows[i].size()));
                for (auto w:rows[i]) pack(send[0],w);
            }
            rows.clear();
        }
    });
    if (world.size>1) {
        const auto messages=world.exchange(send);
        world.local([&] {
            if (world.rank) return;
            rows.resize(count);
            std::vector<MeshIndex> best(count,~MeshIndex(0));
            for (const auto& msg:messages) for (size_t pos=0;pos<msg.size();) {
                const auto point=unpack<MeshIndex>(msg,pos), cell=unpack<MeshIndex>(msg,pos), n=unpack<MeshIndex>(msg,pos);
                SurfaceStencil row;
                for (MeshIndex j=0;j<n;++j) row.push_back(unpack<SurfaceWeight>(msg,pos));
                if (cell<best.at(point)) { best[point]=cell; rows[point]=std::move(row); }
            }
        });
    }
    world.local([&] {
        if (world.rank) return;
        for (size_t i=0;i<count;++i) if (rows[i].empty()) {
            const auto x=position(i);
            std::ostringstream error;
            error<<path<<": "<<kind<<i
                 <<(wall ? " needs a solid wall for Cp at (" : " outside volume mesh at (")<<x[0]<<", "<<x[1]<<", "<<x[2]<<")";
            throw FieldError(error.str());
        }
    });
    return rows;
}
}

// Для облака точек и поверхности одна таблица весов и один обмен значениями узлов.
void PartitionOutput::prepare_surfaces(const RunSettings& run,const MeshPartition& part,
                                       const BoundaryPatches& patches) {
    std::set<std::string> wall_files;
    std::unique_ptr<WallFaces> wall;
    for (const auto& z:run.output_zones)
        if (z.monitor && std::find(z.variables.begin(),z.variables.end(),"Cp")!=z.variables.end())
            wall_files.insert(z.monitor->points);
    std::unique_ptr<SurfaceLocator> locator;
    std::string parent_hash=part.mesh_sha256;
    for (const auto& zone:run.output_zones) {
        const bool probes=bool(zone.monitor);
        const auto key=std::make_pair(surface_key(zone),zone.location);
        if (key.first.empty() || slices_.count(key)) continue;
        auto& slice=slices_[key];
        slice.probes=probes;
        Mesh mesh;
        std::vector<SurfaceStencil> rows;
        std::vector<history::Point> points;
        const bool mapped=zone.submesh.size()>=8 && zone.submesh.compare(zone.submesh.size()-8,8,".submesh")==0;
        const bool locate=!zone.fwh_wall() && (!mapped || zone.location==FieldLocation::Cell);
        if (zone.fwh_wall()) {
            const auto faces=wall_faces(part,world_,patches,zone.wall_label);
            world_.local([&] {
                if (!world_.rank) mesh=wall_surface(faces,rows,zone.wall_label);
            });
        }
        world_.local([&] {
            if (zone.fwh_wall()) return;
            if (probes) {
                points=history::read_points(key.first,layout_.selection.dimension);
                if (wall_files.count(key.first) && !wall) wall.reset(new WallFaces(part,patches));
            }
            else if (mapped) {
                auto input=Submesh::read(zone.submesh);
                if (parent_hash.empty()) parent_hash=FieldSnapshot::mesh_fingerprint(part.mesh);
                if (input.parent_hash!=parent_hash || input.parent_nodes!=part.global_counts[0])
                    throw FieldError("Submesh belongs to a different parent mesh: "+zone.submesh);
                mesh=std::move(input.mesh);
                if (!locate && !world_.rank) {
                    rows.reserve(input.points.size());
                    for (auto p:input.points) {
                        if (p.first==p.second) rows.push_back({{p.first,1.}});
                        else rows.push_back({{p.first,1.-p.weight},{p.second,p.weight}});
                    }
                }
            } else mesh=Mesh::read(zone.submesh);
            if (!probes && mesh.view().dimension+1!=layout_.selection.dimension)
                throw FieldError("Expected a codimension-one surface: "+zone.submesh);
            if (locate && !locator) locator.reset(new SurfaceLocator(part,world_.rank));
        });
        if (probes) {
            rows=locate_points(*locator,points.size(),[&](MeshIndex i){ return points[i].xyz; },
                               world_,key.first,"probe ",wall_files.count(key.first) ? wall.get() : nullptr);
            if (!world_.rank) slice.points=std::move(points);
        } else if (locate) {
            const auto view=mesh.view();
            const bool cells=zone.location==FieldLocation::Cell;
            rows=locate_points(*locator,cells ? view.cell_count : view.node_count,[&](MeshIndex i) {
                return cells ? surface_element(view,i).center : view.coordinate(i);
            },world_,key.first,cells ? "surface cell center " : "surface node ");
        }
        std::string donor_ids;
        world_.local([&] {
            if (world_.rank) return;
            if (!probes) slice.metadata=FieldSnapshot(mesh);
            if (std::any_of(run.output_zones.begin(),run.output_zones.end(),[&](const OutputZone& z) {
                    return z.submesh==key.first && z.location==key.second && z.compact_sources(); })) {
                const auto view=mesh.view();
                slice.areas.resize(rows.size());
                if (zone.location==FieldLocation::Cell)
                    parallel_for(rows.size(),[&](size_t i) { slice.areas[i]=surface_element(view,i).area; });
                else nodal_surface_areas(view,0,rows.size(),[](MeshIndex){ return 1; },
                        [&](size_t i,const Coordinate& a,int){ slice.areas[i]=slice.areas[i]+a; });
                const auto& motion=history_reference_.motion;
                if (motion.attached()) {
                    slice.swept.resize(rows.size());
                    if (std::any_of(run.output_zones.begin(),run.output_zones.end(),[&](const OutputZone& z) {
                            return z.submesh==key.first && z.location==key.second && z.compact_sources() && !z.source_mass();
                        })) slice.velocities.resize(rows.size());
                    parallel_for(rows.size(),[&](size_t i) {
                        const auto x=zone.location==FieldLocation::Cell ? surface_element(view,i).center : view.coordinate(i);
                        const auto v=motion.velocity(x);
                        slice.swept[i]=dot3(v,slice.areas[i]);
                        if (!slice.velocities.empty()) slice.velocities[i]=v;
                    });
                }
            }
            if (zone.fwh_wall() || std::any_of(run.output_zones.begin(),run.output_zones.end(),[&](const OutputZone& z) {
                    return z.submesh==key.first && z.location==key.second && z.visualize(); }))
                slice.geometry.reset(new Mesh(std::move(mesh)));
            std::map<MeshIndex,MeshIndex> compact;
            for (const auto& row:rows) for (auto w:row) compact.emplace(w.node,0);
            for (auto& item:compact) {
                item.second=slice.source_count++;
                pack(donor_ids,item.first);
            }
            const auto donors = rows.empty() ? 0 : rows.front().size();
            if ((donors == 1 || donors == 4 || donors == 8) &&
                std::all_of(rows.begin(), rows.end(), [donors](const SurfaceStencil& row) { return row.size() == donors; })) {
                slice.donors_per_point = donors;
                slice.weights.reserve(rows.size() * donors);
            } else {
                slice.offsets.reserve(rows.size()+1);
                slice.offsets.push_back(0);
            }
            for (const auto& row:rows) {
                for (auto w:row) slice.weights.push_back({compact.at(w.node),w.weight});
                if (!slice.donors_per_point) slice.offsets.push_back(slice.weights.size());
            }
        });
        if (world_.size>1) world_.broadcast(donor_ids,0);
        Processes::Messages send(world_.size);
        world_.local([&] {
            // layout.rows и глобальные номера доноров отсортированы по исходному номеру узла.
            auto owned=layout_.rows.begin();
            for (size_t pos=0;pos<donor_ids.size();) {
                const MeshIndex index=pos/sizeof(MeshIndex);
                const auto n=unpack<MeshIndex>(donor_ids,pos);
                while (owned!=layout_.rows.end() && owned->id<n) ++owned;
                if (owned==layout_.rows.end()) break;
                if (owned->id==n) {
                    slice.sources.push_back({index,n,owned->slot});
                    if (world_.size>1) pack(send[0],index);
                }
            }
        });
        if (world_.size>1) {
            const auto incoming=world_.exchange(send);
            world_.local([&] {
                if (world_.rank) return;
                slice.received_ids.resize(world_.size);
                for (int rank=0;rank<world_.size;++rank)
                    for (size_t p=0;p<incoming[rank].size();)
                        slice.received_ids[rank].push_back(unpack<MeshIndex>(incoming[rank],p));
            });
        }
    }
    // Один список на файл координат, в том числе при разных расписаниях нескольких секций.
    for (const auto& zone:run.output_zones) if (zone.monitor && !zone.monitor->points.empty()) {
        auto& slice=slices_.at({zone.monitor->points,FieldLocation::Node});
        if (slice.local) continue;
        for (const auto& key:zone.variables) if (key=="dt_local" || key=="CFL_local") {
            slice.local.reset(new history::Samples);
            for (const auto& node:slice.sources) slice.local->slots.push_back(node.slot);
            slice.local->values.resize(slice.sources.size());
            local_values_=true;
            break;
        }
    }
}

// Объединяем доноров всех точек и срезов в один пакет выгрузки.
std::vector<MeshIndex> PartitionOutput::surface_slots() {
    std::set<MeshIndex> slots;
    for (const auto& item:slices_) if (item.second.probes)
        for (const auto& row:item.second.sources) slots.insert(row.slot);
    std::vector<MeshIndex> result(slots.begin(),slots.end());
    probe_count_=result.size();
    // Точки идут первыми. Между редкими записями больших срезов переносим только их.
    slots.clear();
    for (const auto& item:slices_) if (!item.second.probes)
        for (const auto& row:item.second.sources) slots.insert(row.slot);
    if (!probe_count_) return {slots.begin(),slots.end()};
    result.reserve(probe_count_+slots.size());
    for (auto slot:slots)
        if (!std::binary_search(result.begin(),result.begin()+probe_count_,slot)) result.push_back(slot);
    return result;
}

// Собирает рассчитанные на владельцах значения доноров и публикует кадр в нумерации поверхности.
// Подготовка извлечения сил из локальных площадок. Список источников slice
// уже отфильтрован по владельцам, а исходные номера согласованы со стеночной сеткой.
void PartitionOutput::bind_panels(const OutputZone& zone,const std::vector<residual_detail::Surface>& faces,
                                  const std::function<void(history::Wall&)>& select,ForceReader read) {
    auto& slice=slices_.at({surface_key(zone),FieldLocation::Node});
    slice.panels.reset(new Panels);
    auto& panels=*slice.panels;
    panels.read=std::move(read);
    select(panels.wall);
    const auto& ids=panels.wall.faces;
    panels.values.resize(ids.size());
#ifdef AERO_WITH_KOKKOS_GPU
    if (panels.wall.indices) panels.device=panels.wall.storage.allocate<Coordinate>(ids.size());
#endif
    std::multimap<MeshIndex,size_t> map;
    for (size_t j=0;j<ids.size();++j) map.emplace(faces.at(ids[j]).begin,j);
    panels.offsets.push_back(0);
    for (const auto& source:slice.sources) {
        const auto group=map.equal_range(source.slot);
        if (group.first==group.second)
            throw FieldError("FW-H wall node without a local patch: "+zone.wall_label+" "+std::to_string(source.id));
        for (auto it=group.first;it!=group.second;++it) panels.indices.push_back(it->second);
        panels.offsets.push_back(panels.indices.size());
    }
}

// На GPU читаем только рассчитанные векторы локальных нагрузок. На CPU
// используем тот же функтор с указателями на массивы оперативной памяти.
void PartitionOutput::Panels::sample(history::Force force) {
    if (values.empty()) return;
#ifdef AERO_WITH_KOKKOS_GPU
    if (device) {
        force.faces=wall.indices;
        device_work::check(device_work::aero_device_wall_panels({force,device},values.size()));
        gpu::checked(gpu::copy(values.data(),device,values.size()*sizeof(Coordinate),gpu::Copy::ToHost));
        return;
    }
#endif
    force.faces=wall.faces.data();
    parallel_for(values.size(),history::WallPanels{force,values.data()});
}

// Для узла i суммируем вклады всех смежных частей выбранной стенки.
// Поворот во времени остаётся в fwh, здесь устраняется только внутренний базис слайдинга.
Coordinate PartitionOutput::Panels::sum(size_t i,const history::Force& force,bool sliding) const {
    Coordinate load{};
    for (size_t j=offsets[i];j<offsets[i+1];++j) load=load+values[indices[j]];
#ifdef AERO_HAS_ROTATION
    if (sliding) {
        const auto* basis=force.shear.basis;
        load=basis[0]*load[0]+basis[1]*load[1]+basis[2]*load[2];
    }
#else
    (void)force; (void)sliding;
#endif
    for (double v:load) if (!std::isfinite(v)) throw FieldError("Nonfinite FW-H wall force");
    return load;
}

// Интерполирует принятый слой state на поверхность zone и публикует кадр step,time.
void PartitionOutput::write_slice(const OutputZone& zone,const std::vector<unsigned>& columns,std::uint64_t step,
                                  double time,const std::vector<double>& state,const diagnostic::Fields& scalars) {
    auto& slice=slices_.at({surface_key(zone),zone.location});
    const FieldRows fields{state.data(),layout_.selection.dimension,gamma_,background_,scalars,columns};
    const bool vector_wall=bool(slice.panels);
    const size_t width=vector_wall?3:columns.size(), bytes=width*sizeof(double);
    std::vector<double> values;
    Processes::Messages send(world_.size);
    world_.local([&] {
        if (!world_.rank) values.resize(slice.source_count*width);
        if (world_.size>1) send[0].resize(slice.sources.size()*bytes);
        history::Force force{};
        if (vector_wall) {
            force=slice.panels->read(state,history_reference_.p);
            slice.panels->sample(force);
        }
        parallel_for(slice.sources.size(),[&](size_t i) {
            const auto& row=slice.sources[i];
            const auto store=[&](size_t c,double v) {
                if (world_.size==1) values[row.id*width+c]=v;
                else std::memcpy(&send[0][i*bytes+c*sizeof(v)],&v,sizeof(v));
            };
            if (vector_wall) {
                const auto load=slice.panels->sum(i,force,!op_);
                for (unsigned j=0;j<3;++j) store(j,load[j]);
                return;
            }
            if (!zone.monitor) {
                fields.visit(row.slot,row.representative,store);
                return;
            }
            // Расширяем узловые поля только для датчиков, не меняя формат .fields.
            const auto value=[&](const std::array<double,6>& gas,unsigned k) -> double {
                if (k==history::LocalDt) return slice.local->values[i].dt;
                if (k==history::LocalCourant) return slice.local->values[i].cfl;
                if (k==diagnostic::Cp) return pressure_coefficient(gas[diagnostic::Pressure]);
                return field_column(gas,k,scalars,row.slot,gamma_,background_);
            };
            fields.visit_instant(row.slot,row.representative,0,width,store,value);
        });
    });
    if (world_.size>1) {
        const auto incoming=world_.exchange(send);
        world_.local([&] {
            if (world_.rank) return;
            for (int r=0;r<world_.size;++r) {
                const auto& ids=slice.received_ids[r];
                for (size_t i=0;i<ids.size();++i)
                    std::memcpy(values.data()+ids[i]*width,incoming[r].data()+i*bytes,bytes);
            }
        });
    }
    world_.local([&] {
        if (world_.rank) return;
        if (zone.monitor) {
            auto& table=tables_.at(zone.name);
            if (!table.file.ready()) table.file.open(directory_,zone,slice.points);
            const size_t count=slice.points.size();
            table.row.resize(count*width);
            const SurfaceFrameRows frame{slice.offsets,slice.weights,values.data(),width,count};
            interpolate_columns<0>(slice.donors_per_point,frame,[&](size_t i,const double* row,size_t n) {
                std::copy_n(row,n,table.row.data()+i*width);
            });
            table.file.append(step,time,step_,table.row);
            return;
        }
        auto snapshot = slice.metadata;
        snapshot.step = step;
        snapshot.time = time;
        const auto count = static_cast<size_t>(snapshot.entity_count(zone.location));
        const bool append = zone.appends_history();
        const bool compact=zone.compact_sources();
        auto reference=history_reference_;
        if (zone.fwh_wall()) {
            reference.kind=vector_wall?fwh::HistoryKind::WallForce:fwh::HistoryKind::Wall;
            if (slice.geometry) {
                const auto path=directory_+"/"+visualization_filename(zone.file,".mesh");
                if (std::ifstream(path,std::ios::binary)) {
                    if (FieldSnapshot::mesh_fingerprint(Mesh::read(path))!=snapshot.mesh_sha256)
                        throw FieldError("Different FW-H wall geometry: "+path);
                } else {
                    StagedFieldFile geometry(path);
                    slice.geometry->write(geometry.temporary(),MeshFormat::Binary);
                    geometry.publish(false);
                }
                slice.geometry.reset();
            }
        } else if (compact) {
            reference.kind=zone.source_mass() ? (reference.perturbations ? fwh::HistoryKind::FixedAll : fwh::HistoryKind::Flux)
                                              : fwh::HistoryKind::FixedNear;
            if (fwh::fixed_wind(reference.kind)) reference.wind=source_wind_;
        }
        const size_t stored=compact ? fwh::source_columns(reference.kind) : width;
        const OutputSlot slot(queue_for(zone), count, stored, append ? 3 : 0);
        // Заполняем конечный буфер один раз. Фоновый писатель владеет им до завершения сжатия.
        std::shared_ptr<FieldHistoryBuffer> owned;
        if (append && slot.background()) owned = std::make_shared<FieldHistoryBuffer>();
        auto& buffer = owned ? *owned : surface_buffer_;
        std::array<double*, diagnostic::ColumnCount> destination;
        // Для истории интерполируем прямо в конечный блок. Обычным снимкам и
        // визуализации нужны векторы Field, поэтому для них освобождаем общий буфер.
        if (!append || owned) surface_buffer_.release();
        if (append) buffer.prepare(count, stored);
        snapshot.fields.reserve(stored);
        for (size_t c = 0; c < stored; ++c) {
            snapshot.fields.push_back(output_field(compact || zone.fwh_wall() ? fwh::source_name(reference.kind,c) : zone.variables[c],zone.precision));
            auto& field = snapshot.fields.back();
            field.location = zone.location;
            if (append) destination[c] = buffer.column(c);
            else {
                field.values.resize(count);
                destination[c] = field.values.data();
            }
        }
        const SurfaceFrameRows frame{slice.offsets, slice.weights, values.data(), width, count};
        const auto copy=[&](size_t i,const double* row,size_t n) {
            for (size_t c=0;c<n;++c) destination[c][i]=row[c];
        };
        if (vector_wall) {
            interpolate_columns<3>(slice.donors_per_point,frame,copy);
        } else if (zone.fwh_wall()) {
            interpolate_columns<1>(slice.donors_per_point,frame,[&](size_t i,const double* row,size_t) {
                destination[0][i]=row[0]-reference.p;
            });
        } else if (compact && !slice.swept.empty()) {
            // J,F сохраняются в осях блока. Для трёх столбцов ветер переводим в эти же оси.
            const auto& motion=reference.motion;
            const auto turn=fwh::spin(motion,time);
            const auto wind=fwh::Spin{-turn.sine,turn.cosine}.apply(motion.axis,reference.wind);
            interpolate_columns<5>(slice.donors_per_point,frame,[&](size_t i,const double* row,size_t) {
                const Coordinate u={{row[1],row[2],row[3]}};
                const auto area=slice.areas[i];
                auto flux=fwh::moving_flux(row[0],u,row[4],area,slice.swept[i],reference.p);
                if (stored==4) destination[0][i]=flux.q;
                else {
                    const auto v=slice.velocities[i];
                    const auto src=fwh::moving_sources(flux,area,v,wind,reference.rho);
                    flux.b=src.b+v*src.q;
                }
                for (size_t d=0;d<3;++d) destination[stored-3+d][i]=flux.b[d];
            });
        } else if (compact) {
            // При нулевой скорости в полном газе Q,B совпадают с независимыми от ветра J,F.
            interpolate_columns<5>(slice.donors_per_point,frame,[&](size_t i,const double* row,size_t) {
                const Coordinate u={{row[1],row[2],row[3]}};
                const auto source=fwh::sources(row[0],u,row[4],slice.areas[i],reference.wind,reference.rho,reference.p,reference.perturbations);
                if (stored==4) destination[0][i]=source.q;
                for (size_t d=0;d<3;++d) destination[stored-3+d][i]=source.b[d];
            });
        } else if (width == 6) interpolate_columns<6>(slice.donors_per_point,frame,copy);
        else if (width == 5) interpolate_columns<5>(slice.donors_per_point,frame,copy);
        else interpolate_columns<0>(slice.donors_per_point,frame,copy);
        if (append) {
            auto& history=histories_[zone.name];
            const auto format = zone.history_format();
            const auto write = [this,&history,&zone,format,reference](const FieldSnapshot& frame_info, FieldHistoryBuffer& data) {
                if (!history.open() && !previous_directory_.empty())
                    history.resume(previous_directory_+"/"+zone.file,frame_info,reference,recovered_step_,recovered_time_,format);
                history.append(directory_+"/"+zone.file,frame_info,reference, &data, format);
            };
            if (owned) {
                auto info = std::make_shared<FieldSnapshot>(std::move(snapshot));
                slot.write([write,info,owned] { write(*info,*owned); });
            } else write(snapshot,buffer);
        } else write_zone_files(directory_,zone,slice.geometry.get(),std::move(snapshot),slot);
    });
}
}
