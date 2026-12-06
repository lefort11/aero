#include "partition_output.h"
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
    constexpr size_t capacity = FixedWidth ? FixedWidth : size_t(diagnostic::ColumnCount);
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

template<class T> void pack(std::string& bytes, const T& value) {
    bytes.append(reinterpret_cast<const char*>(&value),sizeof(value));
}
template<class T> T unpack(const std::string& bytes, size_t& pos) {
    T value;
    if (sizeof(T)>bytes.size()-pos) throw FieldError("Incomplete MPI surface mapping");
    std::memcpy(&value,bytes.data()+pos,sizeof(value));
    pos+=sizeof(value);
    return value;
}

// Ищем на каждом разделе только в принадлежащих ему ячейках. Обмен шаблонами выполняется один раз.
std::vector<SurfaceStencil> locate_points(const SurfaceLocator& locator, MeshView surface, FieldLocation location,
                                         const Processes& world, const std::string& path) {
    const auto count=location==FieldLocation::Cell ? surface.cell_count : surface.node_count;
    const auto position=[&](MeshIndex i) {
        return location==FieldLocation::Cell ? surface_element(surface,i).center : surface.coordinate(i);
    };
    Processes::Messages send(world.size);
    std::vector<SurfaceStencil> rows;
    world.local([&] {
        rows.resize(count);
        std::vector<MeshIndex> cells(count);
        parallel_for(count,[&](size_t i) { cells[i]=locator.locate(position(i),rows[i]); });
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
            error<<path<<": surface "<<(location==FieldLocation::Cell?"cell center ":"node ")<<i
                 <<" outside volume mesh at ("<<x[0]<<", "<<x[1]<<", "<<x[2]<<")";
            throw FieldError(error.str());
        }
    });
    return rows;
}
}

void PartitionOutput::prepare_surfaces(const RunSettings& run,const MeshPartition& part) {
    std::unique_ptr<SurfaceLocator> locator;
    std::string parent_hash=part.mesh_sha256;
    for (const auto& zone:run.output_zones) {
        const auto key=std::make_pair(zone.submesh,zone.location);
        if (zone.submesh.empty() || slices_.count(key)) continue;
        auto& slice=slices_[key];
        Mesh mesh;
        std::vector<SurfaceStencil> rows;
        const bool mapped=zone.submesh.size()>=8 && zone.submesh.compare(zone.submesh.size()-8,8,".submesh")==0;
        const bool locate=!mapped || zone.location==FieldLocation::Cell;
        world_.local([&] {
            if (mapped) {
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
            if (mesh.view().dimension+1!=layout_.selection.dimension)
                throw FieldError("Expected a codimension-one surface: "+zone.submesh);
            if (locate && !locator) locator.reset(new SurfaceLocator(part,world_.rank));
        });
        if (locate) rows=locate_points(*locator,mesh.view(),zone.location,world_,zone.submesh);
        std::string donor_ids;
        world_.local([&] {
            if (world_.rank) return;
            slice.metadata=FieldSnapshot(mesh);
            if (std::any_of(run.output_zones.begin(),run.output_zones.end(),[&](const OutputZone& z) {
                    return z.submesh==key.first && z.location==key.second && z.compact_sources(); })) {
                const auto view=mesh.view();
                slice.areas.resize(rows.size());
                if (zone.location==FieldLocation::Cell)
                    parallel_for(rows.size(),[&](size_t i) { slice.areas[i]=surface_element(view,i).area; });
                else nodal_surface_areas(view,0,rows.size(),[](MeshIndex){ return 1; },
                        [&](size_t i,const Coordinate& a,int){ slice.areas[i]=slice.areas[i]+a; });
            }
            if (std::any_of(run.output_zones.begin(),run.output_zones.end(),[&](const OutputZone& z) {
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
}

std::vector<MeshIndex> PartitionOutput::surface_slots() const {
    std::set<MeshIndex> slots;
    for (const auto& item:slices_) for (auto row:item.second.sources) slots.insert(row.slot);
    return {slots.begin(),slots.end()};
}

// Собирает рассчитанные на владельцах значения доноров и публикует кадр в нумерации поверхности.
void PartitionOutput::write_slice(const OutputZone& zone,const std::vector<unsigned>& columns,std::uint64_t step,
                                  double time,const std::vector<double>& state,const diagnostic::Fields& scalars) {
    const auto& slice=slices_.at({zone.submesh,zone.location});
    const FieldRows fields{state.data(),layout_.selection.dimension,gamma_,background_,scalars,columns};
    const size_t width=columns.size(), bytes=width*sizeof(double);
    std::vector<double> values;
    Processes::Messages send(world_.size);
    world_.local([&] {
        if (!world_.rank) values.resize(slice.source_count*width);
        if (world_.size>1) send[0].resize(slice.sources.size()*bytes);
        parallel_for(slice.sources.size(),[&](size_t i) {
            const auto& row=slice.sources[i];
            fields.visit(row.slot,row.representative,[&](size_t c,double v) {
                if (world_.size==1) values[row.id*width+c]=v;
                else std::memcpy(&send[0][i*bytes+c*sizeof(v)],&v,sizeof(v));
            });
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
        auto snapshot = slice.metadata;
        snapshot.step = step;
        snapshot.time = time;
        const auto count = static_cast<size_t>(snapshot.entity_count(zone.location));
        const bool append = zone.appends_history();
        const bool compact=zone.compact_sources();
        auto reference=history_reference_;
        if (compact) {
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
            snapshot.fields.push_back(output_field(compact ? fwh::source_name(reference.kind,c) : zone.variables[c],zone.precision));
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
        if (compact) {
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
            const auto format = zone.compressed() ? FieldFormat::Lzma : FieldFormat::Binary;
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
