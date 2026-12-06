#include "partition_output.h"
#include "../mesh/surface_geometry.h"
#include "../io/settings.h"
#include "../io/visualization/zone_files.h"
#include "../parallel/parallel_for.h"
#include <algorithm>
#include <cstring>
#include <set>
#include <sstream>

namespace aero {
namespace {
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
                    return z.submesh==key.first && z.location==key.second && z.visualize(); }))
                slice.geometry.reset(new Mesh(std::move(mesh)));
            std::map<MeshIndex,MeshIndex> compact;
            for (const auto& row:rows) for (auto w:row) compact.emplace(w.node,0);
            for (auto& item:compact) {
                item.second=slice.source_count++;
                pack(donor_ids,item.first);
            }
            slice.offsets.push_back(0);
            for (const auto& row:rows) {
                for (auto w:row) slice.weights.push_back({compact.at(w.node),w.weight});
                slice.offsets.push_back(slice.weights.size());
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
        auto snapshot=slice.metadata;
        snapshot.step=step;
        snapshot.time=time;
        const size_t count=slice.offsets.size()-1;
        for (const auto& name:zone.variables) {
            snapshot.fields.push_back(output_field(name));
            auto& field=snapshot.fields.back();
            field.location=zone.location;
            field.values.resize(count);
        }
        parallel_for(count,[&](size_t i) {
            const auto first=slice.offsets[i], end=slice.offsets[i+1];
            if (end==first+1 && slice.weights[first].weight==1.) {
                const double* row=values.data()+slice.weights[first].node*width;
                for (size_t c=0;c<width;++c) snapshot.fields[c].values[i]=row[c];
                return;
            }
            for (size_t j=first;j<end;++j) {
                const auto w=slice.weights[j];
                for (size_t c=0;c<width;++c) snapshot.fields[c].values[i]+=w.weight*values[w.node*width+c];
            }
        });
        if (zone.appends_history()) {
            auto& history=histories_[zone.name];
            if (!history.open() && !previous_directory_.empty())
                history.resume(previous_directory_+"/"+zone.file,snapshot,history_reference_,recovered_step_,recovered_time_);
            history.append(directory_+"/"+zone.file,snapshot,history_reference_);
        } else write_zone_files(directory_,zone,slice.geometry.get(),snapshot);
    });
}
}
