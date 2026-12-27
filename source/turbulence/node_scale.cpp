#include "../parallel/mpi_records.h"
#include "subgrid/storage.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <unordered_map>

namespace aero {
namespace turbulence {
namespace {
// Проецирует геометрию сетки на те же оси, что и скорость газа.
Coordinate project(const Coordinate& point,const ResidualFrame& frame,unsigned dim) {
    Coordinate result{};
    for (unsigned j=0;j<dim;++j) {
        const auto a=frame.axis[j];
        result[j]=a.x*point[0]+a.y*point[1]+a.z*point[2];
    }
    return result;
}
// На смешанной сетке тетраэдр даёт один кандидат всем четырём узлам.
// Остальные объёмные элементы дают каждому узлу длины его собственных рёбер.
template<class Visit>
void visit_volume_maxima(const MeshView& mesh,const MeshPartition& part,const Processes& world,Visit visit) {
    for (MeshIndex c=0;c<mesh.cell_count;++c) {
        const auto nodes=mesh.cell_nodes(c);
        // Это тот же владелец элемента, что и при сборке геометрии AES.
        if (world.size>1 && part.node_owners[nodes[0]]!=world.rank) continue;
        if (nodes.size==4) {
            const auto origin=mesh.coordinate(nodes[0]);
            const double height=tetrahedron_max_height(mesh.coordinate(nodes[1])-origin,
                mesh.coordinate(nodes[2])-origin,mesh.coordinate(nodes[3])-origin);
            for (auto node:nodes) visit(node,c,Coordinate{},Coordinate{},height);
        } else {
            for (auto edge:mesh.cell_edges(c)) {
                const auto a=mesh.edge_begin[edge], b=mesh.edge_end[edge];
                const double length=coordinate_length(mesh.coordinate(a)-mesh.coordinate(b));
                visit(a,edge,Coordinate{},Coordinate{},length);
                visit(b,edge,Coordinate{},Coordinate{},length);
            }
        }
    }
}

// Одна физическая сущность посещается один раз для каждой примыкающей вершины.
// Центр строим относительно первой вершины, чтобы сохранить точность на сдвинутой сетке.
template<class Visit>
void visit_geometry(const MeshPartition& part,const ResidualFrame& frame,const Processes& world,
                    bool directional,bool tetra_max,Visit visit) {
    const auto m=part.mesh.view();
    const auto entity=[&](MeshIndex id,MeshIndexSpan vertices) {
        const auto first=*std::min_element(vertices.begin(),vertices.end(),
            [&](MeshIndex a,MeshIndex b){return part.nodes[a]<part.nodes[b];});
        if (world.size>1 && part.node_owners[first]!=world.rank) return;
        const auto origin=m.coordinate(first);
        Coordinate delta{};
        for(auto n:vertices) delta=delta+(m.coordinate(n)-origin);
        const auto center=origin+delta*(1./static_cast<double>(vertices.size));
        for(auto n:vertices)
            visit(n,id,project(center,frame,m.dimension),project((origin-m.coordinate(n))+delta*(1./static_cast<double>(vertices.size)),frame,m.dimension),0.);
    };
    if (tetra_max) {
        visit_volume_maxima(m,part,world,visit);
    } else if (directional) {
        for(MeshIndex c=0;c<m.cell_count;++c) entity(c,m.cell_nodes(c));
        for(MeshIndex f=0;f<m.face_count;++f) entity(m.cell_count+f,m.face_nodes(f));
    } else {
        for(MeshIndex e=0;e<m.edge_count;++e) {
            const auto a=m.edge_begin[e],b=m.edge_end[e];
            const auto first=part.nodes[a]<part.nodes[b] ? a : b;
            if (world.size>1 && part.node_owners[first]!=world.rank) continue;
            const double length=coordinate_length(m.coordinate(b)-m.coordinate(a));
            visit(a,e,Coordinate{},Coordinate{},length);
            visit(b,e,Coordinate{},Coordinate{},length);
        }
    }
}
// При склейке узлов координаты центров нужны относительно физической копии узла.
struct Sample {
    MeshIndex node; // Глобальный номер расчётного узла.
    Coordinate delta; // Смещение центра относительно примыкающей физической вершины.
    double edge; // Кандидат для min/max: длина ребра или высота тетраэдра.
};
}
// Общая нумерация на целой сетке позволяет всем узлам читать один экземпляр центра.
// Через MPI пересылаем только требуемую геометрию владельцу соответствующего узла.
void NodeScaleStorage::prepare(NodeScale& g,const MeshPartition& part,const PeriodicPartition* seam,
                               const ResidualFrame& frame,const Processes& world,Scale scale,MeshIndex rows,bool ddes,
                               bool compact) {
    g.active=true;
    if (scale==Scale::Vol) return;
    const auto topology=part.mesh.view();
    MeshIndex stored_cells=topology.cell_count; // Граница между центрами элементов и центрами граней.
    bool tetra_max=false;
    if (ddes && scale==Scale::Max && topology.dimension==3) {
        // На чисто гексаэдральной сетке сохраняем один обход уникальных рёбер.
        for (MeshIndex c=0;c<topology.cell_count && !tetra_max;++c) tetra_max=topology.cell_nodes(c).size==4;
        // На межпроцессном стыке нететраэдральные вклады также отправляет владелец элемента.
        if (world.size>1) tetra_max=world.reduce_double(tetra_max ? 1. : 0.,true)>0.;
    }
    const bool directed=scale!=Scale::Min && scale!=Scale::Max;
    if (!directed) length_.assign(rows,scale==Scale::Min ? std::numeric_limits<double>::infinity() : 0.);
    const auto edge=[&](MeshIndex n,double length) {
        length_[n]=scale==Scale::Min ? std::min(length_[n],length) : std::max(length_[n],length);
    };
    if (world.size==1 && (!seam || seam->ids.size()==part.nodes.size())) {
        const auto slot=[&](MeshIndex n){return seam ? seam->node_dof[n] : n;};
        if (directed) {
            // Сначала идут элементы, затем грани. Все вершины одной сущности
            // посещаются подряд. Считаем её только при первой внутренней вершине.
            MeshIndex previous=~MeshIndex(0),count=0;
            stored_cells=0;
            offsets_.assign(rows+1,0);
            visit_geometry(part,frame,world,true,false,[&](MeshIndex n,MeshIndex id,Coordinate,Coordinate,double) {
                if (!g.inside(slot(n))) return;
                if (previous!=id) {
                    previous=id;
                    ++count;
                    if (id<topology.cell_count) ++stored_cells;
                }
                ++offsets_[slot(n)+1];
            });
            for(MeshIndex i=0;i<rows;++i) offsets_[i+1]+=offsets_[i];
            indices_.resize(offsets_.back());
            centers_.resize(count);
            previous=~MeshIndex(0);
            count=0;
            auto next=offsets_;
            // Записываем каждый нужный центр один раз. Порядок в строках
            // остаётся исходным, дополнительная таблица перенумерации не нужна.
            visit_geometry(part,frame,world,true,false,[&](MeshIndex n,MeshIndex id,Coordinate center,Coordinate,double) {
                if (!g.inside(slot(n))) return;
                if (previous!=id) {
                    previous=id;
                    centers_[count++]=center;
                }
                indices_[next[slot(n)]++]=count-1;
            });
        } else visit_geometry(part,frame,world,false,tetra_max,[&](MeshIndex n,MeshIndex,Coordinate,Coordinate,double length) {
            edge(slot(n),length);
        });
    } else {
        Processes::Messages outgoing(world.size);
        std::map<MeshIndex,MeshIndex> slots;
        const auto& ids=seam ? seam->ids : part.nodes;
        for(MeshIndex n=0;n<ids.size();++n) slots.emplace(ids[n],n);
        world.local([&]{
            // Добавляет одну геометрическую величину в сообщение владельцу узла.
            const auto send=[&](int owner,const Sample& entry) {
                mpi_records::pack(outgoing[owner],entry);
            };
            visit_geometry(part,frame,world,directed,tetra_max,[&](MeshIndex n,MeshIndex,Coordinate,Coordinate offset,double length){
                const auto slot=seam ? seam->node_dof[n] : n;
                // Для vol не храним и не пересылаем центры даже в первом внешнем ряду SLA.
                if (directed && !g.inside(slot)) return;
                // Высоты и рёбра можно сразу свести к одному максимуму в существующем массиве узлов.
                if (tetra_max) { edge(slot,length); return; }
                const int owner=seam ? seam->owners[slot] : part.node_owners[n];
                send(owner,{ids[slot],offset,length});
            });
            // Владельцу чужого узла посылаем один максимум со всего процесса.
            // Вклады собственных узлов уже лежат в length_, в том числе при периодической склейке.
            if (tetra_max) for (MeshIndex n=0;n<ids.size();++n) {
                const int owner=seam ? seam->owners[n] : part.node_owners[n];
                if (owner==world.rank || length_[n]==0.) continue;
                send(owner,{ids[n],{},length_[n]});
                length_[n]=0.;
            }
        });
        const auto incoming=world.exchange(outgoing);
        world.local([&]{
            std::vector<std::vector<Coordinate>> points(directed ? rows : 0);
            for (const auto& data:incoming)
                mpi_records::each<Sample,MeshError>(data,"SGS: incomplete node geometry",[&](const Sample& item) {
                    const auto n=slots.at(item.node);
                    if (directed) points[n].push_back(item.delta);
                    else edge(n,item.edge);
                });
            if (directed) {
                offsets_.push_back(0);
                for(const auto& row:points) {
                    centers_.insert(centers_.end(),row.begin(),row.end());
                    offsets_.push_back(centers_.size());
                }
            }
        });
    }
    g.centers=centers_.data();
    g.offsets=offsets_.data();
    g.indices=indices_.empty() ? nullptr : indices_.data();
    g.edge_length=length_.data();
    if (scale==Scale::Sla || scale==Scale::OmegaTilde) {
        bounds_.resize(rows);
        parallel_for(rows,[&](MeshIndex n) {
            const auto begin=offsets_[n],size=offsets_[n+1]-begin;
            if (size<5 || size>255) return;
            LongestPairs pairs;
            const auto list=g.points(n);
            for(unsigned i=1;i<size;++i) for(unsigned j=0;j<i;++j) {
                const auto d=list.point(i)-list.point(j);
                pairs.consider(i,j,dot3(d,d));
            }
            auto& bound=bounds_[n];
            bound.set_upper(pairs.square[4]);
            for(unsigned k=0;k<4;++k) {
                bound.left[k]=static_cast<unsigned char>(pairs.left[k]);
                bound.right[k]=static_cast<unsigned char>(pairs.right[k]);
            }
        });
        g.bounds=bounds_.data();
        directions_.resize(rows);
        g.directions=directions_.data();
    }
    if (compact) compact_centers(g,stored_cells);
}

// Присоединяет уже вычисленные геометрические данные блока. При смене сетки
// не повторяем обмен meshdec и не переносим в общий граф локальные номера ячеек.
void NodeScaleStorage::append(NodeScale& g,const NodeScale& source,MeshIndex base,MeshIndex rows) {
    g.active=true;
    if (source.zone || !zone_.empty()) {
        zone_.resize(base+rows,NodeScale::Zone::Inside);
        if (source.zone) std::copy_n(source.zone,rows,zone_.data()+base);
        g.zone=zone_.data();
    }
    if (source.edge_length) {
        length_.resize(base+rows);
        std::copy_n(source.edge_length,rows,length_.data()+base);
        g.edge_length=length_.data();
    }
    if (source.offsets) {
        // На целой сетке общий центр записываем один раз. В распределённой
        // раскладке уже получены координаты относительно узла, индексы не нужны.
        const auto first=centers_.size();
        const auto start=source.indices ? indices_.size() : first;
        offsets_.resize(base+1,start);
        for (MeshIndex i=0;i<rows;++i) offsets_.push_back(start+source.offsets[i+1]);
        const auto size=source.offsets[rows];
        MeshIndex count=size;
        if (source.indices) {
            count=0;
            for (MeshIndex k=0;k<size;++k) {
                const auto id=source.indices[k];
                count=std::max(count,id+1);
                indices_.push_back(first+id);
            }
        }
        if (count) centers_.insert(centers_.end(),source.centers,source.centers+count);
        g.centers=centers_.data();
        g.indices=indices_.empty()?nullptr:indices_.data();
        g.offsets=offsets_.data();
    }
    if (source.bounds) {
        bounds_.resize(base+rows);
        directions_.resize(base+rows);
        std::copy_n(source.bounds,rows,bounds_.data()+base);
        g.bounds=bounds_.data();
        g.directions=directions_.data();
    }
}

// На обычной сетке центр принадлежит многим узлам. Храним повторяющееся
// расположение номеров один раз. Порядок центров и их координаты сохраняются.
void NodeScaleStorage::compact_centers(NodeScale& g,MeshIndex cell_count) {
    if (indices_.empty() || centers_.size()>UINT32_MAX || indices_.size()>UINT32_MAX) return;
    const auto rows=offsets_.size()-1;
    const size_t before=(indices_.size()+offsets_.size())*sizeof(std::uint32_t);
    if (rows*sizeof(CenterAddress)>=before) return;
    std::unordered_multimap<std::uint64_t,std::uint32_t> registry;
    std::vector<CenterAddress> address(rows);
    std::vector<CenterPattern> patterns;
    std::vector<std::uint32_t> relative,row;
    for (MeshIndex n=0;n<rows;++n) {
        const auto begin=indices_.begin()+offsets_[n],end=indices_.begin()+offsets_[n+1];
        const auto face=std::lower_bound(begin,end,cell_count);
        const auto split=static_cast<std::uint32_t>(face-begin);
        const auto cell_base=begin!=face ? static_cast<std::uint32_t>(*begin) : 0u;
        const auto face_base=face!=end ? static_cast<std::uint32_t>(*face) : 0u;
        row.clear();
        std::uint64_t hash=split;
        for(auto p=begin;p!=end;++p) {
            const auto delta=static_cast<std::uint32_t>(*p)-(p<face ? cell_base : face_base);
            row.push_back(delta);
            hash=(hash^delta)*UINT64_C(1099511628211);
        }
        auto form=static_cast<std::uint32_t>(patterns.size());
        const auto candidates=registry.equal_range(hash);
        for(auto p=candidates.first;p!=candidates.second;++p) {
            const auto& candidate=patterns[p->second];
            if (candidate.cells==split && candidate.count==row.size() &&
                std::equal(row.begin(),row.end(),relative.begin()+candidate.first)) {
                form=p->second;
                break;
            }
        }
        if (form==patterns.size()) {
            patterns.push_back({static_cast<std::uint32_t>(relative.size()),split,static_cast<std::uint32_t>(row.size())});
            relative.insert(relative.end(),row.begin(),row.end());
            registry.emplace(hash,form);
            if (address.size()*sizeof(CenterAddress)+patterns.size()*sizeof(CenterPattern)
                +relative.size()*sizeof(std::uint32_t)>=before) return;
        }
        address[n]={cell_base,face_base,form};
    }
    address_.swap(address); patterns_.swap(patterns); relative_.swap(relative);
    g.address=address_.data(); g.patterns=patterns_.data(); g.relative=relative_.data();
    g.offsets=nullptr; g.indices=nullptr;
    std::vector<MeshIndex>().swap(offsets_);
    std::vector<MeshIndex>().swap(indices_);
}
}
}
