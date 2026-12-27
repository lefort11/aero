#include "../mesh/spatial_search.h"
#include "surface_sampling.h"
#include "../mesh/surface_geometry.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace aero {
namespace {
// Разбиение совпадает с геометрией медианного объёма: центр ячейки,
// центр грани и концы ребра. Значения во вспомогательных центрах — средние по вершинам.
bool cell_weights(const MeshPartition& part, MeshIndex id, Coordinate x, SurfaceStencil& result) {
    const auto mesh = part.mesh.view();
    const auto cell = mesh.cell(id);
    const auto nodes = cell.node_ids();
    const auto center = mean_point(mesh,nodes);
    const auto p = x-center;
    const double eps = surface_weight_tolerance();
    // Для одномерной сетки датчик лежит на самом отрезке, плоскости грани нет.
    if (mesh.dimension==1 && nodes.size==2) {
        const auto start=mesh.coordinate(nodes[0]);
        const auto edge=mesh.coordinate(nodes[1])-start;
        const double length2=dot3(edge,edge);
        if (!(length2>0.)) return false;
        const double t=dot3(x-start,edge)/length2;
        if (!(t>=-eps && t<=1.+eps) || coordinate_length((x-start)-edge*t)>eps*std::sqrt(length2)) return false;
        result.clear();
        if (t<1.) result.push_back({part.nodes[nodes[0]],std::min(1.,1.-t)});
        if (t>0.) result.push_back({part.nodes[nodes[1]],std::min(1.,t)});
        return true;
    }
    for (auto fid : cell.face_ids()) {
        const auto face = mesh.face_nodes(fid);
        const auto h = mesh.dimension == 3 ? mean_point(mesh,face)-center : Coordinate{};
        const MeshIndex edges = mesh.dimension == 3 ? face.size : 1;
        for (MeshIndex j=0; j<edges; ++j) {
            const auto a = face[j], b = face[(j+1)%face.size];
            const auto u = mesh.coordinate(a)-center, v = mesh.coordinate(b)-center;
            const auto normal = cross3(u,v);
            double wa, wb, wf = 0.;
            if (mesh.dimension == 3) {
                const double det = dot3(normal,h);
                if (!det) continue;
                spatial::edge_weights(p,u,v,h,det,wa,wb);
                wf = dot3(p,normal)/det;
            } else {
                const double det = dot3(normal,normal);
                if (!det || std::abs(dot3(p,normal)) > eps * std::sqrt(det) *
                    std::max(coordinate_length(u),coordinate_length(v))) continue;
                wa = dot3(cross3(p,v),normal)/det;
                wb = dot3(cross3(u,p),normal)/det;
            }
            const double wc = 1.-wa-wb-wf;
            if (!(wa >= -eps && wb >= -eps && wf >= -eps && wc >= -eps)) continue;
            result.clear();
            const double cell_share = std::max(0.,wc)/static_cast<double>(nodes.size);
            const double face_share = std::max(0.,wf)/static_cast<double>(face.size);
            double total = 0.;
            for (auto n : nodes) {
                double weight = cell_share;
                if (face_share && std::find(face.begin(),face.end(),n)!=face.end()) weight += face_share;
                if (n==a) weight += std::max(0.,wa);
                if (n==b) weight += std::max(0.,wb);
                if (weight) result.push_back({part.nodes[n],weight});
                total += weight;
            }
            for (auto& w : result) w.weight /= total;
            return true;
        }
    }
    return false;
}
}

// Строит индекс ячеек, у которых первый узел принадлежит процессу rank.
SurfaceLocator::SurfaceLocator(const MeshPartition& part, int rank) : part_(part) {
    const auto mesh = part.mesh.view();
    for (MeshIndex id=0;id<mesh.cell_count;++id) {
        const auto nodes = mesh.cell(id).node_ids();
        if (part.node_owners[nodes[0]] != rank) continue;
        Box box{mesh.coordinate(nodes[0]),mesh.coordinate(nodes[0])};
        for (auto n:nodes) spatial::include(box.lo,box.hi,mesh.coordinate(n));
        cells_.push_back({id,box});
    }
    if (!cells_.empty()) build(0,cells_.size());
}

// Делит диапазон ячеек по координате и возвращает индекс созданной ветви.
size_t SurfaceLocator::build(size_t begin, size_t end) {
    Box box=cells_[begin].box;
    for (size_t i=begin+1;i<end;++i)
        spatial::expand(box.lo,box.hi,cells_[i].box.lo,cells_[i].box.hi);
    const size_t index=tree_.size();
    tree_.push_back({box,begin,end,0,0});
    if (end-begin>8) {
        const auto middle=spatial::split(cells_.begin()+begin,cells_.begin()+end,box);
        const size_t mid=static_cast<size_t>(middle-cells_.begin());
        const auto left=build(begin,mid), right=build(mid,end);
        tree_[index].left=left;
        tree_[index].right=right;
    }
    return index;
}

// Отбрасывает неподходящие ветви и сохраняет лучшую ячейку с весами.
void SurfaceLocator::search(size_t index, Coordinate point, MeshIndex& best, SurfaceStencil& weights) const {
    const auto inside=[&](const Box& box) {
        for (unsigned d=0;d<3;++d) {
            const double tol=32*std::numeric_limits<double>::epsilon()*
                std::max(std::abs(box.lo[d]),std::abs(box.hi[d]));
            if (point[d]<box.lo[d]-tol || point[d]>box.hi[d]+tol) return false;
        }
        return true;
    };
    const auto& branch=tree_[index];
    if (!inside(branch.box)) return;
    if (branch.left) {
        search(branch.left,point,best,weights);
        search(branch.right,point,best,weights);
        return;
    }
    for (size_t i=branch.begin;i<branch.end;++i) {
        const auto& entry=cells_[i];
        const auto id=part_.cells.empty()?entry.cell:part_.cells[entry.cell];
        if (id<best && inside(entry.box) && cell_weights(part_,entry.cell,point,weights)) best=id;
    }
}

// Ищет точку на разделе и возвращает исходный номер выбранной ячейки.
MeshIndex SurfaceLocator::locate(Coordinate point, SurfaceStencil& weights) const {
    MeshIndex best=~MeshIndex(0);
    if (!tree_.empty()) search(0,point,best,weights);
    return best;
}
}
