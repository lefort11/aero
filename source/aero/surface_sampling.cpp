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
    const double eps = 128 * std::numeric_limits<double>::epsilon();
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
                wa = dot3(p,cross3(v,h))/det;
                wb = dot3(p,cross3(h,u))/det;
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

SurfaceLocator::SurfaceLocator(const MeshPartition& part, int rank) : part_(part) {
    const auto mesh = part.mesh.view();
    for (MeshIndex id=0;id<mesh.cell_count;++id) {
        const auto nodes = mesh.cell(id).node_ids();
        if (part.node_owners[nodes[0]] != rank) continue;
        Box box{mesh.coordinate(nodes[0]),mesh.coordinate(nodes[0])};
        for (auto n:nodes) for (unsigned d=0;d<3;++d) {
            const double x=mesh.coordinate(n)[d];
            box.lo[d]=std::min(box.lo[d],x);
            box.hi[d]=std::max(box.hi[d],x);
        }
        cells_.push_back({id,box});
    }
    if (!cells_.empty()) build(0,cells_.size());
}

size_t SurfaceLocator::build(size_t begin, size_t end) {
    Box box=cells_[begin].box;
    for (size_t i=begin+1;i<end;++i) for (unsigned d=0;d<3;++d) {
        box.lo[d]=std::min(box.lo[d],cells_[i].box.lo[d]);
        box.hi[d]=std::max(box.hi[d],cells_[i].box.hi[d]);
    }
    const size_t index=tree_.size();
    tree_.push_back({box,begin,end,0,0});
    if (end-begin>8) {
        const auto extent=box.hi-box.lo;
        const auto axis=std::max_element(extent.begin(),extent.end())-extent.begin();
        const size_t mid=begin+(end-begin)/2;
        std::nth_element(cells_.begin()+begin,cells_.begin()+mid,cells_.begin()+end,
            [axis](const Entry& a,const Entry& b) {
                return a.box.lo[axis]+a.box.hi[axis] < b.box.lo[axis]+b.box.hi[axis];
            });
        const auto left=build(begin,mid), right=build(mid,end);
        tree_[index].left=left;
        tree_[index].right=right;
    }
    return index;
}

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

MeshIndex SurfaceLocator::locate(Coordinate point, SurfaceStencil& weights) const {
    MeshIndex best=~MeshIndex(0);
    if (!tree_.empty()) search(0,point,best,weights);
    return best;
}
}
