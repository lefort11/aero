#include "../mesh/spatial_search.h"
#include "periodic_geometry.h"
#include "../mesh/disjoint_set.h"
#include "../parallel/parallel_for.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>

namespace aero {
namespace {
using Id = MeshIndex;
using Ids = std::vector<Id>;
// Преобразует координаты в геометрический вектор контрольного объёма.
Coordinate vector_of(CvVector v) {
    return {{v.x, v.y, v.z}};
}
// Для каждой группы периодических копий представителем служит узел или ребро с наименьшим номером.
using Groups=DisjointSet<Id,true>;
// Узлы, грани и рёбра одного участка для периодического сопоставления.
struct Patch {
    // Узлы периодического патча.
    std::set<Id> nodes;
    // Поиск грани по набору узлов.
    std::map<Ids, Id> faces;
    // Индекс площадки в порядке внешних граней и вершин до построения объёмов.
    std::map<std::pair<Id,Id>,Id> slots;
    // Поиск ребра по паре концов.
    std::map<std::pair<Id, Id>, Id> edges;
};
// Добавляет грань и её связность в описание периодического участка.
void add_face(Patch& patch, MeshFace f, Id start) {
    const MeshIndexSpan nodes = f.node_ids();
    Ids key(nodes.begin(), nodes.end());
    patch.nodes.insert(key.begin(), key.end());
    std::sort(key.begin(), key.end());
    patch.faces[key] = f.id();
    for (Id j=0; j<nodes.size; ++j)
        patch.slots[{f.id(),nodes[j]}]=start+j;
    for (Id j = 0; j < f.edge_count(); ++j)
        patch.edges[std::minmax(nodes[j], nodes[(j + 1) % nodes.size])] = f.edge_id(j);
}
// Сопоставляет узлы сопряжённых участков после геометрического сдвига.
std::map<Id, Id> match_nodes(MeshView m, const Patch& a, const Patch& b, Coordinate shift, double tol,
                             const std::string& label) {
    if (a.nodes.empty() || a.nodes.size() != b.nodes.size() || a.faces.size() != b.faces.size())
        throw MeshError(label + "different patch sizes or empty patch");
    // Широкая координатная ось лучше всего разделяет узлы в одномерном поисковом индексе.
    Coordinate low = m.coordinate(*b.nodes.begin()), high = low;
    spatial::NodeIndex index;
    index.build(m,b.nodes,low,high);
    std::map<Id, Id> matches;
    std::set<Id> used;
    const Ids sources(a.nodes.begin(), a.nodes.end());
    Ids partners(sources.size());
    parallel_for(sources.size(), [&](size_t k) {
        const Id n = sources[k];
        bool found = false;
        const Coordinate wanted = m.coordinate(n) + shift;
        // Сначала отбираем кандидатов по одной оси, затем проверяем полное расстояние.
        index.nearby(m,wanted,tol,[&](Id node,double distance) {
            if (distance>tol) return;
            if (found) throw MeshError(label + "ambiguous match at node " + std::to_string(n));
            partners[k]=node;
            found=true;
        });
        if (!found)
            throw MeshError(label + "unmatched node " + std::to_string(n));
    });
    // Два исходных узла не могут претендовать на одну и ту же копию.
    for (size_t k = 0; k < sources.size(); ++k) {
        if (!used.insert(partners[k]).second)
            throw MeshError(label + "ambiguous match at node " + std::to_string(sources[k]));
        matches.emplace(sources[k], partners[k]);
    }
    return matches;
}

// Пара площадок для проверки геометрии после обхода ячеек.
struct AreaPair {
    Id first, second; // Места площадок в исходной граничной таблице.
};
// Объединяет узлы и при необходимости рёбра, а в checks сохраняет пары площадок.
void join_patch_topology(const Patch& a, const Patch& b, const std::map<Id, Id>& match,
                         std::vector<AreaPair>& checks, const std::string& label,
                         Groups& nodes, Groups* edges) {
    for (const auto& n : match)
        nodes.join(n.first, n.second);
    // У грани порядок обхода может отличаться. Ищем её по отсортированному набору узлов.
    for (const auto& face : a.faces) {
        Ids key;
        for (Id n : face.first)
            key.push_back(match.at(n));
        std::sort(key.begin(), key.end());
        const auto found = b.faces.find(key);
        if (found == b.faces.end())
            throw MeshError(label + "unmatched face " + std::to_string(face.second));
        for (Id n : face.first)
            checks.push_back({a.slots.at({face.second,n}),b.slots.at({found->second,match.at(n)})});
    }
    // Для каждого ребра объединяем и его образ. Знак площади определим при сборке.
    for (const auto& edge : a.edges) {
        auto found = b.edges.find(std::minmax(match.at(edge.first.first), match.at(edge.first.second)));
        if (found == b.edges.end())
            throw MeshError(label + "unmatched edge " + std::to_string(edge.second));
        if (edges) edges->join(edge.second, found->second);
    }
}
}
// Выбирает геометрический допуск сопоставления периодических участков.
double periodic_detail::match_tolerance(const std::vector<PeriodicPair>& pairs, double tol) {
    if (pairs.empty() || !std::isfinite(tol) || tol < 0)
        throw MeshError("invalid periodic pairs or tolerance");
    double shortest = std::numeric_limits<double>::max();
    for (const auto& p : pairs) {
        const double L = coordinate_length(p.translation);
        if (!(L > 0) || !std::isfinite(L))
            throw MeshError("invalid periodic translation");
        shortest = std::min(shortest, L);
    }
    if (!tol)
        tol = shortest * 1e-10;
    if (!(tol > 0 && tol < 0.5 * shortest))
        throw MeshError("unresolved periodic translation");
    return tol;
}
// Проверяет согласованность площадей сопряжённых периодических граней.
bool periodic_detail::compatible_areas(const Coordinate& a, const Coordinate& b) {
    return coordinate_length(a + b) <= 1e-8 * std::max(coordinate_length(a), coordinate_length(b));
}
namespace {
// По координатам mesh и допуску tol заполняет отображение dof до обхода ячеек.
// Возвращает число общих узлов. Во временных таблицах остаются только
// номера парных площадок checks, имена швов paired и нужные оператору группы edges.
Id match_topology(const Mesh& mesh,const std::vector<PeriodicPair>& pairs,double tol,
                  Ids& dof,Groups* edges,std::set<std::string>& paired,std::vector<AreaPair>& checks) {
    const MeshView m=mesh.view();
    std::map<std::string, Patch> patches;
    for (const PeriodicPair& p : pairs) {
        if (!paired.insert(p.patch).second || !paired.insert(p.pair).second)
            throw MeshError("repeated periodic patch: " + p.patch + " / " + p.pair);
    }
    Id start=0;
    for (Id k = 0; k < m.boundary_face_count; ++k) {
        const std::string& name = mesh.data().patch_names[m.boundary_patch[k]];
        const auto face=m.face(m.boundary_faces[k]);
        if (paired.count(name)) add_face(patches[name],face,start);
        start+=face.node_ids().size;
    }
    Groups nodes(m.node_count);
    for (const PeriodicPair& p : pairs) {
        const Patch &a = patches[p.patch], &b = patches[p.pair];
        const std::string label = "periodic " + p.patch + " -> " + p.pair + ": ";
        auto match=match_nodes(m,a,b,p.translation,tol,label);
        join_patch_topology(a,b,match,checks,label,nodes,edges);
    }
    // Представитель имеет минимальный номер и уже встречался при обходе копии.
    dof.resize(m.node_count);
    Id count=0;
    for (Id n=0; n<m.node_count; ++n) {
        const Id root=nodes.root(n);
        dof[n]=root==n ? count++ : dof[root];
    }
    return count;
}

// Один раз строит исходную геометрию сетки mesh и, если нужны, части pieces.
// Проверяет швы pairs и складывает объёмы в порядке исходных узлов. Для PG
// достаточно dof и volumes, обычному оператору нужны также edges и paired.
std::unique_ptr<MedianDual> build_dual(const Mesh& mesh,const std::vector<PeriodicPair>& pairs,
        double tol,Ids& dof,std::vector<double>& volumes,MedianPieces* pieces,
        Groups* edges,std::set<std::string>& paired) {
    std::vector<AreaPair> checks;
    const Id count=match_topology(mesh,pairs,tol,dof,edges,paired,checks);
    std::unique_ptr<MedianDual> dual(new MedianDual(mesh,nullptr,pieces));
    const auto cv=dual->view();
    for (const auto& pair:checks) {
        const auto& a=cv.boundary[pair.first];
        const auto& b=cv.boundary[pair.second];
        if (!periodic_detail::compatible_areas(vector_of(a.area),vector_of(b.area)))
            throw MeshError("periodic " + mesh.data().patch_names[a.patch] + " -> " +
                mesh.data().patch_names[b.patch] + ": incompatible area at face " + std::to_string(a.face));
    }
    volumes.assign(count,0.);
    for (Id n=0; n<cv.node_count; ++n) volumes[dof[n]]+=cv.volumes[n];
    return dual;
}
}

// Полный архив PG использует те же пары и объёмы, но обходит исходные площадки.
std::unique_ptr<MedianDual> periodic_detail::build_pg_dual(const Mesh& mesh,
        const std::vector<PeriodicPair>& pairs,MedianPieces& pieces,Ids& dof,std::vector<double>& volumes) {
    std::set<std::string> paired;
    return build_dual(mesh,pairs,match_tolerance(pairs),dof,volumes,&pieces,nullptr,paired);
}

// Строит периодические связи, затем геометрию и внутренние рёбра оператора.
PeriodicDomain::PeriodicDomain(const Mesh& mesh, const std::vector<PeriodicPair>& pairs, double tol)
    : mesh_(mesh), tolerance_(periodic_detail::match_tolerance(pairs, tol)) {
    const MeshView m = mesh.view();
    std::set<std::string> paired;
    Groups edges(m.edge_count);
    const auto dual=build_dual(mesh,pairs,tolerance_,node_dof_,volumes_,nullptr,&edges,paired);
    const auto cv=dual->view();
    Ids edge_index(m.edge_count);
    for (Id e = 0; e < m.edge_count; ++e) {
        const Id root = edges.root(e);
        if (root == e) {
            edge_index[e] = edges_.size();
            edges_.push_back({node_dof_[m.edge_begin[e]], node_dof_[m.edge_end[e]], e, {}});
        }
        PeriodicEdge& entry = edges_[edge_index[root]];
        // Направление сохраняется и у ребра, оба конца которого периодичность свела к одному узлу.
        const Coordinate d = m.coordinate(m.edge_end[e]) - m.coordinate(m.edge_begin[e]);
        const Coordinate ref = m.coordinate(m.edge_end[root]) - m.coordinate(m.edge_begin[root]);
        const int sign = coordinate_length(d - ref) <= coordinate_length(d + ref) ? 1 : -1;
        entry.area.x += sign * cv.edge_areas[e].x;
        entry.area.y += sign * cv.edge_areas[e].y;
        entry.area.z += sign * cv.edge_areas[e].z;
    }
    // После склейки швы стали внутренними. В граничный поток попадут только физические границы.
    for (Id k = 0; k < cv.boundary_count; ++k) {
        CvBoundary piece = cv.boundary[k];
        if (paired.count(mesh.data().patch_names[piece.patch]))
            continue;
        piece.node = node_dof_[piece.node];
        boundary_.push_back(piece);
    }
}
// Возвращает невладеющее представление склеенной периодической геометрии.
PeriodicView PeriodicDomain::view() const {
    return {volumes_.size(),  edges_.size(),   boundary_.size(), node_dof_.size(),
            node_dof_.data(), volumes_.data(), edges_.data(),    boundary_.data()};
}
} // namespace aero
