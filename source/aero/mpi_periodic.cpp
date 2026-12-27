#include "mpi_periodic_detail.h"
#include <limits>

namespace aero {
using namespace periodic_mpi;
namespace {
// Ключ периодического ребра, ссылки на концы и вектор площади.
struct EdgeData {
    // Ключ для объединения периодических образов ребра.
    Key key;
    // Концы ребра с принадлежностью процессам.
    Ref a, b;
    // Ориентированная площадь ребра.
    Coordinate area;
};
// Участник группы периодических рёбер и направление исходного ребра.
struct Member {
    // Связь с исходным ребром.
    EdgeData edge;
    // Направление для согласования ориентаций.
    Coordinate direction;
};
// Объём и характерная высота исходного узла у его представителя.
struct Volume {
    // Ссылка на узел с владельцем.
    Ref node;
    // Номер узла до склейки.
    Id original;
    // Мера контрольного объёма и характерная высота.
    double value, height;
};
// Фрагмент внешней площадки с порядком сборки, участком и геометрией.
struct Piece {
    // Ключ воспроизводимого порядка площадок.
    Key order;
    // Принадлежность площадки узлу.
    Ref node;
    // Индекс физического патча.
    Id patch;
    // Вектор площади и координаты площадки.
    Coordinate area, position;
};

// Упаковывает ключ, концы и площадь периодического ребра в сообщение.
void put_edge(std::string& s, const EdgeData& e) {
    put(s, e.key);
    put(s, e.a);
    put(s, e.b);
    put(s, e.area);
}
// Восстанавливает периодическое ребро из сообщения.
EdgeData read_edge(Reader& r) {
    return {r.key(), r.ref(), r.ref(), r.point()};
}

// Находит представителей узлов с учётом периодических связей MPI.
std::vector<Ref> node_representatives(const MeshPartition& part, const Labels& labels, const Processes& w) {
    std::vector<Ref> result;
    Messages replies;
    exchange(w,
        [&](Messages& out) {
            result.resize(part.nodes.size());
            replies.resize(w.size);
            for (Id i = 0; i < part.nodes.size(); ++i) {
                const Ref n = vertex(part, i);
                if (n.rank == w.rank)
                    result[i] = representative(labels, n);
                else {
                    put(out[n.rank], i);
                    put(out[n.rank], n.key);
                }
            }
        },
        [&](Reader& r, int peer) {
            const Id i = r.id();
            const Key key = r.key();
            put(replies[peer], i);
            put(replies[peer], representative(labels, {key, w.rank}));
        });
    exchange_replies(w, replies, [&](Reader& r, int) {
            const Id i = r.id();
            result.at(i) = r.ref();
        });
    return result;
}

// Собирает рёбра подобласти в нумерации периодических представителей.
std::vector<EdgeData> collect_edges(const MeshPartition& part, CvView cv, const Labels& labels,
                                    const std::vector<Ref>& nodes, const Processes& w, const FaceChecks& checks) {
    const auto m = part.mesh.view();
    std::map<Key, std::vector<Member>> groups;
    std::vector<EdgeData> incident;
    checks.exchange_geometry(w,cv,nullptr,
        [&](Messages& out) {
            if (w.size==1) incident.reserve(m.edge_count);
            for (Id e = 0; e < m.edge_count; ++e) {
                const Id a = m.edge_begin[e], b = m.edge_end[e];
                if (part.node_owners[a] != w.rank)
                    continue;
                const Key key = {part.nodes[a], part.nodes[b]};
                const auto it = labels.find(key);
                if (it == labels.end())
                    continue;
                auto& s = out[it->second.rank];
                put(s, it->second.key);
                put_edge(s, {key, nodes[a], nodes[b], point(cv.edge_areas[e])});
                put(s, (m.coordinate(b) - m.coordinate(a)));
            }
        },
        [&](Reader& r, int) {
            const Key root = r.key();
            groups[root].push_back({read_edge(r), r.point()});
        });
    exchange(
        w,
        [&](Messages& out) {
            // Направляет собранный периодический вклад процессу-владельцу.
            const auto deliver = [&](const EdgeData& e) {
                if (e.a.rank == w.rank || e.b.rank == w.rank)
                    incident.push_back(e);
                if (e.a.rank != w.rank)
                    put_edge(out[e.a.rank], e);
                if (e.b.rank != w.rank && e.a.rank != e.b.rank)
                    put_edge(out[e.b.rank], e);
            };
            for (Id e = 0; e < m.edge_count; ++e) {
                const Id a = m.edge_begin[e], b = m.edge_end[e];
                const Key key = {part.nodes[a], part.nodes[b]};
                if (part.node_owners[a] == w.rank && !labels.count(key))
                    deliver({key, nodes[a], nodes[b], point(cv.edge_areas[e])});
            }
            for (auto& kv : groups) {
                auto& members = kv.second;
                std::sort(members.begin(), members.end(),
                          [](const Member& a, const Member& b) { return a.edge.key < b.edge.key; });
                EdgeData e = members.front().edge;
                if (e.key != kv.first)
                    throw MeshError("periodic: missing representative edge");
                e.area = {{0, 0, 0}};
                const Coordinate dir = members.front().direction;
                for (const auto& member : members) {
                    // Если периодическое ребро замкнулось на себя, номеров концов недостаточно для определения направления.
                    const bool forward = coordinate_length(member.direction - dir) <= coordinate_length(member.direction + dir);
                    e.area = forward ? (e.area + member.edge.area) : (e.area - member.edge.area);
                }
                deliver(e);
            }
        },
        [&](Reader& r, int) { incident.push_back(read_edge(r)); });
    return incident;
}
// Отдельный буфер нужен только для копий шва на нескольких рангах.
// Сами представители и все внутренние узлы уже имеют объёмы в cv.
std::vector<Volume> collect_copies(const MeshPartition& part, CvView cv, const std::vector<Ref>& nodes,
                                    const Processes& w) {
    std::vector<Volume> volumes;
    if (w.size==1) return volumes;
    exchange(
        w,
        [&](Messages& out) {
            for (Id i = 0; i < nodes.size(); ++i)
                if (part.node_owners[i] == w.rank && part.nodes[i]!=nodes[i].key.first) {
                    const Volume v = {nodes[i], part.nodes[i], cv.volumes[i], cv.min_heights[i]};
                    if (v.node.rank == w.rank)
                        volumes.push_back(v);
                    else {
                        auto& s = out[v.node.rank];
                        put(s, v.node);
                        put(s, v.original);
                        put_real(s, v.value);
                        put_real(s, v.height);
                    }
                }
        },
        [&](Reader& r, int) { volumes.push_back({r.ref(), r.id(), r.real(), r.real()}); });
    return volumes;
}

// Швы уходят во внутренние потоки. Физические площадки пересылаем владельцам оставшихся степеней свободы.
std::vector<Piece> collect_physical_boundary(const MeshPartition& part, CvView cv,
                                             const std::vector<Ref>& nodes,
                                             const std::vector<PeriodicPair>& pairs, const Processes& w) {
    std::vector<Piece> boundary;
    exchange(
        w,
        [&](Messages& out) {
            std::set<std::string> paired;
            for (const auto& p : pairs) {
                paired.insert(p.patch);
                paired.insert(p.pair);
            }
            const auto m = part.mesh.view();
            Id k = 0;
            for (Id b = 0; b < m.boundary_face_count; ++b) {
                const Id patch = m.boundary_patch[b];
                const auto corners = m.face_nodes(m.boundary_faces[b]);
                if (patch < part.physical_patches && !paired.count(part.mesh.data().patch_names[patch]))
                    for (Id j = 0; j < corners.size; ++j) {
                        const Id n = corners[j];
                        if (part.node_owners[n] != w.rank)
                            continue;
                        const Piece piece = {
                            {part.boundary_order[b], j}, nodes[n], patch, point(cv.boundary[k + j].area), m.coordinate(n)};
                        if (piece.node.rank == w.rank)
                            boundary.push_back(piece);
                        else {
                            auto& s = out[piece.node.rank];
                            put(s, piece.order);
                            put(s, piece.node);
                            put(s, patch);
                            put(s, piece.area);
                            put(s, piece.position);
                        }
                    }
                // В двойственной сетке площадки следуют в порядке узлов граней, включая швы.
                k += corners.size;
            }
        },
        [&](Reader& r, int) { boundary.push_back({r.key(), r.ref(), r.id(), r.point(), r.point()}); });
    return boundary;
}

// Заполняет номера и владельцев узлов grid. Без разбиения все представители
// уже идут в порядке исходных номеров. В MPI добавляем также удалённые концы
// рёбер, полученных от других процессов после объединения шва.
void number_nodes(const MeshPartition& part,const std::vector<Ref>& nodes,
                  const std::vector<EdgeData>& edges,int ranks,PeriodicPartition& grid) {
    if (ranks==1) {
        grid.ids.reserve(nodes.size());
        for (Id i=0; i<nodes.size(); ++i)
            if (part.nodes[i]==nodes[i].key.first) grid.ids.push_back(part.nodes[i]);
        grid.owners.assign(grid.ids.size(),0);
        return;
    }
    std::map<Id,int> needed;
    for (Ref n:nodes) needed.emplace(n.key.first,n.rank);
    for (const auto& e:edges) {
        needed.emplace(e.a.key.first,e.a.rank);
        needed.emplace(e.b.key.first,e.b.rank);
    }
    grid.ids.reserve(needed.size());
    grid.owners.reserve(needed.size());
    for (const auto& n:needed) {
        grid.ids.push_back(n.first);
        grid.owners.push_back(n.second);
    }
}
}

// Сопоставляет сетку part по парам pairs и получает от владельцев номера
// представителей ореола. checks понадобится только при проверке площадок.
PeriodicLinks periodic_mpi::prepare_periodic(const MeshPartition& part,const std::vector<PeriodicPair>& pairs,
                                             const Processes& world,FaceChecks& checks) {
    PeriodicLinks links;
    links.labels=match_periodic(part,pairs,world,checks);
    links.nodes=node_representatives(part,links.labels,world);
    return links;
}

// Применяет подготовленные связи к площадкам и объёмам единственного обхода ячеек.
PeriodicPartition periodic_mpi::partition_periodic(const MeshPartition& part, CvView cv,
        const std::vector<PeriodicPair>& pairs, const Processes& w, const PeriodicLinks& links, const FaceChecks& checks) {
    const auto& nodes=links.nodes;
    auto edges = collect_edges(part, cv, links.labels, nodes, w, checks);
    auto copies = collect_copies(part, cv, nodes, w);
    auto boundary = collect_physical_boundary(part, cv, nodes, pairs, w);
    PeriodicPartition grid;
    w.local([&] {
        number_nodes(part,nodes,edges,w.size,grid);
        // Переводит глобальную периодическую сущность в локальную нумерацию.
        const auto local = [&](Ref n) -> Id {
            const auto it = std::lower_bound(grid.ids.begin(), grid.ids.end(), n.key.first);
            if (it == grid.ids.end() || *it != n.key.first)
                throw MeshError("periodic: missing local node");
            return static_cast<Id>(it - grid.ids.begin());
        };
        grid.node_dof.resize(nodes.size());
        grid.volumes.resize(grid.ids.size());
        grid.min_heights.assign(grid.ids.size(), std::numeric_limits<double>::max());
        // При нумерации сразу записываем объёмы, не создавая копию массива всей сетки.
        // Представитель всегда имеет наименьший исходный номер. На одном процессе
        // все остальные вклады уже следуют за ним в порядке исходных узлов.
        const auto add = [&](Id node, double volume, double height) {
            grid.volumes[node] += volume;
            grid.min_heights[node] = std::min(grid.min_heights[node], height);
        };
        for (Id i=0; i<nodes.size(); ++i) {
            const Id slot = local(nodes[i]);
            grid.node_dof[i] = slot;
            if (w.size==1 || (part.node_owners[i]==w.rank && part.nodes[i]==nodes[i].key.first))
                add(slot,cv.volumes[i],cv.min_heights[i]);
        }
        // Углы нескольких швов могут получать вклады с разных рангов.
        // Сохраняем тот же порядок сложения, что и на одном процессе.
        std::sort(copies.begin(), copies.end(),
                  [](const Volume& a, const Volume& b) { return a.original < b.original; });
        for (const auto& v : copies)
            add(local(v.node),v.value,v.height);
        std::sort(edges.begin(), edges.end(),
                  [](const EdgeData& a, const EdgeData& b) { return a.key < b.key; });
        grid.edges.reserve(edges.size());
        for (const auto& e : edges)
            grid.edges.push_back({local(e.a), local(e.b), vector(e.area), e.key});
        std::sort(boundary.begin(), boundary.end(),
                  [](const Piece& a, const Piece& b) { return a.order < b.order; });
        grid.boundary.reserve(boundary.size());
        for (const auto& p : boundary)
            grid.boundary.push_back({local(p.node), p.order.first, p.patch, vector(p.area), p.position});
    });
    return grid;
}
}
