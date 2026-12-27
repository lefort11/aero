#include "wall_search.h"
#include "../mesh/turn.h"
#include <memory>
#include "../parallel/parallel_for.h"
#include <algorithm>
#include <cstring>
#include <limits>

namespace aero {
namespace turbulence {
namespace {
// Треугольник стенки; совпавшие вершины представляют отрезок или точку.
struct Face {
    // Вершины геометрической грани стенки.
    Coordinate a, b, c;
}; // Повтор вершины обозначает отрезок или точку в 2D и 1D.
// Вычисляет квадрат расстояния точки до отрезка стенки.
double segment(Coordinate x, Coordinate a, Coordinate b) {
    const auto edge = b - a;
    const double length = dot3(edge, edge);
    const double t = length ? std::max(0., std::min(1., dot3(x - a, edge) / length)) : 0.;
    const auto dx = x - a - edge * t;
    return dot3(dx, dx);
}
// Вычисляет квадрат расстояния точки до граничного треугольника или его вырожденного случая.
double squared_distance(Coordinate p, const Face &f) {
    // Если проекция лежит внутри треугольника, ближайшая точка находится в его плоскости.
    const auto e = f.b - f.a, h = f.c - f.a, x = p - f.a;
    const double ee = dot3(e, e), hh = dot3(h, h), eh = dot3(e, h), xe = dot3(x, e), xh = dot3(x, h);
    const double det = ee * hh - eh * eh;
    if (det > 0.) {
        const double s = (hh * xe - eh * xh) / det, t = (ee * xh - eh * xe) / det;
        if (s >= 0. && t >= 0. && s + t <= 1.) {
            const auto d = x - e * s - h * t;
            return dot3(d, d);
        }
    }
    return std::min(segment(p, f.a, f.b), std::min(segment(p, f.b, f.c), segment(p, f.c, f.a)));
}
// Дерево ограничивающих параллелепипедов строим один раз. При поиске отбрасываем
// целую ветвь, если до её ближайшей точки дальше, чем до уже найденной стенки.
struct WallTree {
    // Узел дерева ограничивающих параллелепипедов для поиска ближайшей стенки.
    struct Box {
        // Координатные границы узла дерева поиска.
        Coordinate lo, hi;
        // Диапазон граней и индексы двух дочерних узлов.
        size_t first, end, left, right;
    };
    // Геометрия стенок для поиска минимального расстояния.
    std::vector<Face> faces;
    // Узлы дерева ограничивающих параллелепипедов.
    std::vector<Box> boxes;
    // Рекурсивно строит дерево ограничивающих объёмов набора стеночных граней.
    size_t build(size_t first, size_t end) {
        Box box{faces[first].a, faces[first].a, first, end, 0, 0};
        for (size_t j = first; j < end; ++j)
            for (auto p : {faces[j].a, faces[j].b, faces[j].c})
                for (unsigned k = 0; k < 3; ++k) {
                    box.lo[k] = std::min(box.lo[k], p[k]);
                    box.hi[k] = std::max(box.hi[k], p[k]);
                }
        size_t i = boxes.size();
        boxes.push_back(box);
        if (end - first > 8) {
            auto span = box.hi - box.lo;
            const size_t k = static_cast<size_t>(std::max_element(span.begin(), span.end()) - span.begin());
            const size_t mid = first + (end - first) / 2;
            std::nth_element(faces.begin() + first, faces.begin() + mid, faces.begin() + end,
                             [&](const Face &a, const Face &b) {
                                 return a.a[k] + a.b[k] + a.c[k] < b.a[k] + b.b[k] + b.c[k];
                             });
            const auto left = build(first, mid), right = build(mid, end);
            boxes[i].left = left;
            boxes[i].right = right;
        }
        return i;
    }
    // Вычисляет нижнюю оценку квадрата расстояния до ограничивающего объёма.
    static double lower(const Coordinate& lo, const Coordinate& hi, Coordinate p) {
        double d = 0.;
        for (unsigned k = 0; k < 3; ++k) {
            const double x = std::max(0., std::max(lo[k] - p[k], p[k] - hi[k]));
            d += x * x;
        }
        return d;
    }
    // Ищет ближайший участок стенки по дереву ограничивающих объёмов.
    double nearest(size_t i, Coordinate p, double best) const {
        const auto &b = boxes[i];
        if (!b.left) {
            for (size_t j = b.first; j < b.end; ++j)
                best = std::min(best, squared_distance(p, faces[j]));
        } else {
            size_t a = b.left, c = b.right;
            double near_a = lower(boxes[a].lo, boxes[a].hi, p);
            double near_c = lower(boxes[c].lo, boxes[c].hi, p);
            if (near_c < near_a) {
                std::swap(a,c);
                std::swap(near_a,near_c);
            }
            if (near_a < best) best = nearest(a,p,best);
            if (near_c < best) best = nearest(c,p,best);
        }
        return best;
    }
};

// Преобразуем только точку запроса. Для всех образов используется одно
// дерево границы, в том числе при поиске ближайшей стенки на соседнем ранге.
struct WallImage {
    Coordinate shift{}; // Вектор переноса либо центр вращения в осях сетки.
    rotation::Turn turn{}; // Единичный поворот задаётся нулевой осью.

    // Возвращает положение точки p в системе поиска исходного сектора.
    Coordinate operator()(Coordinate p) const {
        if (turn.cosine==0. && turn.sine==0.) return p+shift;
        auto relative=p-shift;
        turn.apply(3,relative.begin());
        return shift+relative;
    }
};

// Проверяет все образы узла по местному дереву. Возвращает квадрат расстояния.
double local_distance(const WallTree& tree, Coordinate point, const std::vector<WallImage>& shifts) {
    double best = std::numeric_limits<double>::infinity();
    if (!tree.faces.empty())
        for (auto s : shifts)
            best = tree.nearest(0, s(point), best);
    return best;
}

// Запрос уже содержит периодический сдвиг, номер образа получателю не нужен.
struct Query {
    Coordinate point; // Координаты образа узла.
    double best; // Верхняя оценка квадрата расстояния.
};

// Считывает запись из байтового пакета без предположений о выравнивании.
template<class T> T read_record(const std::string& packet, size_t index) {
    T value;
    std::memcpy(&value, packet.data() + index * sizeof(T), sizeof(T));
    return value;
}

// Объединяет запросы по получателю. Индексы узлов остаются только у отправителя.
struct Queries {
    Processes::Messages packets; // Запросы к каждому владельцу дерева.
    std::vector<std::vector<size_t>> indices; // Индексы узлов в порядке ожидаемых ответов.

    // Выделяет по одному буферу на ранг.
    void prepare(int ranks) {
        packets.resize(ranks);
        indices.resize(ranks);
    }

    // Запоминает координаты запроса и место для последующего уточнения минимума.
    void add(int rank, size_t node, const Query& query) {
        packets[rank].append(reinterpret_cast<const char*>(&query), sizeof(query));
        indices[rank].push_back(node);
    }

    // Возвращает по одному числу на запрос, в исходном порядке.
    void execute(const WallTree& tree, const Processes& world, std::vector<double>& best) {
        const bool sent = std::any_of(packets.begin(), packets.end(),
                                     [](const std::string& packet) { return !packet.empty(); });
        if (!world.sum(sent)) return;
        {
            const auto incoming = world.exchange(packets);
            world.local([&] {
                for (size_t r = 0; r < incoming.size(); ++r) {
                    const size_t count = incoming[r].size() / sizeof(Query);
                    packets[r].resize(count * sizeof(double));
                    char* answers = count ? &packets[r][0] : nullptr;
                    parallel_for(count, [&](size_t j) {
                        const auto query = read_record<Query>(incoming[r], j);
                        const double d = tree.nearest(0, query.point, query.best);
                        std::memcpy(answers + j * sizeof(double), &d, sizeof(double));
                    });
                }
            });
        }
        const auto replies = world.exchange(packets);
        for (size_t r = 0; r < indices.size(); ++r)
            for (size_t j = 0; j < indices[r].size(); ++j) {
                auto& d = best[indices[r][j]];
                d = std::min(d, read_record<double>(replies[r], j));
            }
    }
};

// Корни непустых деревьев, доступные всем процессам.
struct RankBox {
    int rank; // Ранг владельца стеночных граней.
    Coordinate lo, hi; // Нижний и верхний углы ограничивающего параллелепипеда.

    // Нижняя оценка расстояния совпадает с оценкой при обходе местного дерева.
    double lower(Coordinate p) const { return WallTree::lower(lo, hi, p); }
};

// Собирает шесть координат каждого корня. Пустой диапазон отмечает ранг без стенок.
std::vector<RankBox> rank_boxes(const WallTree& tree, const Processes& world) {
    double local[6] = {1., 0., 0., 0., 0., 0.};
    if (!tree.boxes.empty()) {
        const auto& root = tree.boxes.front();
        std::copy(root.lo.begin(), root.lo.end(), local);
        std::copy(root.hi.begin(), root.hi.end(), local + 3);
    }
    std::vector<double> packed;
    std::vector<RankBox> boxes;
    world.local([&] {
        packed.resize(static_cast<size_t>(world.size) * 6);
        boxes.reserve(world.size);
    });
    world.allgather(local, 6, packed.data());
    for (int r = 0; r < world.size; ++r) {
        const double* p = packed.data() + static_cast<size_t>(r) * 6;
        if (p[0] <= p[3])
            boxes.push_back({r, {{p[0], p[1], p[2]}}, {{p[3], p[4], p[5]}}});
    }
    return boxes;
}

// Уточняет минимумы на чужих рангах. Ранги без узлов продолжают обслуживать запросы.
template<class Points>
void distributed_distances(const Points& mesh, const WallTree& tree, const Processes& world,
                           const std::vector<RankBox>& boxes,
                           const std::vector<WallImage>& shifts, const std::vector<unsigned char>& wall,
                           std::vector<double>& best) {
    // Ограничиваем буферы даже при перекрытии корней всех процессов.
    const size_t batch = std::max<size_t>(1, 65536 / static_cast<size_t>(world.size) / shifts.size());
    // Даже ранг с пустой сеткой обслуживает запросы вплоть до общего последнего раунда.
    const std::uint64_t local_rounds = mesh.node_count / batch + (mesh.node_count % batch != 0);
    const auto rounds = world.maximum_count(local_rounds);
    const bool need_seed = world.sum(tree.faces.empty() && mesh.node_count ? 1 : 0) != 0;
    for (size_t round = 0; round < rounds; ++round) {
        const size_t first = round < local_rounds ? round * batch : mesh.node_count;
        const size_t count = first < mesh.node_count ? std::min<size_t>(batch, mesh.node_count - first) : 0;
        world.local([&] {
            parallel_for(count, [&](size_t j) {
                const auto i = first + j;
                best[i] = wall[i] ? 0. : local_distance(tree, mesh.coordinate(i), shifts);
            });
        });
        // Без местных стенок запрашиваем один непустой ранг, ближайший по оценке корня.
        // Его точный ответ ограничивает второй поиск сразу для всех образов узла.
        std::vector<int> seed;
        if (need_seed) {
            Queries queries;
            world.local([&] {
                queries.prepare(world.size);
                if (!tree.faces.empty()) return;
                seed.resize(count);
                for (size_t j = 0; j < count; ++j) {
                    const auto i = first + j;
                    if (best[i] == 0.) continue;
                    const auto p = mesh.coordinate(i);
                    const auto owner = std::min_element(boxes.begin(), boxes.end(),
                        [&](const RankBox& a, const RankBox& b) { return a.lower(p) < b.lower(p); });
                    seed[j] = owner->rank;
                    for (const auto& s : shifts) queries.add(owner->rank, i, {s(p), best[i]});
                }
            });
            queries.execute(tree, world, best);
        }
        Queries queries;
        world.local([&] {
            queries.prepare(world.size);
            for (const auto& box : boxes) {
                if (box.rank == world.rank) continue;
                for (size_t j = 0; j < count; ++j) {
                    const auto i = first + j;
                    if (best[i] == 0. || (!seed.empty() && seed[j] == box.rank)) continue;
                    const auto p = mesh.coordinate(i);
                    for (auto s : shifts) {
                        const auto image = s(p);
                        if (box.lower(image) < best[i]) queries.add(box.rank, i, {image, best[i]});
                    }
                }
            }
        });
        queries.execute(tree, world, best);
    }
}
}
// Вычисляет минимальное расстояние от каждого узла до стенки с прилипанием.
std::vector<double> wall_distances(const MeshPartition &part, const PeriodicPartition *seam,
                                   const BoundaryPatches &bc, const std::vector<PeriodicPair> &pairs,
                                   const Processes &world, MeshIndex nodes) {
    return wall_distances(part,seam,bc,pairs,world,nodes,nullptr);
}

// Приводит набор перемещённых точек к тому же представлению, что MeshView.
struct WallQueries {
    const std::vector<Coordinate>& points; // Точки запроса в неподвижных осях дерева.
    MeshIndex node_count; // Число запросов своего процесса.
    // Возвращает точку с локальным номером i.
    Coordinate coordinate(MeshIndex i) const {return points[i];}
};

// Если задан search, после первого обхода сохраняет только дерево и границы разделов.
std::vector<double> wall_distances(const MeshPartition &part, const PeriodicPartition *seam,
                                   const BoundaryPatches &bc, const std::vector<PeriodicPair> &pairs,
                                   const Processes &world, MeshIndex nodes,WallSearch* search) {
    const auto mesh = part.mesh.view();
    WallTree tree;
    std::vector<unsigned char> wall;
    std::vector<WallImage> shifts;
    std::vector<double> result, periodic_distance;
    world.local([&] {
        wall.resize(mesh.node_count);
        for (MeshIndex j = 0; j < mesh.boundary_face_count; ++j) {
            const auto patch = mesh.boundary_patch[j];
            if (patch >= part.physical_patches || bc.by_patch[patch].type() != BoundaryType::Wall)
                continue;
            const auto v = mesh.face_nodes(mesh.boundary_faces[j]);
            for (auto i : v)
                wall[i] = 1;
            if (part.node_owners[v[0]] != world.rank)
                continue;
            // Добавляет очередную геометрическую сущность или связь в собираемый список.
            auto emit = [&](Coordinate a, Coordinate b, Coordinate c) {
                tree.faces.push_back({a, b, c});
            };
            if (v.size <= 3)
                emit(mesh.coordinate(v[0]), mesh.coordinate(v[v.size / 2]), mesh.coordinate(v[v.size - 1]));
            else {
                Coordinate center{};
                for (auto i : v)
                    center = center + mesh.coordinate(i);
                center = center * (1. / static_cast<double>(v.size));
                for (MeshIndex k = 0; k < v.size; ++k)
                    emit(center, mesh.coordinate(v[k]), mesh.coordinate(v[(k + 1) % v.size]));
            }
        }
        if (!tree.faces.empty()) tree.build(0, tree.faces.size());
        result.resize(nodes);
    });
    const auto boxes = world.size > 1 ? rank_boxes(tree, world) : std::vector<RankBox>();
    if (search) *search={};
    if (boxes.empty() && tree.faces.empty()) return result;
    world.local([&] {
        if (seam) periodic_distance.resize(mesh.node_count);
        shifts.resize(1);
        std::vector<Coordinate> directions;
        for (const auto &pair : pairs) {
            if (pair.angle!=0.) {
                const auto n=static_cast<unsigned>(std::round(360./std::abs(pair.angle)));
                for (unsigned j=1;j<n;++j) {
                    const double a=pair.angle*j*(std::acos(-1.)/180.);
                    WallImage image;
                    image.shift=pair.center;
                    image.turn={pair.axis,std::sin(a),std::cos(a)};
                    shifts.push_back(image);
                }
                continue;
            }
            bool seen = false;
            for (auto t : directions)
                if (coordinate_length(t - pair.translation) == 0. ||
                    coordinate_length(t + pair.translation) == 0.)
                    seen = true;
            if (seen)
                continue;
            directions.push_back(pair.translation);
            const size_t n = shifts.size();
            for (size_t k = 0; k < n; ++k) {
                auto plus=shifts[k],minus=shifts[k];
                plus.shift=plus.shift+pair.translation;
                minus.shift=minus.shift-pair.translation;
                shifts.push_back(plus);
                shifts.push_back(minus);
            }
        }
    });
    auto& inv = seam ? periodic_distance : result;
    if (world.size > 1)
        distributed_distances(mesh, tree, world, boxes, shifts, wall, inv);
    world.local([&] {
        parallel_for(mesh.node_count, [&](MeshIndex i) {
            if (wall[i]) {
                inv[i] = -1.;
                return;
            }
            const double best = world.size == 1 ? local_distance(tree, mesh.coordinate(i), shifts) : inv[i];
            inv[i] = best == 0. ? -1. : 1. / std::sqrt(best);
        });
        if (!seam) return;
        for (MeshIndex i = 0; i < mesh.node_count; ++i) {
            auto &d = result[seam->node_dof[i]];
            if (d >= 0.)
                d = inv[i] < 0. ? -1. : std::max(d, inv[i]);
        }
    });
    if (search) {
        const auto saved=std::make_shared<WallTree>(std::move(tree));
        *search=[saved,boxes,shifts,&world](const std::vector<Coordinate>& x,std::vector<double>& best) {
            best.resize(x.size());
            if (world.size>1)
                distributed_distances(WallQueries{x,x.size()},*saved,world,boxes,shifts,
                                      std::vector<unsigned char>(x.size()),best);
            else parallel_for(x.size(),[&](MeshIndex i){best[i]=local_distance(*saved,x[i],shifts);});
        };
    }
    return result;
}
}
}
