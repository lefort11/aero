#include "../storage.h"
#include "../../../tests/mesh_fixture.h"
#include <fstream>
#include <iostream>

namespace {
using namespace aero;

// Два владельца делят треугольную и четырёхугольную стенки. Третий ранг
// запрашивает расстояния без собственного дерева, четвёртый имеет пустую сетку.
MeshPartition fixture(const Processes& world) {
    MeshPartition part;
    if (world.rank >= 3) return part;
    auto data = aero_test::mesh_fixture::mixed();
    std::fill(data.boundary_patch.begin(), data.boundary_patch.end(), 1);
    data.boundary_patch[0] = data.boundary_patch[4] = 0;
    // Отдельные тетраэдры дают внутренние ветви дерева и несколько пакетов запросов.
    // Дробные координаты проверяют и значения между целочисленными узлами.
    const auto tetra = aero_test::mesh_fixture::tetrahedron();
    for (unsigned t = 0; t < 512; ++t) {
        const auto first_node = data.x.size();
        const auto first_face = data.boundary_faces.size();
        for (size_t k = 0; k < tetra.x.size(); ++k) {
            data.x.push_back(10. + 2.125 * (t % 16) + tetra.x[k]);
            data.y.push_back(2.375 * ((t / 16) % 8) + tetra.y[k]);
            data.z.push_back(2.25 * (t / 128) + tetra.z[k]);
        }
        std::vector<MeshIndex> cell;
        for (size_t k = 0; k < 4; ++k) {
            std::vector<MeshIndex> vertices;
            for (auto v = tetra.face_nodes.offsets[k]; v < tetra.face_nodes.offsets[k+1]; ++v)
                vertices.push_back(first_node + tetra.face_nodes.indices[v]);
            aero_test::mesh_fixture::append_face(data, vertices);
            cell.push_back(first_face + k);
            data.cell_face_orientation.push_back(1);
            data.boundary_faces.push_back(first_face + k);
            data.boundary_patch.push_back(k == 0 && t % 3 == 0 ? 0 : 1);
        }
        aero_test::mesh_fixture::append_row(data.cell_faces, cell);
    }
    part.physical_patches = 2;
    part.node_owners.resize(data.x.size());
    part.node_owners[4] = world.size == 1 ? 0 : 1;
    if (world.size > 1)
        std::fill(part.node_owners.begin() + part.node_owners.size() / 2, part.node_owners.end(), 1);
    part.mesh = Mesh(std::move(data));
    return part;
}

// Возвращает поле до или после склейки узлов 0 и 4, разнесённых по x на три единицы.
std::vector<double> field(const MeshPartition& part, const Processes& world, bool periodic, bool walls) {
    BoundaryPatches bc;
    bc.by_patch.resize(2, BoundaryConfig::slip_wall());
    if (walls) bc.by_patch[0] = BoundaryConfig();
    const auto count = part.mesh.view().node_count;
    PeriodicPartition seam;
    std::vector<PeriodicPair> pairs;
    if (periodic) {
        pairs = {{"left", "right", {{3, 0, 0}}}, {"back", "front", {{0, 1, 0}}},
                 {"right", "left", {{-3, 0, 0}}}};
        seam.node_dof.resize(count);
        for (MeshIndex i = 0; i < count; ++i)
            seam.node_dof[i] = i == 4 ? 0 : i - (i > 4);
    }
    return turbulence::wall_distances(part, periodic ? &seam : nullptr, bc, pairs, world,
                                      count - (periodic && count != 0));
}
}

// Последовательный запуск записывает эталон. MPI сравнивает каждый double побитово.
int main(int argc, char** argv) {
    aero::Processes world(argc, argv);
    try {
        if (argc != 2) throw std::invalid_argument("Expected reference file");
        const auto part = fixture(world);
        std::fstream ref;
        if (world.size == 1) ref.open(argv[1], std::ios::binary | std::ios::out | std::ios::trunc);
        else ref.open(argv[1], std::ios::binary | std::ios::in);
        for (bool walls : {true, false}) for (bool periodic : {false, true}) {
            const auto values = field(part, world, periodic, walls);
            world.local([&] {
                if (values.empty()) return;
                const auto bytes = static_cast<std::streamsize>(values.size() * sizeof(double));
                const auto* data = reinterpret_cast<const char*>(values.data());
                if (world.size == 1) ref.write(data, bytes);
                else {
                    std::string expected(values.size() * sizeof(double), '\0');
                    ref.read(&expected[0], bytes);
                    if (expected.compare(0, expected.size(), data, expected.size()) != 0)
                        throw std::runtime_error("Wall distances differ from serial reference");
                }
                if (!ref) throw std::runtime_error("Cannot access reference field");
            });
        }
        if (!world.rank) std::cout << "Wall distance checks passed (" << world.size << " ranks)\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
