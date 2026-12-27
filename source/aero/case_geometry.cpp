#include "../parallel/backend.h"
#include "case_geometry.h"
#include "mpi_periodic_detail.h"
#include "../reconstruction/scheme.h"
#ifdef AERO_HAS_ROTATION
#include "../io/history/settings.h"
#endif
#include "startup.h"
#include "../explicit/explicit.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../parallel/device_check.h"
#endif
#include <fstream>
#include <iostream>

namespace aero {
namespace {
// Показывает исходные настройки и метки сетки перед проверкой граничных условий.
void show_single_mesh(const RunSettings& run, const Mesh& mesh) {
    if (!run.directories.recover && std::ifstream(run.initial_path)) {
        std::cout << "Initial settings\n" << settings_text(run.initial_path);
    }
    if (std::ifstream(run.boundary_path)) {
        std::cout << "Boundary settings\n" << settings_text(run.boundary_path);
    }
    const auto view = mesh.view();
    std::cout << "Dimension = " << view.dimension << "  nodes = " << view.node_count
              << "  cells = " << view.cell_count << '\n';
    show_boundary_labels(mesh);
}

#ifdef AERO_HAS_ROTATION
// Проверяет граничные условия сетки размерности dimension и создаёт кинематику
// для локальной части блока. Только нулевой ранг печатает данные движения.
// При нулевом omega геометрия границы нужна только для запрошенного момента.
rotation::Geometry* prepare_rotation(const RunSettings& run, unsigned dimension,
                                     int rank, CaseGeometry& geometry) {
    if (run.rotation_blocks.empty()) return nullptr;
    if (dimension<2) throw MeshError("rotation requires a 2D or 3D mesh");
    if (geometry.periodic()) throw MeshError("rotation: translational periodic boundaries are unsupported");
    rotation::validate_boundaries(geometry.boundaries.patches,dimension);
    const auto& block=run.rotation_blocks.front();
    geometry.motion.reset(new rotation::Geometry(block));
    if (!rank) std::cout << "Rotation block " << block.name << ", omega = " << block.omega
                               << " (absolute velocity in rotating axes)\n";
    bool axial=false;
    for (const auto& zone:run.output_zones) if (zone.monitor) {
        axial|=history::requests_torque(zone.variables);
        geometry.motion->need_moments|=history::requests_moment_vector(zone.variables);
    }
    if (run.viscosity.law!="off") {
        geometry.motion->need_moments|=axial;
        geometry.motion->need_stress=geometry.motion->need_moments;
    }
    return geometry.motion->moving() || axial || geometry.motion->need_moments ? geometry.motion.get() : nullptr;
}
#endif

}

// Выбирает карту для одного процесса. При отсутствии GPU расчёт продолжится на CPU.
void select_single_device(RunSettings& run) {
    if (!run.use_cuda) {
        return;
    }
    const int device_count = ExplicitIntegrator::cuda_device_count();
    if (device_count == 0) {
        std::cout << gpu_backend_label << " unavailable; running on CPU.\n";
        run.use_cuda = false;
        return;
    }
    if (run.devices.size() != 1) {
        throw std::invalid_argument("One calculation uses one GPU. Select one device in gpu.txt or cuda.txt.");
    }
    const int device = run.devices.front();
    if (device >= device_count) {
        throw std::invalid_argument(std::string("Unavailable ") + gpu_backend_label + " device " + std::to_string(device));
    }
#ifdef AERO_WITH_KOKKOS_GPU
    gpu::checked(gpu::select(device));
#endif
}

// Возвращает false, если пользователю нужно заполнить созданный файл граничных условий.
// В однопроцессном режиме также выбирает устройство до построения контрольных объёмов.
bool prepare_case_geometry(RunSettings& run, const MeshPartition& partition, const Processes& world,
                           bool first_attempt, CaseGeometry& geometry) {
    const auto mesh = partition.mesh.view();
    const bool single = world.size == 1;
    MeshData physical;
    bool ready = true;
    world.local([&] {
        // За физическими границами в архиве идут внутренние границы между процессами.
        const auto& names = partition.mesh.data().patch_names;
        if (run.background.active() && run.background_velocities != mesh.dimension)
            throw std::invalid_argument("linear.txt: specify one background velocity component for each mesh dimension");
        physical.dimension = mesh.dimension;
        physical.patch_names.assign(names.begin(), names.begin() + partition.physical_patches);
        if (world.rank == 0 && first_attempt) {
            show_settings(run);
            if (single) {
                show_single_mesh(run, partition.mesh);
            }
            ready = prepare_boundary_file(run, physical.patch_names);
        }
    });
    // Файл проверяет процесс 0. Решение о продолжении принимают все процессы.
    if (!world.minimum(ready ? 1.0 : 0.0)) {
        return false;
    }
    if (single) {
        if (!mesh.cell_count || !mesh.edge_count) {
            throw MeshError("The calculation requires a nonempty mesh");
        }
        select_single_device(run);
    }
    rotation::Geometry* motion=nullptr;
    MedianPieces* pieces=nullptr;
    // Одинаковое построение для обычной сетки и обоих видов периодики.
    const auto build_dual=[&] { geometry.dual.reset(new MedianDual(partition.mesh,motion,pieces)); };
    world.local([&] {
        geometry.boundaries=read_case_boundaries(run,physical,&run.input_warnings);
        if (single && run.directories.interactive) {
            std::cout << "Accepted boundary settings\n" << settings_text(run.boundary_path);
        }
#ifdef AERO_HAS_ROTATION
        motion=prepare_rotation(run,mesh.dimension,world.rank,geometry);
#endif
#ifdef AERO_HAS_PETROVGALERKIN
        if (world.size==1 && is_sparse_pg(run.reconstruction.scheme)) {
            geometry.pieces.reset(new MedianPieces);
            pieces=geometry.pieces.get();
        }
#endif
        if (!geometry.boundaries.sectors.empty())
            prepare_sector_settings(run,geometry);
        // На обычной сетке не добавляем согласование между процессами.
        if (!geometry.periodic() && !geometry.sector) build_dual();
    });
    if (!geometry.periodic() && !geometry.sector) return true;

    // Сначала проверяем соответствие узлов, рёбер и граней. Для этого нужны
    // только исходные координаты и связность, включая грани на других рангах.
    const auto& pairs=geometry.boundaries.periodic_pairs;
    periodic_mpi::FaceChecks checks(partition,geometry.sector ? geometry.boundaries.sectors : pairs);
    periodic_mpi::PeriodicLinks periodic;
    periodic_mpi::SectorLinks sector;
    if (geometry.sector)
        sector=periodic_mpi::match_sector(partition,*geometry.sector,world,checks);
    else
        periodic=periodic_mpi::prepare_periodic(partition,pairs,world,checks);

    // Обходим ячейки один раз в исходной нумерации. Для замыкания и проверки
    // площадок нужны раздельные вклады двух сторон даже у рёбер-петель.
    world.local(build_dual);
    if (geometry.sector)
        periodic_mpi::assemble_sector(run,partition,world,geometry,sector,checks);
    else
        geometry.seam=periodic_mpi::partition_periodic(partition,geometry.dual->view(),pairs,world,periodic,checks);
    return true;
}

// В периодическом расчёте оператор уже забрал геометрию поверхностей.
// Нумерация и объёмы остаются доступны для шага по времени и записи полей.
void CaseGeometry::release_stencil_geometry() {
    if (!periodic()) {
        return; // В обычной сетке решатель продолжает использовать dual.
    }
    std::vector<PeriodicPartition::Edge>().swap(seam.edges);
    std::vector<CvBoundary>().swap(seam.boundary);
    dual.reset();
}
}
