#ifndef AERO_MPI_STENCIL_H
#define AERO_MPI_STENCIL_H
#include "mpi_periodic.h"
#include <set>

namespace aero {
namespace detail { struct EdgeRays; }
// Возвращает истину, когда при выборе опор может понадобиться номер пристенного слоя.
inline bool uses_prism_layers(const ReconstructionSettings& options) {
    return options.geometry==StencilGeometry::Pl || options.geometry==StencilGeometry::Auto;
}

// Подготавливает параметры реконструкции одной исходной сетки part. Функция
// patch(p) возвращает условие физической метки p или nullptr для стыка.
// К общим настройкам запуска добавляются только локальные имена стенок этой сетки.
template<class Lookup>
ReconstructionOptions stencil_options(const ReconstructionSettings& options,const MeshPartition& part,Lookup patch) {
    ReconstructionOptions result(options);
    if (uses_prism_layers(options)) {
        for (MeshIndex p=0;p<part.physical_patches;++p) {
            const auto* bc=patch(p);
            if (bc && solid_wall(bc->type())) result.wall_labels.push_back(part.mesh.data().patch_names[p]);
        }
    }
    return result;
}
// Связь локальной поверхности с двумя расчётными узлами и исходным ребром до периодической склейки.
struct StencilEdge {
    // Локальные номера площадки и концов ребра.
    MeshIndex surface, begin, end;
    // Концы того же ребра до перенумерации.
    std::pair<MeshIndex, MeshIndex> original;
};
// Запросы рёбер шаблона и узлов, где нужен след первого порядка.
struct StencilRequests {
    const SectorMap* sector=nullptr; // Поворотная пара только на время построения шаблона.
    // Рёбра, для которых требуются удалённые данные шаблона.
    std::vector<StencilEdge> edges;
    // На этих исходных узлах нужен узловой след вместо высокопорядкового.
    std::set<MeshIndex> inlet_nodes;
};
// Локальные строки реконструкции и их привязка к распределённому полю.
struct PartitionStencil {
    // CSR-таблица весов: смещения строк, номера узлов и коэффициенты.
    struct Rows {
        // Смещения строк и номера узлов реконструкции.
        std::vector<ReconstructionIndex> offsets, nodes;
        // Веса узлов в порядке перечисления в строках.
        std::vector<double> weights;
    };
    // Линейная строка на сторону EBR или четыре строки наклонов для WENO.
    Rows linear, slopes;
    Mp5Settings mp5{}; // Выбор и коэффициент ограничителя для локальных рёбер.
    // Номер локального конца ребра, относительно которого считается приращение.
    std::vector<ReconstructionIndex> row_owner;
    // Масштаб регуляризации нелинейных весов.
    std::vector<double> epsilon_scale;
    // Порядок, доступный каждой стороне с учётом полноты геометрического шаблона.
    std::vector<unsigned char> weno_order;
    bool matching_edge_slopes = false; // Обе стороны перенесены с одного исходного ребра.
    // Признаки использования узловых значений на сторонах.
    std::vector<unsigned char> nodal_traces;
    // Дополнительные состояния, которые надо получать от владельца для удалённых узлов шаблона.
    std::vector<std::pair<MeshIndex, int>> extra_nodes;
    std::vector<SectorImage> images; // Использованные повёрнутые опоры после обычного ореола MPI.
    // Счётчик неполных шаблонов при сборке.
    MeshIndex incomplete = 0;
    // Возвращает невладеющее представление локальных строк распределённого шаблона.
    ReconstructionStencilView view(MeshIndex state_nodes) const;
};
// Обе строки шаблона готовит процесс, который затем вычислит поток этого ребра.
PartitionStencil prepare_partition_stencil(const MeshPartition&, const PeriodicPartition*,
                                           const std::vector<PeriodicPair>&, PartitionInput*,
                                           const StencilRequests&, MeshIndex surfaces,
                                           const ReconstructionOptions&, const Processes&, detail::EdgeRays* rays=nullptr);
}
#endif
