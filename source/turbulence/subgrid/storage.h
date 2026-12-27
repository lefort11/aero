#pragma once
#include "node_scale.h"
#include "../../aero/mpi_periodic.h"
#include "../../parallel/upload_compact.h"
#include "../../residual/residual.h"

namespace aero {
namespace turbulence {
// Владеет только геометрией, необходимой выбранному узловому масштабу.
class NodeScaleStorage {
    std::vector<NodeScale::Zone> zone_; // Маска в нумерации решателя, включая соседей MPI.
    std::vector<Coordinate> centers_; // Общие центры физических ячеек и граней.
    std::vector<NodeDiameter> bounds_; // Оценка для досрочного завершения поиска диаметра.
    std::vector<DirectionRange> directions_; // Кандидаты для текущего направления вихря в узлах.
    std::vector<MeshIndex> offsets_,indices_; // Связность строк узлов с центрами.
    std::vector<CenterAddress> address_; // Опорные номера в узлах для компактной раскладки.
    std::vector<CenterPattern> patterns_; // Описания повторяющихся списков соседних центров.
    std::vector<std::uint32_t> relative_; // Относительные номера центров внутри образца.
    // На целой сетке заменяет CSR повторяющимися строками, когда это экономит память.
    void compact_centers(NodeScale& g,MeshIndex cell_count);
    std::vector<double> length_,tilt_; // Статические длины и рабочий VTM хоста.
public:
    // Приписывает геометрию очередной сетки после base узлов. Ореолы шаблонов
    // между сетками получают пустые строки. Индексы центров локальны для строки.
    void append(NodeScale& target,const NodeScale& source,MeshIndex base,MeshIndex rows);
    // Вычисляет постоянные признаки узлов и рёбер до построения списков центров.
    void prepare_zone(NodeScale&,LesSettings&,const std::string&,const MeshPartition&,
                      const PeriodicPartition*,const Processes&,residual_detail::Surface*);
    // Строит геометрию в расчётном базисе с учётом периодических копий и MPI.
    void prepare(NodeScale&,const MeshPartition&,const PeriodicPartition*,const ResidualFrame&,
                 const Processes&,Scale,MeshIndex rows,bool ddes,bool compact=true);
    // Выделяет VTM лишь для SLA с включённым датчиком, включая узлы обмена.
    void host_work(NodeScale& g,MeshIndex nodes,bool vtm) {
        if (vtm) tilt_.resize(nodes);
        g.tilt=tilt_.empty() ? nullptr : tilt_.data();
    }
    // В счётчике и в действительном размещении выбирается одна разрядность индексов.
    template<class Storage>
    void upload(NodeScale& g,Storage& storage,MeshIndex nodes,bool vtm) const {
        g.zone=storage.upload(zone_);
        g.centers=storage.upload(centers_);
        g.bounds=storage.upload(bounds_);
        g.directions=storage.upload(directions_);
        g.offsets=upload_indices(storage,offsets_.size(),offsets_.data());
        g.indices=upload_indices(storage,indices_.size(),indices_.data());
        g.address=storage.upload(address_);
        g.patterns=storage.upload(patterns_);
        g.relative=storage.upload(relative_);
        g.edge_length=storage.upload(length_);
        g.tilt=storage.template allocate<double>(vtm ? nodes : 0);
    }
};
}
}
