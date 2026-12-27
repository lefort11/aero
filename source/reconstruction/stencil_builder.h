#ifndef AERO_STENCIL_BUILDER_H
#define AERO_STENCIL_BUILDER_H
#include "parallel_stencil.h"
#include "curved_stencil.h"
#include <map>

namespace aero {
namespace detail {
// Неполные опоры до сведения в строки. Нужны только при продолжении через стык.
struct EdgeRays : std::map<MeshIndex,CurvedPoints> {
    // Только неполные криволинейные строки. Нулевой вектор означает отсутствующую сторону.
    std::map<MeshIndex,std::array<Coordinate,2>> steps;
    // Передаёт опоры и геометрию целой сетки совместно, без копирования.
    void swap(EdgeRays& other) {
        std::map<MeshIndex,CurvedPoints>::swap(other);
        steps.swap(other.steps);
    }
};
// Строит штатные данные сетки, по запросу оставляет опоры в rays.
ReconstructionStencilData prepare_data(const Mesh&,const ReconstructionOptions&,EdgeRays* rays);
// Возвращает две штатные строки для дополненных опор концов i,j на расстоянии h.
ReconstructionStencilData extended_rows(MeshIndex i,MeshIndex j,double h,const CurvedPoints& points,
                                         const ReconstructionOptions& options);
// EBR и WENO одного порядка используют одни и те же опорные грани и расстояния.
void build_layer_stencil(const Mesh& mesh, const ReconstructionOptions& options,
                        const ReconstructionSchemeInfo& scheme, ReconstructionStencilData& data,EdgeRays* rays);
}
}
#endif
