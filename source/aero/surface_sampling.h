#pragma once
#include "../mesh/partition.h"

namespace aero {
struct SurfaceWeight { MeshIndex node; double weight; };
using SurfaceStencil = std::vector<SurfaceWeight>;

// Индекс строится один раз для всех поверхностей. На стыке выбираем наименьший исходный номер ячейки.
class SurfaceLocator {
public:
    SurfaceLocator(const MeshPartition&, int rank);
    MeshIndex locate(Coordinate point, SurfaceStencil& weights) const;
private:
    struct Box { Coordinate lo, hi; };
    struct Entry { MeshIndex cell; Box box; };
    struct Branch { Box box; size_t begin, end, left, right; };
    const MeshPartition& part_;
    std::vector<Entry> cells_;
    std::vector<Branch> tree_;
    size_t build(size_t begin, size_t end);
    void search(size_t branch, Coordinate point, MeshIndex& best, SurfaceStencil&) const;
};
}
