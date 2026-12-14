#pragma once
#include "../viscosity/transport.h"

namespace aero {
namespace turbulence {
// Коэффициент переноса рабочей вязкости между двумя вершинами элемента.
// Периодические копии одного узла имеют одну неизвестную и не дают вклада.
// CPU использует эту формулу при подготовке строк и линий, GPU — на стадии расчёта.
AERO_HOST_DEVICE inline double diffusion_weight(const viscosity::GradientStencil& geometry,
        const viscosity::CellView& cell,unsigned i,unsigned j,double scale) {
    if (cell.node[i]==cell.node[j]) return 0.;
    return -geometry.heat(cell,i,j)*scale;
}

// Один вклад в локальную вершину до умножения на среднюю вязкость элемента.
// Номер q пропускает саму вершину. Порядок остальных соседей тот же, что у
// исходной связности. Периодические копии и нулевые веса отсекает diffusion_weight.
template<bool tiled>
AERO_HOST_DEVICE inline ScalarContribution vertex_diffusion(const viscosity::GradientStencil& geometry,
        const viscosity::CellView& cell,unsigned local,double scale,const double* working,double center,bool cfl) {
    ScalarContribution value{};
    // В плитке не больше семи соседей. У прямой строки оставляем прежнюю
    // длину обхода, в том числе для симплексов и смешанных сеток.
    const unsigned limit=tiled ? 7u : cell.count-1;
    for (unsigned q=0;q<limit;++q) {
        const unsigned j=q+(q>=local);
        if (tiled && j>=cell.count) continue;
        const double weight=diffusion_weight(geometry,cell,local,j,scale);
        if (weight==0.) continue;
        value.rate+=weight*(working[cell.node[j]]-center);
        if (cfl) value.diagonal+=::fabs(weight);
    }
    return value;
}

// Добавляет элемент в том же порядке и с тем же округлением в обеих раскладках.
AERO_HOST_DEVICE inline void add_diffusion(const ScalarContribution& value,double mean,bool cfl,
                                            double& rate,double& diagonal) {
    rate+=mean*value.rate;
    if (cfl) diagonal+=::fabs(mean)*value.diagonal;
}

// Временное представление освободившейся плитки градиентов AES. Число мест
// равно восьми на элемент независимо от фактического числа его вершин.
// Читаем и пишем поля самого градиента, не меняя тип выделенного массива.
struct DiffusionTile {
    viscosity::Gradient* storage; // Память последней обработанной группы AES.
    MeshIndex first_cell; // Начало диапазона в исходной нумерации элементов.

    // На одну запись градиента приходятся две вершины. Соседние исполнители
    // пишут разные double. Все четыре компоненты доступны по постоянным адресам.
    AERO_HOST_DEVICE void store(MeshIndex k,const ScalarContribution& value) const {
        auto& pair=storage[k/2];
        if (k%2) {
            pair.stress[2]=value.rate;
            pair.heat=value.diagonal;
        } else {
            pair.stress[0]=value.rate;
            pair.stress[1]=value.diagonal;
        }
    }
    // Инцидентность всегда кодируется как 8*e+i, в том числе на смешанной сетке.
    AERO_HOST_DEVICE ScalarContribution load(MeshIndex entry) const {
        const auto& pair=storage[entry/2-4*first_cell];
        return entry%2 ? ScalarContribution{pair.stress[2],pair.heat}
                       : ScalarContribution{pair.stress[0],pair.stress[1]};
    }
    // Для элемента с меньшим числом вершин лишние исполнители не читают поля.
    AERO_HOST_DEVICE void prepare(const viscosity::Operator& g,MeshIndex k,double scale) const {
        const auto cell=g.cells[first_cell+k/8];
        const unsigned i=static_cast<unsigned>(k%8);
        if (i>=cell.count) return;
        const double w=g.sa.w[cell.node[i]];
        store(k,vertex_diffusion<true>(g.stencil,cell,i,scale,g.sa.w,w,g.collect_cfl));
    }
    // В первом отрезке начинаем с нуля, в остальных продолжаем прежнюю сумму.
    // Это также сбрасывает предыдущую невязку при повторной попытке шага.
    AERO_HOST_DEVICE void accumulate(const viscosity::Operator& g,const viscosity::GradientSlice& slice) const {
        const auto n=slice.node;
        const bool first=g.offsets[n]==slice.first;
        double rate=first ? 0. : g.sa.rate[n];
        double diagonal=first ? 0. : g.sa.diagonal[n];
        for (auto k=slice.first;k<slice.end;++k) {
            const auto entry=g.incidence[k];
            add_diffusion(load(entry),g.sa.diffusion.element_mean[entry/8],g.collect_cfl,rate,diagonal);
        }
        g.sa.rate[n]=rate;
        g.sa.diagonal[n]=diagonal;
    }
};
}
}
