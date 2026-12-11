#pragma once
#include "row_loop.h"
#include "../residual/split_flux.h"

namespace aero {
namespace device_work {
namespace face_kernels {
using namespace residual_detail;
using row_loop::for_indices;

// Виды обхода пакета. Для плотных внутренних и граничных диапазонов индекс
// задаётся непосредственно, для выбранных площадок его возвращает FaceBatch.
enum class FaceVisit { Interior, Boundary, Selected, Linear, Split };

// Именованное ядро сохраняет одинаковое имя в регистрирующем коде хоста и
// в объекте CUDA. Выполняет один существующий оператор численного потока.
template<bool reconstruction,FaceVisit visit,class Variables = ConfiguredVariables,unsigned dimension=0>
struct FluxRow {
    FaceBatch batch; // Геометрия и поля текущего пакета на вычислителе.
    Index* bad;      // Сюда записывается наименьший номер отказавшей площадки.

    // Индекс и представление опор выбираются при компиляции. Размерность
    // приходит из исходной геометрии, которую поток не копирует в локальную память.
    KOKKOS_INLINE_FUNCTION void operator()(Index k) const {
        const Index face = visit == FaceVisit::Interior ? k :
                           visit == FaceVisit::Boundary ? batch.geometry.edges+k : batch.face(k);
        bool ok;
        if (visit == FaceVisit::Interior) ok = batch.compute_edge<reconstruction,Variables,dimension>(face);
        else if (visit == FaceVisit::Boundary) ok = batch.compute_boundary(face);
        else if (visit == FaceVisit::Linear) ok = batch.compute_linear(face);
        else if (visit == FaceVisit::Split) ok = split_face(batch,face);
        else ok = batch.compute_face<reconstruction,Variables,dimension>(face);
        if (!ok) Kokkos::atomic_fetch_min(bad,face);
    }
};

// На цельной сетке границы и внутренние рёбра образуют два непрерывных диапазона.
// Раздел MPI и локальная подстановка передают список выбранных площадок.
template<bool reconstruction,class Variables,unsigned dimension,class Space>
void compute_euler_width(const Space& exec, FaceBatch batch, Index* bad) {
    if (!batch.indices && batch.count == batch.geometry.faces) {
        const Index edges = batch.geometry.edges;
        for_indices(exec,"Aero: interior edges",edges,FluxRow<reconstruction,FaceVisit::Interior,Variables,dimension>{batch,bad});
        for_indices(exec,"Aero: boundary faces",batch.count-edges,FluxRow<false,FaceVisit::Boundary>{batch,bad});
        return;
    }
    for_indices(exec,"Aero: selected faces",batch.count,FluxRow<reconstruction,FaceVisit::Selected,Variables,dimension>{batch,bad});
}

// На каждом пакете геометрии все строки имеют одинаковое число компонент.
// Индексы MPI и полная сетка используют тот же численный оператор.
template<bool reconstruction,class Variables = ConfiguredVariables,class Space>
void compute_euler_fluxes(const Space& exec, FaceBatch batch, Index* bad) {
    switch (batch.geometry.dim) {
    case 1: return compute_euler_width<reconstruction,Variables,1>(exec,batch,bad);
    case 2: return compute_euler_width<reconstruction,Variables,2>(exec,batch,bad);
    case 3: return compute_euler_width<reconstruction,Variables,3>(exec,batch,bad);
    // При неизвестной размерности общий оператор сам вернёт исходный индекс ошибки.
    default: return compute_euler_width<reconstruction,ConfiguredVariables,0>(exec,batch,bad);
    }
}
// Выбирает наличие реконструкции один раз на пакет. Первый порядок использует
// только узловые данные как при плотном обходе, так и при обходе списка MPI.
template<class Space>
void compute_fluxes(const Space& exec, FaceBatch batch, Index* bad) {
    if (!batch.geometry.stencil.has_owners()) return compute_euler_fluxes<false>(exec,batch,bad);
    // Для каждой схемы и любой сетки форма переменных постоянна на всём пакете.
    switch (batch.geometry.options.variables) {
    case ResidualVariables::Characteristic:
        return compute_euler_fluxes<true,FixedVariables<ResidualVariables::Characteristic>>(exec,batch,bad);
    case ResidualVariables::Conservative:
        return compute_euler_fluxes<true,FixedVariables<ResidualVariables::Conservative>>(exec,batch,bad);
    case ResidualVariables::Flux:
        return compute_euler_fluxes<true,FixedVariables<ResidualVariables::Flux>>(exec,batch,bad);
    // Расщеплённый поток уже выбран общим диспетчером. Для неизвестной формы
    // сохраняем исходный поэлементный оператор, включая обработку отказа.
    default: return compute_euler_width<true,ConfiguredVariables,0>(exec,batch,bad);
    }
}

// Вычисляет линеаризованные потоки полного пакета либо выбранных площадок.
template<class Space>
void compute_linear_fluxes(const Space& exec, FaceBatch batch, Index* bad) {
    for_indices(exec,"Aero: linear Euler fluxes",batch.count,FluxRow<false,FaceVisit::Linear>{batch,bad});
}
}
}
}
