#pragma once
#include "../transport.h"
#include "../../viscosity/transport.h"

namespace aero {
namespace turbulence {
namespace test {
// Пять скаляров, для которых сравниваются все биты на одном исполнителе.
struct GradientSample {
    double frequency;     // Частота производства SA до нормировки тензора.
    double grid_length;   // Длина DDES из узлового фильтра.
    double gradient_norm; // Норма градиента в формуле экранирования.
    double rate;          // Полная явная правая часть SA.
    double diagonal;      // Оценка диагонали для CFL.
};
// Собирает ориентированные внутренние и граничную площадки. Старый проход
// вычисляет частоту в строке SA. Новый читает её из того же узла фильтра.
template<bool cached>
AERO_HOST_DEVICE GradientSample gradient_sample(unsigned mesh_dimension,unsigned sample) {
    using aero::residual_detail::OrientedFace;
    const aero::residual_detail::Surface faces[]={
        {0,1,0,{.31,-.27,.46},1.,0,0,0},{2,0,0,{.63,.19,-.37},1.,0,0,0},{0,0,0,{1.,0.,0.},1.,0,0,0}};
    const OrientedFace incidence[]={OrientedFace::outward(0),OrientedFace::inward(1),OrientedFace::outward(2)};
    const aero::ReconstructionIndex offsets[]={0,3};
    const GasFaces graph{faces,incidence,offsets};
    aero::viscosity::Gas gas[]={{{.9,-.85,.23},0.,1.,1.},{{-1.6,.41,-.5},0.,1.,1.},{{.24,.19,.3},0.,1.,1.}};
    // Входы меняются от строки к строке, чтобы округление проверялось на разных мантиссах.
    const double perturb=(static_cast<double>(sample)-128.) / 173.;
    gas[0].velocity[1]+=perturb;
    gas[1].velocity[2]-=perturb;
    gas[2].velocity[0]+=perturb;
    const double volume=.73+sample*.0003, distance=0.;
    double stage=0., reference=0., rate=0., diagonal=0., w[]={1.,2.,3.};
    View::Material material{1.,0.,0.};
    DdesPoint point{};
    aero::viscosity::Operator filter{};
    filter.sa.active=true;
    filter.sa.previous=cached ? &stage : nullptr;
    filter.sa.ddes=&point;
    filter.node_scale.active=true;
    filter.node_scale.graph=graph;
    filter.node_scale.volume=&volume;
    filter.node_scale.edges=2;
    filter.gas=gas;
    filter.les.scale=Scale::Vol;
    filter.c_des=.65;

    Transport transport{};
    aero::EulerFluxResult flux[3]{};
    const aero::MeshIndex no_cells[]={0,0};
    transport.gas_faces=graph;
    transport.filter.offsets=no_cells;
    transport.volume=&volume;
    transport.edges=2;
    transport.flux=flux;
    transport.gas_nodes=gas;
    transport.sa.w=w;
    transport.sa.face_stride=1;
    transport.sa.rate=&rate;
    transport.sa.diagonal=&diagonal;
    transport.sa.inverse_distance=&distance;
    transport.sa.nodal_material=&material;
    transport.sa.ddes=&point;
    transport.sa.frequency=&reference;
    transport.collect_cfl=true;
    transport.dim=filter.dim=mesh_dimension;
    filter.sample_node<true>(0);
    if (cached) transport.node_frequency=&stage;
    else transport.residual<false,false,false>(0,true);
    const double frequency=cached ? stage : reference;
    transport.residual<false,false,cached>(0,false);
    return {frequency,point.grid_length,point.gradient_norm,rate,diagonal};
}
// Передаём размерность из запуска. Оба варианта обрабатывают один и тот же узел.
AERO_HOST_DEVICE inline GradientSample evaluate_gradient(unsigned mode,unsigned dimension,unsigned sample) {
    return mode==0 ? gradient_sample<false>(dimension,sample) : gradient_sample<true>(dimension,sample);
}
}
}
}
