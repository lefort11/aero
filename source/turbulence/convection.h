#pragma once
#include "../residual/residual_detail.h"

namespace aero {
namespace turbulence {
// Все указатели относятся к одному исполнителю. Номера и коэффициенты шаблона
// принадлежат газовому солверу. Изменяем только поле, по которому вычисляются наклоны.
struct SaEdgeConvection {
    // Шаблоны конвективной реконструкции рабочей вязкости.
    ReconstructionStencilView stencil;
    // Геометрия и ориентация площадок.
    residual_detail::SurfaceTable surfaces;
    const MeshIndex* computed; // В MPI здесь только площадки, назначенные данному процессу.
    // Газовый массовый поток, определяющий направление переноса.
    const EulerFluxResult* gas_flux;
    const double* working;     // Текущее nu_tilde, включая удалённые узлы шаблона.
    double* correction;        // Поправка к потоку первого порядка в направлении begin -> end.
    // Веса противопоточности и гибридной схемы.
    double upwind, hybrid;
    // Если исполнитель уже выделил массовый расход, берём его в порядке активных
    // строк k и туда же записываем поправку. Полный вектор газа тогда не копируется.
    const double* batch_mass;

    // Восстанавливает приращение рабочей вязкости на выбранной стороне ребра.
    AERO_HOST_DEVICE double increment(MeshIndex edge, bool right, Mp5Settings mp) const {
        const auto side = right ? ReconstructionSide::Right : ReconstructionSide::Left;
        const auto owner = stencil.owner(2*edge + right);
        const ReconstructionFieldView field{working,1,1};
        double value = 0.;
        auto local=stencil;
        local.mp5=mp;
        reconstruct_increment2(local, edge, side, working+owner, 1, field, &value);
        return value;
    }

    // Возвращаем сдвиг относительно узла выше по потоку. В обычном случае
    // нужна лишь одна сторона. Обе стороны нужны только для центральной примеси.
    AERO_HOST_DEVICE double face_increment(MeshIndex edge, bool right, const residual_detail::Surface& face) const {
        const auto mp=residual_detail::edge_mp5(face,stencil.mp5);
        const double h=face.hybrid(hybrid);
        const double weight=face.upwind(upwind);
        if (h > 0. && (mp.enabled || mp.weno) &&
            stencil.weno_order[2*edge] == 5 && stencil.weno_order[2*edge+1] == 5) {
            const ReconstructionFieldView field{working,1,1};
            FixedMatrix<double,5,1> slopes;
            for (unsigned k=0; k<5; ++k) {
                const auto row = 8*edge + residual_detail::edge_slope_offset(k,5);
                slopes(k, 0) = evaluate_reconstruction_row(stencil.slope_row(row),row/4,0,field);
            }
            double left = 0., other = 0.;
            if (mp.weno) mp6::reconstruct<true>(slopes,1,mp,h,&left,&other);
            else mp6::reconstruct<false>(slopes,1,mp,h,&left,&other);
            return right ? -.5*other : .5*left;
        }
        if (!stencil.weno_order && weight < 1.) {
            residual_detail::EdgeTraces values;
            values.left[0] = working[face.begin] + .5*increment(edge,false,mp);
            values.right[0] = working[face.end] - .5*increment(edge,true,mp);
            residual_detail::blend_ebr_traces(values,1,weight);
            return right ? values.right[0]-working[face.end] : values.left[0]-working[face.begin];
        }
        return (right ? -.5 : .5)*increment(edge,right,mp);
    }

    // Вычисляет противопоточный перенос SA по направлению газового потока массы.
    AERO_HOST_DEVICE void operator()(MeshIndex k) const {
        const auto edge = computed ? computed[k] : k;
        const auto& face = surfaces[edge];
        const double mass = batch_mass ? batch_mass[k] : gas_flux[edge].flux[0];
        const bool right = mass < 0.;
        const unsigned mask = face.use_nodal_traces;
        double flux = 0.;
        if (mass != 0. && stencil.has_owners() && mask != 1 && !(mask & (right ? 4u : 2u))) {
            const double w = working[right ? face.end : face.begin];
            // Ограничиваем добавку к значению до [-w,w]. Тогда уносимая величина
            // лежит в [0,2w]; из узла с w=0 поправка ничего вывести не может.
            const double delta = face_increment(edge,right,face);
            flux = mass * ::fmax(-w,::fmin(w,delta));
        }
        correction[batch_mass?k:edge] = flux;
    }
};
}
}
