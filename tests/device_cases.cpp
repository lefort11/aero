// Каждая проверка исполняет ту же формулу, что и CPU-тест, на данных карты.
// Очередь передаёт вызывающий тест, чтобы сохранить порядок внутри стадии.
#define AERO_BUILD_DEVICE_WORK
#include "device_cases.h"
#include "../source/parallel/modules.h"
#ifdef AERO_HAS_TURBULENCE
#include "../source/turbulence/tests/sa_gradient_test.h"
#endif
#include "../source/implicit/roe_edge_jacobian.h"
#include "../source/implicit/lf_edge_jacobian.h"
#include "../source/parallel/device_execution.h"
#include "../source/eulersolver/lax_friedrichs.h"
#include "../source/eulersolver/roe.h"
#include "../source/eulersolver/characteristic.h"
#include "../source/residual/residual_detail.h"
namespace aero {
namespace device_tests {
// Два отдельных ядра исключают объединение проверяемых выражений компилятором.
template<bool reuse>
struct FrozenRoeCase {
    const Case* input;               // Узлы, реконструированные следы и нормаль каждой грани.
    EulerFluxResult* output;         // По одному потоку и оценке скорости на тестовую грань.
    residual_detail::Geometry grid;  // Значения параметров по умолчанию для одного чтения узлов.
    // Устанавливает размерность теста и передаёт одинаковые следы штатному оператору.
    KOKKOS_INLINE_FUNCTION void operator()(MeshIndex i) const {
        using namespace residual_detail;
        const auto& c=input[i];
        auto g=grid;
        g.dim=c.dimension;
        g.options.gamma=c.gamma;
        Surface face{0,1,0,{c.direction[0],c.direction[1],c.direction[2]},.8,0};
        EdgeTraces traces{};
        for(unsigned k=0;k<g.components();++k) {
            traces.left[k]=c.aux_left[k];
            traces.right[k]=c.aux_right[k];
        }
        euler_detail::InterfaceGas nodal;
        EulerRoeBasis basis;
        const bool ok=edge_gas(g,0,face,c.left,c.right,nodal) &&
            (!reuse || euler_detail::build_roe_basis(g.dim,nodal.left,nodal.right,face.area,nodal.normal,c.gamma,&basis)==EulerStatus::Success) &&
            finish_edge_flux(g,face,c.left,c.right,nodal,traces,nullptr,output[i],reuse ? &basis : nullptr);
        if (!ok) output[i].components=0;
    }
};

// Каждый вызов делает ровно один проход. Геометрия и настройки общие для обеих проверок.
const char* frozen_roe_batch(const Case* input,EulerFluxResult* flux,MeshIndex count,bool reuse) {
    residual_detail::Geometry grid{};
    grid.options=ResidualOptions(ResidualVariables::Characteristic,ResidualSolver::Roe);
    grid.options.upw_coeff=.8;
    return device_work::on_device(nullptr,[&](const device_work::Execution& exec) {
        if (reuse) device_work::for_indices(exec,"Aero test: cached Roe mean",count,FrozenRoeCase<true>{input,flux,grid});
        else device_work::for_indices(exec,"Aero test: fresh Roe mean",count,FrozenRoeCase<false>{input,flux,grid});
    });
}
#ifdef AERO_HAS_TURBULENCE
struct SaGradientRows {
    unsigned mode, dimension;
    turbulence::test::GradientSample* output;
#ifdef KOKKOS_ENABLE_CUDA
    // В Kokkos 3.2 оценка блока учитывает память команды даже для RangePolicy.
    // Завышаем её для первого прохода, чтобы оценка дала ноль. Само ядро
    // не использует shared memory. Второй проход проверяет обычный выбор блока.
    size_t team_shmem_size(int) const { return mode == 0 ? 1024 * 1024 : 0; }
#endif
    KOKKOS_INLINE_FUNCTION void operator()(MeshIndex k) const {
        output[k]=turbulence::test::evaluate_gradient(mode,dimension,static_cast<unsigned>(k));
    }
};

// Каждый вариант вычисления читает собственные исходные данные в отдельном ядре.
const char* sa_gradient_rows(unsigned mode,unsigned dimension,unsigned count,turbulence::test::GradientSample* output) {
    return device_work::on_device(nullptr,[&](const device_work::Execution& exec) {
        device_work::for_indices(exec,"Aero test: SA gradient",count,SaGradientRows{mode,dimension,output});
    });
}
#endif
// Входим через ту же функцию, которую будет вызывать сборщик матрицы на GPU.
const char* edge_blocks(Case input, double area, double upwind, implicit::EdgeFluxJacobian* output, bool simplified, bool roe) {
    return device_work::on_device(nullptr, [&](const device_work::Execution& exec) {
        device_work::for_indices(exec, "Aero test: LF edge Jacobian", 1, KOKKOS_LAMBDA(MeshIndex) {
            const euler_detail::FaceStates face = {input.dimension, input.left, input.right,
                                                   input.direction, input.gamma, upwind};
            if (!(roe ? implicit::roe_edge_jacobian(face, area, *output, simplified, input.entropy_fix)
                      : implicit::lf_edge_jacobian(face, area, *output, simplified)))
                output->width = 0;
        });
    });
}
// Запускает проверку сборки строк периодического оператора на GPU.
const char* periodic_rows(void* stream, ReconstructionStencilView stencil, const PeriodicEdge* edges, const double* field, double* output) {
    return device_work::on_device(stream, [&](const device_work::Execution& exec) {
        device_work::for_indices(exec, "Aero test: periodic_rows", 2 * stencil.edge_count, KOKKOS_LAMBDA(MeshIndex row) {
            const PeriodicEdge& edge = edges[row / 2];
            // Чётная строка отвечает левой стороне ребра, нечётная — правой.
            const bool right = (row % 2) != 0;
            ReconstructionFieldView q = {field, 1, 1};
            auto status =
                reconstruct_increment2(stencil, row / 2, right ? ReconstructionSide::Right : ReconstructionSide::Left,
                                       field + (right ? edge.end : edge.begin), 1, q, output + row);
            if (status != ReconstructionStatus::Success)
                output[row] = 1.e100;
        });
    });
}
// Вычисляет поток тестового газодинамического интерфейса.
const char* test_flux(void* stream, const BcTestCase* cases, size_t count, const FreeBoundaryRules* rules, int* failed) {
    return device_work::on_device(stream, [&](const device_work::Execution& exec) {
        device_work::for_indices(exec, "Aero test: test_flux", count, KOKKOS_LAMBDA(MeshIndex i) {
            const BcTestCase& t = cases[i];
            EulerFluxResult result = {};
            // Контрольная метка покажет, перезаписала ли ошибочная операция выходное значение.
            result.flux[0] = 123;
            BoundaryStatus status =
                boundary_flux(t.dimension, t.config, rules, t.current, t.initial_available ? t.initial : nullptr,
                              t.area, t.gamma, &result, t.profile_data());
            bool ok = status == t.expected_status;
            if (status == BoundaryStatus::Success) {
                ok = ok && result.components == t.dimension + 2 &&
                     fabs(result.max_wave_speed - t.expected.max_wave_speed) < 1e-11;
                for (unsigned k = 0; k < t.dimension + 2; ++k)
                    ok = ok && fabs(result.flux[k] - t.expected.flux[k]) < 1e-11;
            } else
                ok = ok && result.flux[0] == 123;
            if (!ok)
                Kokkos::atomic_fetch_min(failed, static_cast<int>(i));
        });
    });
}
// Проверяет результат GPU-ядра и целостность контрольных значений.
const char* inspect(void* stream, aero::CvView v, double* result) {
    return device_work::on_device(stream, [&](const device_work::Execution& exec) {
        device_work::for_indices(exec, "Aero test: inspect", 1, KOKKOS_LAMBDA(MeshIndex) {
            // Сравниваем три независимые геометрические суммы с эталонами для этой сетки.
            double volume = 0, outer = 0, edge_projection = 0;
            for (size_t i = 4; i < 12; ++i)
                volume += v.volumes[i];
            for (size_t i = 0; i < v.boundary_count; ++i) {
                const aero::CvBoundary b = v.boundary[i];
                if (b.patch == 1 && (b.node == 5 || b.node == 6 || b.node == 9 || b.node == 10))
                    outer += b.area.x;
            }
            for (size_t e = 0; e < v.edge_count; ++e)
                edge_projection += fabs(v.edge_areas[e].x);
            result[0] = volume;
            result[1] = outer;
            result[2] = edge_projection;
        });
    });
}
// Вычисляет один газодинамический интерфейс на GPU.
const char* one_interface(void* stream, const Case* input, Output* output) {
    return device_work::on_device(stream, [&](const device_work::Execution& exec) {
        device_work::for_indices(exec, "Aero test: one_interface", 1, KOKKOS_LAMBDA(MeshIndex) {
            const Case& c = *input;
            aero::EulerStatus status;
            if (c.mode == 0)
                status = aero::lax_friedrichs_conservative(c.dimension, c.left, c.right, c.direction, c.gamma,
                                                           &output->result);
            else if (c.mode == 3)
                status = aero::roe_conservative(c.dimension, c.left, c.right, c.direction, c.gamma, &output->result);
            else if (c.mode == 1 || c.mode == 4) {
                // Перед выбором LF или Roe вызывающий код восстанавливает U из W.
                aero::EulerRoeBasis basis;
                double ul[5], ur[5];
                status = aero::euler_roe_basis(c.dimension, c.aux_left, c.aux_right, c.direction, c.gamma, &basis);
                if (status == aero::EulerStatus::Success)
                    status = aero::characteristic_to_conservative(basis, c.left, ul);
                if (status == aero::EulerStatus::Success)
                    status = aero::characteristic_to_conservative(basis, c.right, ur);
                if (status == aero::EulerStatus::Success)
                    status = c.mode == 1
                                 ? aero::lax_friedrichs_conservative(c.dimension, ul, ur, c.direction, c.gamma,
                                                                     &output->result)
                                 : aero::roe_conservative(c.dimension, ul, ur, c.direction, c.gamma, &output->result);
            } else if (c.mode == 2)
                status = aero::lax_friedrichs_fluxes(c.dimension, c.left, c.right, c.aux_left, c.aux_right,
                                                     c.direction, c.gamma, &output->result);
            else
                status = aero::roe_fluxes(c.dimension, c.left, c.right, c.aux_left, c.aux_right, c.direction, c.gamma,
                                          &output->result);
            output->status = static_cast<int>(status);
        });
    });
}
// Вычисляет выбранный набор газодинамических тестов на GPU.
const char* evaluate(void* stream, TestProblem problem, double time, aero::ExplicitField field, double* residual) {
    return device_work::on_device(stream, [&](const device_work::Execution& exec) {
        device_work::for_indices(exec, "Aero test: evaluate", field.nodes * field.components, KOKKOS_LAMBDA(MeshIndex k) {
            residual[k] = test_residual(problem, time, field, k);
        });
    });
}
// Запускает пакетное тестовое ядро реконструкции.
const char* reconstruct_kernel(void* stream, aero::ReconstructionStencilView s, const double* values, ReconstructionIndex components, double* left, double* right) {
    return device_work::on_device(stream, [&](const device_work::Execution& exec) {
        device_work::for_indices(exec, "Aero test: reconstruct_kernel", 2 * s.edge_count, KOKKOS_LAMBDA(MeshIndex row) {
            const aero::ReconstructionFieldView input = {values, 1, s.node_count};
            const ReconstructionIndex edge = row / 2, owner = s.row_owner[row];
            aero::reconstruct_increment2(
                s, edge, row % 2 ? aero::ReconstructionSide::Right : aero::ReconstructionSide::Left,
                values + owner, components, input, (row % 2 ? right : left) + edge, s.node_count, s.edge_count);
        });
    });
}
// Запускает тестовое ядро одной стороны реконструкции.
const char* one_side_kernel(void* stream, aero::ReconstructionStencilView s, ReconstructionIndex edge, unsigned side, const double* own, ReconstructionIndex components, const double* values, double* output) {
    return device_work::on_device(stream, [&](const device_work::Execution& exec) {
        device_work::for_indices(exec, "Aero test: one_side_kernel", 1, KOKKOS_LAMBDA(MeshIndex) {
            const aero::ReconstructionFieldView input = {values, 1, s.node_count};
            // Ядро CUDA получает ровно одну сторону и один вектор состояния на конце ребра.
            aero::reconstruct_increment2(s, edge, static_cast<aero::ReconstructionSide>(side), own, components, input,
                                         output);
        });
    });
}
// Запускает тестовое ядро оценки скоростей волн.
const char* speed_kernel(void* stream, const double* u, double* speed) {
    return device_work::on_device(stream, [&](const device_work::Execution& exec) {
        device_work::for_indices(exec, "Aero test: speed_kernel", 1, KOKKOS_LAMBDA(MeshIndex) {
            const double n = 1;
            EulerFluxResult f = {};
            const auto status = lax_friedrichs_conservative(1, u, u, &n, 1.4, &f);
            *speed = status == EulerStatus::Success ? f.max_wave_speed : -1;
        });
    });
}
// Запускает тестовое ядро сборки пространственной невязки.
const char* residual_kernel(void* stream, double* r) {
    return device_work::on_device(stream, [&](const device_work::Execution& exec) {
        device_work::for_indices(exec, "Aero test: residual_kernel", 1, KOKKOS_LAMBDA(MeshIndex) {
            r[0] = 0;
            r[1] = 0;
            r[2] = -5;
        });
    });
}
}
}
