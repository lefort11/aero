#ifndef AERO_IMPLICIT_SPATIAL_JACOBIAN_DETAIL_H
#define AERO_IMPLICIT_SPATIAL_JACOBIAN_DETAIL_H
#include "../timestep/node_step.h"
#include "boundary_jacobian.h"
#include "roe_edge_jacobian.h"
#include "lf_edge_jacobian.h"
#include "block_layout.h"
#include "../residual/residual_detail.h"
#include "../turkel/jacobian.h"
#include "../sponge/steady.h"
#ifdef AERO_HAS_ROTATION
#include "../rotation/implicit_flux.h"
#endif

namespace aero {
namespace implicit {
// Адреса ссылаются на память выбранного исполнителя. Первая запись каждой
// строки CSR — её диагональ. Несколько рёбер между узлами делят один блок.
struct SpatialBlocks {
    // Связность и геометрия для вычисления производных потоков.
    residual_detail::Geometry grid;
    const MeshIndex* rows;       // Смещения строк в массиве номеров столбцов.
    IndexList columns;           // Номер узла для каждого плотного блока.
    IndexList neighbour;         // Индекс блока соседа для каждого вхождения ребра.
    const MeshIndex* computed;   // Индексы площадок, поток которых вычисляет процесс.
    // Размеры наборов площадок и строк матрицы.
    MeshIndex face_count, row_count;
    bool viscous;                // Блоки AES уже заполнены перед добавлением производных конвективных потоков.
    // Шаги для узловой временной диагонали.
    NodeSteps local_steps;
    bool roe;                    // Выбор численного потока для матрицы поправки.
    bool simplified;             // Фиксировать диссипацию LF или Роу при дифференцировании.
    // Возвращает узел диагонального блока указанной строки.
    AERO_HOST_DEVICE MeshIndex node(MeshIndex row) const { return columns[rows[row]]; }
    // Переводит позицию вычисляемой площадки в её геометрический номер.
    AERO_HOST_DEVICE MeshIndex face(MeshIndex k) const { return computed ? computed[k] : k; }
    double* values;             // Единственный массив коэффициентов пространственной матрицы.
    BlockLayout layout;         // Адреса коэффициентов в CSR или в порядке проходов CSGS.
    double* spatial_diagonal;    // Чистые пространственные коэффициенты A_kk для повторного использования.
    bool direct_faces; // На тесной карте одного процесса не храним по две матрицы на каждое ребро.
    // Поле в точке линеаризации пространственного оператора.
    const double* assembly_state;
    // Начальные данные для дифференцирования граничных условий.
    const double* assembly_initial;
    TimeOrigin time_start; // Принятое U_n по строкам или по средним PG.
    double* face_values;        // Для внутреннего ребра два блока, для границы один.

    // Вклад производной по времени одинаков при первой сборке и при смене шага.
    // В steady берём шаг данного узла, при глобальном интегрировании — общий dt.
    AERO_HOST_DEVICE bool time_mass(MeshIndex i, const double* volumes, double dt, double& mass) const {
        mass=volumes[i]/local_steps.at(i,dt);
        return mass>0. && euler_detail::finite(mass);
    }
    // Возвращает число коэффициентов квадратного блока газовых компонент.
    AERO_HOST_DEVICE unsigned stride() const { return (grid.dim + 2) * (grid.dim + 2); }
    // Возвращает адрес блока производных, соответствующего площадке.
    AERO_HOST_DEVICE double* face_block(MeshIndex f) const {
        return face_values + (f < grid.edges ? 2*f : grid.edges + f) * stride();
    }
    // Матрица постоянного линейного потока задана своим действием на единичные
    // векторы. Здесь нет вычитания близких потоков или подбора приращения.
    AERO_HOST_DEVICE bool linear_blocks(MeshIndex f, double* out) const {
        const auto& s = grid.surfaces[f];
        const unsigned width = grid.components();
        double normal[3] = {};
        if (euler_unit_direction(grid.dim,s.area,normal) != EulerStatus::Success) return false;
        const LinearFace face(grid.options.background,grid.dim,normal);
        const bool boundary = f >= grid.edges;
        for (unsigned k=0; k<width; ++k) {
            double unit[5] = {}, zero[5] = {}, physical[5];
            unit[k] = 1.;
            EulerFluxResult flux;
            if (boundary) {
                if (!linear_boundary_flux(face,grid.patches.by_patch[s.patch],grid.patches.free_rules,
                                          unit,nullptr,true,flux)) return false;
            } else {
                face.physical(unit,physical);
                if (!face.numerical(roe,grid.options.upw_coeff,unit,zero,physical,zero,flux,grid.options.entropy_fix)) return false;
            }
            for (unsigned r=0; r<width; ++r) out[r*width+k] = s.measure*flux.flux[r];
            if (!boundary) {
                if (!face.numerical(roe,grid.options.upw_coeff,zero,unit,zero,physical,flux,grid.options.entropy_fix)) return false;
                for (unsigned r=0; r<width; ++r) out[stride()+r*width+k] = s.measure*flux.flux[r];
            }
        }
        return true;
    }
    // Для физической границы возвращает один диагональный блок. Внешние
    // данные и скорость сетки уже выражены в осях текущей площадки.
    AERO_HOST_DEVICE bool physical_block(MeshIndex f,const double* left,const double* initial,
            double* out,double wn=0.,const FreeBoundaryRules* rules=nullptr) const {
        const auto& s=grid.surfaces[f];
        return boundary_detail::block(grid.dim,grid.patches.by_patch[s.patch],grid.patches.free_rules,
            left,initial,s.area,grid.options.gamma,out,grid.patches.profile(f-grid.edges),wn,rules);
    }
    // Каждая площадка единожды вычисляет свои производные и пишет только в свою память.
    AERO_HOST_DEVICE bool face_derivatives(MeshIndex f,const double* u,const double* initial,double* out) const {
        const auto& s=grid.surfaces[f];
        if (f>=grid.edges && s.sector) {
            for (unsigned k=0;k<stride();++k) out[k]=0.;
            return true;
        }
        const double* left=grid.node_row(u,s.begin);
        if (grid.options.background.active()) return linear_blocks(f,out);
        const bool outer=f>=grid.edges;
        double wn=0.;
        bool exterior=false;
#ifdef AERO_HAS_ROTATION
        const auto* link=motion.links?motion.links+f:nullptr;
        // Метка 0 в графе стыков обозначает старый farfield с заданным
        // вторым состоянием для задачи Римана. У него нет столбца соседа.
        exterior=link && outer && !s.patch;
        if (link || motion.speed) {
            wn=link?link->wn:motion.speed[f];
            if (outer && !exterior) {
                const rotation::BoundaryProjection prescribed(rotation::boundary_turn(motion,f),grid,f,initial);
                return physical_block(f,left,prescribed.state(),out,wn,prescribed.data());
            }
        }
#endif
        if (outer && !exterior) return physical_block(f,left,grid.boundary_initial(initial,f),out);
        const double* right=outer?grid.boundary_initial(initial,f):grid.node_row(u,s.end);
        const double* neighbour_state=right;
        EdgeFluxJacobian edge;
#ifdef AERO_HAS_ROTATION
        double projected[5];
        if (link && s.measure>0.) {
            rotation::project_neighbour(*link,grid.components(),right,projected);
            neighbour_state=projected;
        }
        // У чистой связи P/K нет нормали, поэтому задачи Римана здесь нет.
        if (link && s.measure==0.) edge={};
        else
#endif
        {
            const euler_detail::FaceStates states={grid.dim,left,neighbour_state,s.area,
                                                   grid.options.gamma,s.upwind(grid.options.upw_coeff)};
            const bool valid=
                grid.options.turkel_min_mach ?
                    turkel::edge_jacobian(states,s.measure,roe,simplified,grid.options.turkel_min_mach,
                                          grid.options.entropy_fix,edge) :
                roe?roe_edge_jacobian(states,s.measure,edge,simplified,grid.options.entropy_fix,wn)
                                :lf_edge_jacobian(states,s.measure,edge,simplified,wn);
            if (!valid) return false;
        }
#ifdef AERO_HAS_ROTATION
        if (link && !outer && !rotation::contact_blocks(motion,f,grid.dim,s,left,neighbour_state,edge)) return false;
        if (link && !outer && !rotation::complete_link(*link,grid.dim,grid.options.gamma,
                                                      left,right,s.measure>0.,edge)) return false;
#endif
        const unsigned count=stride();
        for (unsigned k=0;k<count;++k) {
            out[k]=edge.left[k];
            if (!outer) out[count+k]=edge.right[k];
        }
        return true;
    }
    // Вычисляет производные потока площадки по состояниям её узлов.
    AERO_HOST_DEVICE bool differentiate(MeshIndex f,const double* u,const double* initial) const {
        return face_derivatives(f,u,initial,face_block(f));
    }
#ifdef AERO_HAS_ROTATION
    rotation::LinearMotion motion{}; // Положение и коэффициенты ALE текущей сборки.
#endif
    sponge::SteadySource absorption{}; // Источник пространственной диагонали, общий для BJ и CSGS.
    // Каждый исполнитель владеет одной строкой плотного блока (GPU) или всем блоком (CPU).
    // Одна и та же формула обрабатывает обычное ребро, границу и кратные связи.
    template<bool direct=false>
    AERO_HOST_DEVICE bool assemble_equations(MeshIndex row, unsigned first, unsigned equations,
                                             const double* volumes, double dt) const {
        const MeshIndex i = node(row);
        const unsigned width = grid.components();
        const unsigned stride = width*width;
        const auto constraint=grid.options.wall_state(i,width-2);
        // Для проекции работы нужна вся строка. Только на стенке выполняем
        // её одним потоком, остальные компоненты этой строки пропускаем.
        if (constraint.prescribed()) {
            if (first) return true;
            equations=width;
        }
        const unsigned offset = first*width;
        const unsigned count = equations*width;
        double diagonal[25] = {};
        const bool add_to_existing = viscous;
        if (viscous) {
            const auto diffusion = layout.view(values, rows[row], width, true);
            for (unsigned k = 0; k < count; ++k) diagonal[k] = diffusion[offset+k];
        }
        bool paired=false;
        for (MeshIndex p=grid.offsets[i]; p<grid.offsets[i+1]; ++p) {
            const auto entry = grid.incidence[p];
            const auto f=entry.face();
            double local[direct ? 50 : 1];
            if (direct && !face_derivatives(f,assembly_state,assembly_initial,local)) return false;
            // У каждой строки свой буфер в прямом режиме. В обычном режиме два конца
            // читают общую запись вычисленной грани. Ориентация и порядок суммы одинаковы.
            const double* pair=direct ? local : face_block(f);
            if (f >= grid.edges) {
                paired|=grid.surfaces[f].sector==1;
                const double* boundary=pair+offset;
                for (unsigned k=0; k<count; ++k) diagonal[k] += boundary[k];
                continue;
            }
            const auto slot = neighbour[p];
            if (!slot) continue;
            // Младший бит ориентации выбирает производную по своему узлу.
            // Сосед получит тот же блок с обратным знаком: так сохраняется баланс потока.
            const unsigned side=static_cast<unsigned>(entry.encoded&1);
            const double* own=pair+side*stride+offset;
            const double* other=pair+(side^1u)*stride+offset;
            const auto block = layout.view(values, slot/2, width, false);
            for (unsigned k=0; k<count; ++k) {
                diagonal[k] += entry.outward_flux(own[k]);
                const double contribution = entry.outward_flux(other[k]);
                if (add_to_existing || (slot&1)) block.add(offset+k, contribution);
                else block.set(offset+k, contribution);
                // Производные грани уже проверены. Переполнение возможно только при сложении связей.
                if (((slot&1) || block.neighbours) && !euler_detail::finite(block[offset+k])) return false;
            }
        }
        if (viscous) {
            bool wall = grid.options.wall && grid.options.wall[i];
            if (constraint.prescribed()) {
                constraint.matrix(grid.dim,viscosity::WallState::Diagonal{diagonal});
                for (MeshIndex p=rows[row]+1;p<rows[row+1];++p)
                    constraint.matrix(grid.dim,layout.view(values,p,width,false));
                wall=false;
            }
            for (unsigned r = 0; r < equations; ++r) {
                // Невязка импульса на неподвижной стенке тождественно нулевая.
                // Обнуляем всю пространственную строку уже после консервативной сборки.
                const bool fixed = wall && first+r > 0 && first+r+1 < width;
                if (fixed) for (unsigned c = 0; c < width; ++c) diagonal[r*width+c] = 0.;
                for (MeshIndex p = rows[row]+1; p < rows[row+1]; ++p) {
                    const auto block = layout.view(values, p, width, false);
                    for (unsigned c = 0; c < width; ++c) {
                        const unsigned k = (first+r)*width+c;
                        if (fixed) block.set(k, 0.);
                        else if (!euler_detail::finite(block[k])) return false;
                    }
                }
            }
        }
        // Проекция произведения берёт полусумму двух строк. Удвоение
        // только пространственной части даёт сумму потоков, а временной
        // блок и источники полного объёма попадут в результат ровно раз.
        if (paired) {
            for (unsigned k=0;k<count;++k) diagonal[k]*=2.;
            for (MeshIndex p=rows[row]+1;p<rows[row+1];++p) {
                const auto block=layout.view(values,p,width,false);
                for (unsigned k=offset;k<offset+count;++k) block.set(k,2.*block[k]);
            }
        }
        if (volumes) {
#ifdef AERO_HAS_ROTATION
            if (motion.frame.frozen && !constraint.prescribed())
                motion.frame.diagonal(i,grid.dim,volumes[i],first,equations,diagonal);
#endif
            if (absorption.rows.count)
                absorption.add_diagonal(i,volumes[i],width,first,equations,diagonal);
            double mass;
            if (!time_mass(i,volumes,dt,mass)) return false;
            // Матрицу P⁻¹ фиксируем по тому же U_n, что и в правой части.
            // Не храним отдельный массив плотных блоков на сетке.
            if (grid.options.turkel_min_mach) {
                turkel::TimeBlock time;
                if (!time_start.state || !time.prepare(grid.dim,time_start.at(row,i,width),grid.options.gamma,
                                                  grid.options.turkel_min_mach,true)) return false;
                constraint.project_time(time);
                time.add_matrix(mass,first,equations,diagonal);
            }
            for (unsigned r = 0; r < equations; ++r) {
                const unsigned k = first + r;
                double& coefficient = diagonal[r*width + k];
                if (spatial_diagonal) spatial_diagonal[row*width + k] = coefficient;
                coefficient += mass;
            }
        }
        const auto output = layout.view(values, rows[row], width, true);
        for (unsigned k=0; k<count; ++k) {
            if (!euler_detail::finite(diagonal[k])) return false;
            output.set(offset+k, diagonal[k]);
        }
        return true;
    }

    // При смене шага меняются только главные элементы блока. Берём сохранённое
    // пространственное значение напрямую, чтобы не вычитать старое большое V/dt.
    AERO_HOST_DEVICE bool update_time_diagonal(MeshIndex row, const double* volumes, double dt) const {
        const unsigned width = grid.components();
        double mass;
        if (!time_mass(node(row),volumes,dt,mass)) return false;
        const auto block = layout.view(values, rows[row], width, true);
        for (unsigned k = 0; k < width; ++k) {
            const double value = spatial_diagonal[row*width + k] + mass;
            if (!euler_detail::finite(value)) return false;
            block.set(k*width + k, value);
        }
        return true;
    }

    // Собирает одну строку блоков якобиана из потоковых вкладов.
    AERO_HOST_DEVICE bool assemble_row(MeshIndex row, const double* volumes, double dt) const {
        return assemble_equations(row, 0, grid.components(), volumes, dt);
    }

    // Один поток суммирует заданные уравнения блочной строки CSR.
    AERO_HOST_DEVICE void multiply_equations(MeshIndex row, unsigned first, unsigned equations,
                                              const double* x, double* y) const {
        const unsigned width = grid.components();
        double sum[5] = {};
        for (MeshIndex p=rows[row]; p<rows[row+1]; ++p) {
            const auto block = layout.view(values, p, width, p==rows[row]);
            const double* v = x+columns[p]*width;
            for (unsigned r=0; r<equations; ++r)
                for (unsigned c=0; c<width; ++c) sum[r] += block[(first+r)*width+c]*v[c];
        }
        for (unsigned r=0; r<equations; ++r) y[row*width+first+r] = sum[r];
    }
    // Вычисляет произведение одной блочной строки матрицы на вектор.
    AERO_HOST_DEVICE void multiply_row(MeshIndex row, const double* x, double* y) const {
        multiply_equations(row, 0, grid.components(), x, y);
    }

};
}
}
#endif
