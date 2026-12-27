#pragma once
#include "../timestep/node_step.h"
#include "../timestep/correction_filter.h"
#include "../residual/residual_detail.h"
#include "../explicit/explicit_stage.h"
#include "../io/diagnostic_fields.h"
#include "diffusion_geometry.h"
#include "face_geometry.h"
#include "../bc/sector_image.h"
#include "../mesh/turn.h"
#ifdef AERO_HAS_ROTATION
#include "../rotation/sa_contact.h"
#endif

namespace aero {
namespace turbulence {
// Определяет рабочую вязкость на входящей физической полуграни для узловой
// и модальной SA. При отсутствии profile записывает в inlet внешнее значение
// ambient. Для начального поля отрицательный inverse_distance отмечает стенку.
// Возвращает false при продолжении изнутри. Тогда разность и её производная
// равны нулю, поэтому в перенос и его диагональ не входит даже расход.
AERO_HOST_DEVICE inline bool inlet_value(const ProfileState* profile,double ambient,
                                          double inverse_distance,double& inlet) {
    inlet=ambient;
    if (!profile || !profile->present()) return true;
    if (!profile->columns || (profile->columns & NuTilde)) inlet=profile->nutilde;
    else if (profile->fallback==ProfileFallback::Interior) return false;
    else if (profile->fallback==ProfileFallback::Initial && inverse_distance<0.) inlet=0.;
    return true;
}

// Все индексы и указатели относятся к одной подобласти и одному исполнителю.
struct Transport {
    const SectorNode* seam=nullptr; // Только узлы, принадлежащие текущему рангу.
    double* moments=nullptr; // Две интегральные суммы, градиент SA и тензор скорости по узлам среза.
    MeshIndex seam_count=0; // Число локальных узлов среза.
    unsigned copies=0; // Порядок циклической группы для осевых узлов.
    rotation::Turn rotation{}; // Переход от первого среза ко второму в базисе скорости.
#ifdef AERO_HAS_ROTATION
    rotation::SaFaces sliding{}; // Расходы газа и данные стыков только для многоблочной задачи.
#endif
    bool collect_cfl=true; // Внутренней явной стадии нужен только остаток при известном dt.
    bool tiled_diffusion=false; // Явная стадия уже собрала диффузию в rate и diagonal на плитках AES.
    const double* node_frequency=nullptr; // Частота из узлового фильтра текущей явной стадии DDES.
    // Узловая оценка масштаба турбулентности.
    NodalFilter filter;
    GasFaces gas_faces; // При компактном размещении SA не хранит вторую таблицу тех же граней.
    View sa; // Только массивы, нужные уравнению SA на выбранном исполнителе.
    // Газовые данные для конвекции и источников SA.
    const viscosity::Gas *gas_nodes;
    // Связность и коэффициенты элементов.
    viscosity::CellTable cells;
    // Число элементов и внутренних рёбер.
    MeshIndex cell_count, edges;
    // Размерность задачи переноса.
    unsigned dim;
    // Массовые потоки газа через площадки.
    const EulerFluxResult *flux;
    const double* convection_correction; // Один ориентированный поток на внутреннее ребро, nullptr при первом порядке.
    const ProfileState* profiles; // Входное nu_tilde на физических площадках.
    // Узловые контрольные объёмы.
    const double *volume;
    // Соответствие собственной строки узлу.
    const MeshIndex *owned;
    // Число обрабатываемых строк переноса.
    MeshIndex count;
    viscosity::GradientStencil shared_geometry; // Таблица коэффициентов AES на том же исполнителе.
    double heat_to_diffusion; // Перевод теплового коэффициента AES в коэффициент диффузии SA.

    // Переводит номер обрабатываемой строки в номер собственного узла.
    AERO_HOST_DEVICE MeshIndex node(MeshIndex k) const { return owned ? owned[k] : k; }
    // В уравнении переноса разность с соседним значением нужна только при втекании.
    AERO_HOST_DEVICE double incoming_speed(residual_detail::OrientedFace side, double inverse_density) const {
        const double mass =
#ifdef AERO_HAS_ROTATION
            sliding.mass ? sliding.mass[side.face()] :
#endif
            flux[side.face()].flux[0];
        const double inward = -side.outward_flux(mass) * inverse_density;
        return inward > 0. ? inward : 0.;
    }
    // На CPU одна разность nu_tilde и один коэффициент обслуживают обе вершины
    // пары с противоположными знаками. Элементы независимы: каждый сохраняет
    // только свои восемь вкладов. Владельцы узлов затем суммируют их без атомиков.
    template<bool refresh=false>
    AERO_HOST_DEVICE void diffuse_element(MeshIndex e) const {
        const auto& cell=cells[e];
        const auto& stencil=sa.diffusion;
        const double* weights=stencil.pair_weights+stencil.shape[e];
        double working[8], sum[8]{};
        double working_sum=0.;
        for (unsigned i=0;i<cell.count;++i) {
            working[i]=sa.w[cell.node[i]];
            if (refresh) working_sum+=gas_nodes[cell.node[i]].density*working[i];
        }
        if (refresh) set_diffusivity(e,working_sum);
        for (unsigned i=0;i<cell.count;++i) for (unsigned j=i+1;j<cell.count;++j) {
            const double flow=(*weights++)*(working[j]-working[i]);
            sum[i]+=flow;
            sum[j]-=flow;
        }
        const double mean=stencil.element_mean[e];
        for (unsigned i=0;i<cell.count;++i)
            stencil.vertex_contributions[8*e+i]={mean*sum[i],::fabs(mean)*weights[i]};
    }
    // Значение вычисляется один раз на элемент и используется во всех прилегающих строках.
    AERO_HOST_DEVICE void set_diffusivity(MeshIndex e,double working_sum) const {
        sa.diffusion.element_mean[e]=sa.diffusion.molecular_mean[e]+working_sum*cells[e].inverse_count;
    }
    // Обновляет коэффициенты диффузии по текущей рабочей вязкости.
    template<bool host=false>
    AERO_HOST_DEVICE void refresh_diffusivity(MeshIndex e) const {
        if (host && sa.diffusion.vertex_contributions) { diffuse_element<true>(e); return; }
        const auto &cell = cells[e];
        double sum = 0.;
        for (unsigned j = 0; j < cell.count; ++j) {
            const auto n = cell.node[j];
            sum += gas_nodes[n].density*sa.w[n];
        }
        set_diffusivity(e,sum);
    }
    // Для обычных подобластей номера и смещения умещаются в 32 бита.
    // Беззнаковое сложение восстанавливает номер соседа в обоих форматах.
    template<class Index>
    AERO_HOST_DEVICE void add_pairs(const DiffusionEntry<Index>* terms,RowRange row,unsigned stride,
                                    MeshIndex first,MeshIndex center,double w,double& diffusion,double& diagonal) const {
        const Index e0=static_cast<Index>(first), n0=static_cast<Index>(center);
        for (auto pos=row.first;pos<row.end;pos+=stride) {
            const auto term=terms[pos];
            const double coupling=sa.diffusion.element_mean[e0+term.element]*term.geometry;
            diffusion+=coupling*(sa.w[n0+term.neighbour]-w);
            diagonal+=::fabs(coupling);
        }
    }
    // Добавляет вклад упакованной плотной диффузионной строки.
    AERO_HOST_DEVICE void element_diffusion(const DiffusionCell* blocks,RowRange row,double w,
                                    double& diffusion,double& diagonal) const {
        const unsigned neighbours = sa.diffusion.short_blocks ? 3u : static_cast<unsigned>(DiffusionCell::neighbours);
        for (auto pos=row.first;pos<row.end;++pos) {
            const auto& block=blocks[pos];
            const double mean=sa.diffusion.element_mean[block.element];
            double jump=0.;
            for (unsigned j=0;j<neighbours;++j)
                jump+=block.geometry[j]*(sa.w[block.node[j]]-w);
            diffusion+=mean*jump;
            diagonal+=::fabs(mean)*block.diagonal;
        }
    }
    // Добавляет диффузионные вклады объёмных элементов AES.
    template<bool host>
    AERO_HOST_DEVICE void add_volume_diffusion(MeshIndex i,double w,double& diffusion,double& diagonal) const {
        // Каждая ненулевая пара даёт приращение от разности рабочих вязкостей.
        // Коэффициенты могут иметь разный знак на косой сетке, поэтому в оценке
        // шага берём модуль каждого вклада до суммирования по элементам.
        const auto &stencil = sa.diffusion;
        if (!host) {
            diffuse_from_aes(i,w,diffusion,diagonal);
            return;
        }
        if (stencil.vertex_contributions) {
            for (auto k=filter.offsets[i];k<filter.offsets[i+1];++k) {
                const auto entry=filter.incidence[k];
                const auto contribution=stencil.vertex_contributions[entry];
                diffusion+=contribution.rate;
                diagonal+=contribution.diagonal;
            }
            return;
        }
        const auto row=stencil.rows[i];
        if (stencil.cell_rows) { element_diffusion(stencil.cell_rows,row,w,diffusion,diagonal); return; }
        const auto base_element = stencil.anchor ? stencil.anchor[i] : 0;
        const auto base_node = stencil.anchor ? i : 0;
        const unsigned stride=1;
        if (stencil.triples) {
            // Три разности имеют общий множитель. Сумма модулей геометрических
            // коэффициентов для диагонали уже известна на неподвижной сетке.
            // Сложение смещений без знака восстанавливает номер по модулю 2^32.
            const auto first=static_cast<std::uint32_t>(base_element);
            const auto center=static_cast<std::uint32_t>(base_node);
            for (auto pos=row.first;pos<row.end;pos+=stride) {
                const auto& group=stencil.triples[pos];
                const double mean=stencil.element_mean[first+group.element];
                double jump=0.;
                for (unsigned q=0;q<3;++q)
                    jump+=group.geometry[q]*(sa.w[center+group.neighbour[q]]-w);
                diffusion+=mean*jump;
                diagonal+=::fabs(mean)*group.diagonal;
            }
        } else if (stencil.local_terms) {
            add_pairs(stencil.local_terms,row,stride,base_element,base_node,w,diffusion,diagonal);
        } else {
            add_pairs(stencil.terms,row,stride,base_element,base_node,w,diffusion,diagonal);
        }
    }
    // Обход соответствует порядку заполнения плиток: сначала элементы узла,
    // внутри элемента — вершины по исходному номеру. Множитель вязкости
    // применяем к сумме по элементу один раз, как и при чтении готовой плитки.
    AERO_HOST_DEVICE void diffuse_from_aes(MeshIndex node,double w,double& rate,double& diagonal) const {
        for (auto p=filter.offsets[node]; p<filter.offsets[node+1]; ++p) {
            const auto entry=filter.incidence[p], e=entry/8;
            const unsigned local=static_cast<unsigned>(entry%8);
            const auto& cell=cells[e];
            const auto term=vertex_diffusion<false>(shared_geometry,cell,local,heat_to_diffusion,sa.w,w,collect_cfl);
            add_diffusion(term,sa.diffusion.element_mean[e],collect_cfl,rate,diagonal);
        }
    }
    // Суммирует ориентированные интегралы для рабочего скаляра и тензора скорости.
    // На оси усредняем циклическую группу. Для двух секторов в поперечной
    // плоскости сохраняется весь блок тензора, включая его анизотропную часть.
    AERO_HOST_DEVICE void sector_gradients(MeshIndex slot,double* dw,VelocityGradient& du) const {
        const auto row=seam[slot];
        const unsigned n=row.step()?2:copies;
        for (unsigned k=0;k<n;++k) {
            const auto* src=moments+SectorNode::moments(dim)*(k?row.mate:slot)+2;
            auto turn=rotation;
            if (!k) {turn.sine=0.;turn.cosine=1.;}
            else if (row.step()) turn.sine*=-row.step();
            else {
                const double angle=::atan2(rotation.sine,rotation.cosine)*k;
                turn.sine=::sin(angle);
                turn.cosine=::cos(angle);
            }
            double vector[3]{},tensor[3][3]{};
            for (unsigned a=0;a<dim;++a) {
                vector[a]=src[a];
                for (unsigned b=0;b<dim;++b) tensor[a][b]=src[dim+a*dim+b];
                turn.apply(dim,tensor[a]);
            }
            turn.apply(dim,vector);
            const double scale=row.step()?1.:1./copies;
            for (unsigned a=0;a<dim;++a) {
                dw[a]+=scale*vector[a];
                double column[3]{};
                for (unsigned b=0;b<dim;++b) column[b]=tensor[b][a];
                turn.apply(dim,column);
                for (unsigned b=0;b<dim;++b) du(b,a)+=scale*column[b];
            }
        }
    }

    // Завершает строку шва после обмена интегралами. У источника одна
    // физическая частота и один объём на обе записи пары.
    AERO_HOST_DEVICE void finish_sector(MeshIndex slot,bool frozen,bool save) const {
        const auto row=seam[slot];
        const auto i=row.node;
        if (sa.zero_working_viscosity(i)) return;
        const auto stride=SectorNode::moments(dim);
        const auto* own=moments+slot*stride;
        const auto* mate=moments+row.mate*stride;
        double dw[3]{};
        VelocityGradient du{};
        sector_gradients(slot,dw,du);
        const double inv=reciprocal(volume[i]);
        const double frequency=frozen?sa.frequency[i]:production_frequency(dim,du,inv);
        if (!frozen && save) sa.frequency[i]=frequency;
        finish_transport(i,own[0]+(row.step()?mate[0]:0.),own[1]+(row.step()?mate[1]:0.),dw,frequency,inv,
                         !frozen && !save);
    }
    // Схема первого порядка по потоку массы сохраняет постоянное nu_tilde и при
    // переменной плотности. На втекании используем набегающий поток, на вытекании — значение узла.
    template <bool reuse_gas, bool host, bool axial,bool shared=false,bool from_node_filter=false,
              bool staged=false>
    // Записывает коэффициенты строки k для переноса рабочей переменной модели SA.
    AERO_HOST_DEVICE void assemble_sa_row(MeshIndex k, bool save_rotation) const {
        const auto i = node(k);
        // Первый обход на новом газе собирает длину DDES в том же узле, где
        // она нужна источнику. В повторных итерациях SA меняется только nu_tilde.
        if (host && !reuse_gas && filter.points && sa.inverse_distance[i]>=0.) filter.gather<true>(i);
        if (sa.zero_working_viscosity(i)) {
            sa.rate[i] = sa.diagonal[i] = 0.;
            return;
        }
        const auto &gas = gas_nodes[i];
        const double w = sa.w[i];
        double advection = 0., diffusion = 0., diagonal = 0., dw[3]{};
        double* partial=nullptr;
        VelocityGradient velocity_gradient{};
        const double inverse_density = reciprocal(gas.density);
        const auto faces = shared ? gas_faces.row(i) : sa.face_rows[i];
        for (auto pos = faces.first; pos < faces.end; pos += (host ? 1 : sa.face_stride)) {
            const AxisFace compact=axial ? sa.axis_faces[pos] : AxisFace{};
            const FaceTerm general = shared ? gas_faces.read(i,pos,edges,dim) :
                                     !axial && !host && sa.face_columns.area ? sa.face_columns.read(pos,dim) :
                                     axial ? FaceTerm{} : sa.face_terms[pos];
            const FaceTerm* face=&general;
            const residual_detail::OrientedFace orientation{axial ? compact.side_axis/4 : face->encoded};
            const bool edge = orientation.face() < edges;
            // Запись газовой невязки на шве не является потоком через вход.
            if (!edge && moments) {
                const auto s=gas_faces.faces[orientation.face()];
                if (s.sector) {
                    if (s.sector<=2) partial=moments+s.end*SectorNode::moments(dim);
                    continue;
                }
            }
            const auto j = axial ? compact.neighbour : face->neighbour;
            // В серии скалярных итераций поток газа на ребре один и тот же.
            const double incoming = reuse_gas && sa.incoming ? sa.incoming[pos] : incoming_speed(orientation, inverse_density);
            if (!reuse_gas && save_rotation && sa.incoming)
                sa.incoming[pos] = incoming;
            double jump = 0.;
#ifdef AERO_HAS_ROTATION
            if (sliding.auxiliary(orientation.face(),j)) continue;
            const auto* contact=sliding.at(orientation.face(),edges);
            if (contact) {
                jump=contact->working-w;
                const double coefficient=contact->conductance(gas.density,w);
                diffusion+=coefficient*jump;
                if (collect_cfl) diagonal+=coefficient*inverse_density;
            } else
#endif
            if (edge) jump = sa.w[j] - w;
            else if (incoming > 0.) {
                const auto index = orientation.face()-edges;
                double inlet;
                if (!inlet_value(profiles ? profiles+index : nullptr,sa.ambient,sa.inverse_distance[i],inlet))
                    continue;
                jump = inlet-w;
            }
            advection += incoming * jump;
            if (collect_cfl) diagonal+=incoming;
            if (convection_correction && edge) {
                // Владелец ребра вычислил добавочный поток один раз. После смены
                // нормали два узла получают противоположные вклады в перенос rho*nu_tilde.
                const double outward = orientation.outward_flux(convection_correction[orientation.face()]) * inverse_density;
                advection -= outward;
                // При явном шаге учитываем дополнительный отбор из узла в ограничении CFL.
                // На входящей грани неотрицательность уже обеспечивает неотрицательное значение на грани.
                if (collect_cfl && !reuse_gas && !save_rotation && incoming == 0. && outward > 0. && w > 0.)
                    diagonal += outward / w;
            }
            double jump_u[3]{};
            if (!reuse_gas && (!from_node_filter || moments) && edge)
                for (unsigned n=0;n<dim;++n) {
                    const double adjacent=
#ifdef AERO_HAS_ROTATION
                        contact ? contact->velocity[n] :
#endif
                        gas_nodes[j].velocity[n];
                    jump_u[n]=adjacent-gas.velocity[n];
                }
            // На осевой площадке ненулевая только одна колонка градиента.
            // Индексы трёх мест постоянны. Активный диапазон задаёт геометрия грани.
            for (unsigned m=0;m<3;++m) {
                if (axial ? m != compact.side_axis%4 : m >= dim) continue;
                const double area=axial ? compact.area : face->area[m];
                dw[m]+=area*jump;
                if (!reuse_gas && (!from_node_filter || moments) && edge)
                    for (unsigned n=0;n<dim;++n) velocity_gradient(n,m)+=area*jump_u[n];
            }
        }
        const double inv_volume = reciprocal(volume[i]);
        // Динамический коэффициент находится под дивергенцией (А.3).
        // На плотность узла делятся только диффузионная строка и её оценка CFL.
        double diffusion_diagonal=0.;
        // В явном DDES при наличии плиток сначала читаем промежуточную
        // сумму. Ниже эта же строка получит полную невязку и оценку шага.
        if (staged) {
            // На плитках собрана объёмная часть, потоки через стыки уже в diffusion.
            diffusion+=sa.rate[i];
            diffusion_diagonal=sa.diagonal[i];
        } else add_volume_diffusion<host>(i,w,diffusion,diffusion_diagonal);
        diffusion*=inverse_density;
        diagonal+=diffusion_diagonal*inverse_density;
        if (partial) {
            partial[0]=advection+diffusion;
            partial[1]=diagonal;
            for (unsigned a=0;a<dim;++a) {
                partial[2+a]=dw[a];
                for (unsigned b=0;b<dim;++b) partial[2+dim+a*dim+b]=velocity_gradient(a,b);
            }
            return;
        }
        // Пока Ньютон уточняет только рабочую вязкость, поле скорости неизменно.
        const double frequency=reuse_gas ? sa.frequency[i] : from_node_filter ? node_frequency[i] :
            production_frequency(dim,velocity_gradient,inv_volume);
        if (!reuse_gas && save_rotation)
            sa.frequency[i] = frequency;
        finish_transport(i,advection+diffusion,diagonal,dw,frequency,inv_volume,!reuse_gas && !save_rotation);
    }

    // Единый узловой источник для локальной строки и суммы частей шва.
    // flux и diagonal интегральные, dw — интеграл градиента до деления на объём.
    AERO_HOST_DEVICE void finish_transport(MeshIndex i,double flux_sum,double diagonal,const double* dw,
                                           double frequency,double inv_volume,bool cached) const {
        const double w=sa.w[i],nu=sa.nodal_material[i].nu;
        double grad2=0.;
        for (unsigned m=0;m<dim;++m) {
            const double derivative=dw[m]*inv_volume;
            grad2+=derivative*derivative;
        }
        // В DDES меняется длина во всех членах источника SA. Скорость фиксирована
        // на внутренних итерациях BDF, но ν_t пересчитываем по текущему nu_tilde.
        double inverse=sa.inverse_distance[i];
        const double chi=w/nu;
        // В явной стадии fv1 уже использовалась в вязком потоке газа.
        // При уточнении BDF рабочая вязкость меняется и демпфирование считаем заново.
        const double damp=cached ? sa.nodal_material[i].damping :
                          (inverse!=0. || sa.ddes ? fv1(chi) : 0.);
        const double source=source_rate_from_chi(w,nu,chi,damp,frequency,inverse,sa.ddes ? sa.ddes+i : nullptr);
        sa.rate[i] = flux_sum * inv_volume + cb2 / sigma * grad2 + source * w;
        sa.diagonal[i]=collect_cfl ? diagonal*inv_volume+::fabs(source) : 0.;
    }
    // Геометрия площадок едина для всей подобласти. У осевой площадки
    // нужна одна компонента площади, у произвольной — все компоненты.
    template<bool reuse_gas,bool host=false,bool from_node_filter=false>
    AERO_HOST_DEVICE void residual(MeshIndex k,bool save_rotation) const {
        if (!sa.face_rows) assemble_sa_row<reuse_gas,host,false,true,from_node_filter>(k,save_rotation);
        else if (sa.axis_faces) assemble_sa_row<reuse_gas,host,true,false,false>(k,save_rotation);
        else assemble_sa_row<reuse_gas,host,false,false,from_node_filter>(k,save_rotation);
    }
};
enum class Operation {
    Residual,
    Explicit,
    SaveStart, RestoreStart,
    SaveBackup,
    RestoreBackup,
    CommitHistory,
    PredictRate, // Начальное приближение steady по пространственным скоростям на принятых слоях.
    Relax,         // Обычная диагональная поправка, запоминает направление для следующей пробы.
    Extrapolate,   // Геометрическая проба по двум последовательным диагональным поправкам.
    RestorePlain,  // Восстанавливает обычное поле при отклонении геометрической пробы.
    StartFiltered, // Первая демпфированная поправка без чтения истории.
    Filtered,      // Демпфирует диагональную поправку по последнему принятому изменению.
    StartDeferred, // Сохраняет начало резервной итерации и выполняет первый диагональный проход.
    JoinSector, // Завершает перенос после получения интегралов парной стороны.
    JoinFrozenSector, // То же на внутренних итерациях SA с сохранённой частотой.
    FrozenRows,    // Обновляет строки на промежуточном поле при прежней добавке к потоку.
    FinishDeferred // Завершает второй проход и принимает долю суммарного изменения.
};
// При первом контроле BDF можно за тот же обход сохранить начало пробного шага.
enum class Norm { Rate, Bdf, SaveStartBdf };
// Поле и временные коэффициенты одной явной или неявной стадии переноса SA.
struct Step {
    // Пространственный оператор рабочего поля.
    Transport transport;
    // Стадия явного интегратора.
    explicit_detail::Stage stage;
    // Шаг и коэффициенты временных слоёв неявной формулы.
    double dt, leading, history;
    // Узловые псевдошаги стационарного режима.
    NodeSteps local_steps;
    // Требуется сохранить поле начала стадии.
    bool save_stage_start;
    bool keep_gas; // Давление, плотность и скорость фиксированы между итерациями скалярного уравнения.
    double prediction_ratio = 0.; // Отношение текущего минимального псевдошага к предыдущему.
    // CPU может совместить обновление строк с нормой, GPU — выполнить отдельные ядра.
    template<class Diffusivity, class UpdatedNorm, class CurrentNorm>
    double evaluate_norm(Norm mode, bool refresh, const Diffusivity& diffusivity,
                         const UpdatedNorm& updated, const CurrentNorm& current) const {
        if (!refresh) return current(mode);
        diffusivity();
        return updated();
    }
    // Погрешность дискретного уравнения на новом слое BDF в единицах рабочей вязкости.
    AERO_HOST_DEVICE double defect(MeshIndex i) const {
        const auto &s = transport.sa;
        const double previous = history ? history * (s.old[i] - s.previous[i]) : 0.;
        return leading * (s.w[i] - s.old[i]) - previous - local_steps.at(i, dt) * s.rate[i];
    }
    // Диагональ содержит временной член и оценку производной пространственного
    // оператора. Справа всегда стоит полный текущий дефект, включая поток выбранной схемы.
    AERO_HOST_DEVICE double point_correction(MeshIndex i) const {
        return -defect(i)/(leading + local_steps.at(i,dt)*transport.sa.diagonal[i]);
    }
    // Вычисляет пробное узловое значение из полного дефекта выбранной схемы.
    // Обычный шаг сохраняет δ для геометрической пробы. Проба перед записью нового
    // поля сохраняет обычное значение для отката. Следующий обычный шаг или начало
    // демпфирования заново заполняет буфер, так что достаточно одного числа на узел.
    AERO_HOST_DEVICE void relax_node(MeshIndex i, Operation op) const {
        const auto& sa = transport.sa;
        const double w = sa.w[i];
        const double delta = point_correction(i);
        double& saved = sa.plain_update[i];
        double next = w + delta;
        if (op == Operation::Extrapolate) {
            const double candidate = extrapolated_viscosity(next,delta,saved);
            saved = next < 0. ? 0. : next;
            next = candidate;
        } else if (op == Operation::Relax) {
            saved = delta;
        } else {
            // Первая фильтрованная итерация начинает собственную историю.
            // В последующих вычитается доля изменения после проекции на w ≥ 0.
            const double change = CorrectionFilter::change(delta,op == Operation::Filtered ? saved : 0.);
            next = w + change;
        }
        sa.w[i] = sa.zero_working_viscosity(i) || next < 0. ? 0. : next;
        if (op == Operation::StartFiltered || op == Operation::Filtered) saved = sa.w[i]-w;
    }
    // Пока разность потоков зафиксирована, два прохода обновляют низкий порядок,
    // источники и диффузию. Сохранённое начало занимает тот же буфер, который
    // на предыдущем этапе хранил последнюю демпфированную поправку.
    template<bool first>
    AERO_HOST_DEVICE void deferred_update(MeshIndex i) const {
        const auto& sa = transport.sa;
        const double w = sa.w[i];
        if (first) sa.plain_update[i] = w;
        if (sa.zero_working_viscosity(i)) {
            sa.w[i] = 0.;
            return;
        }
        const double next = w + point_correction(i);
        const double positive = next < 0. ? 0. : next;
        sa.w[i] = first ? positive : sa.plain_update[i]+.4*(positive-sa.plain_update[i]);
    }
    // Решает самостоятельную задачу релаксации по заданной линии узлов.
    AERO_HOST_DEVICE void relax_line(MeshIndex segment) const {
        auto& sa=transport.sa;
        const auto rows=sa.lines.segments[segment];
        const unsigned count=static_cast<unsigned>(rows.end-rows.first);
        double upper[SaLines::length], correction[SaLines::length];
        for (unsigned k=0;k<count;++k) {
            const auto vertex=sa.lines.vertices[rows.first+k];
            const auto i=vertex.node;
            const double h=local_steps.at(i,dt);
            const double diagonal=leading+h*sa.diagonal[i];
            const double residual=sa.zero_working_viscosity(i) ? 0. : -defect(i);
            const double plain=sa.w[i]+residual/diagonal;
            sa.plain_update[i]=sa.zero_working_viscosity(i) || plain<0. ? 0. : plain;
            double scale=h*(sa.nodal_material[i].nu+sa.w[i])/transport.volume[i];
            const double sum=vertex.left+vertex.right;
            // Неточная производная ограничена фактической диагональю переноса.
            // Временной член leading сохраняет строгое диагональное преобладание.
            if (sum>0.) scale=::fmin(scale,h*sa.diagonal[i]/sum);
            const double left=scale*vertex.left;
            const double pivot=diagonal-(k ? left*upper[k-1] : 0.);
            upper[k]=scale*vertex.right/pivot;
            correction[k]=(residual+(k ? left*correction[k-1] : 0.))/pivot;
        }
        for (unsigned end=count;end>0;--end) {
            const unsigned k=end-1;
            if (end<count) correction[k]+=upper[k]*correction[k+1];
            const auto i=sa.lines.vertices[rows.first+k].node;
            const double next=sa.w[i]+correction[k];
            sa.w[i]=sa.zero_working_viscosity(i) || next<0. ? 0. : next;
        }
    }
    // Выполняет выбранное обновление одной компоненты поля SA.
    AERO_HOST_DEVICE void apply(Operation op, MeshIndex k) const {
        const auto i = transport.node(k);
        const auto &s = transport.sa;
        switch (op) {
        case Operation::StartDeferred: deferred_update<true>(i); break;
        case Operation::FinishDeferred: deferred_update<false>(i); break;
        case Operation::JoinSector:
        case Operation::JoinFrozenSector:
        case Operation::FrozenRows: break; // Исполнитель обновляет элементы и строки отдельными обходами.
        case Operation::Relax:
        case Operation::Extrapolate:
        case Operation::StartFiltered:
        case Operation::Filtered: relax_node(i,op); break;
        case Operation::RestorePlain:
            s.w[i] = s.zero_working_viscosity(i) ? 0. : s.plain_update[i];
            break;
        case Operation::Residual:
            transport.residual<false>(k, keep_gas);
            break;
        case Operation::SaveStart:
            s.old[i] = s.w[i];
            break;
        case Operation::PredictRate: {
            // В steady буфер предыдущего слоя BDF2 свободен. Начальная скорость
            // берётся до изменения газа, новый баланс SA проверяется после пробы.
            const double rate = s.rate[i];
            const double predicted = prediction_ratio ? rate + prediction_ratio * (rate-s.previous[i]) : rate;
            const double next = s.old[i] + local_steps.at(i,dt) * predicted;
            s.previous[i] = rate;
            s.w[i] = s.zero_working_viscosity(i) ? 0. : (::fabs(next)<=max_finite_double ? ::fmax(0.,next) : s.old[i]);
            break;
        }
        case Operation::RestoreStart:
            s.w[i] = s.old[i];
            break;
        case Operation::SaveBackup:
            s.backup[i] = s.w[i];
            break;
        case Operation::RestoreBackup:
            s.w[i] = s.backup[i];
            break;
        case Operation::CommitHistory:
            s.previous[i] = s.old[i];
            break;
        case Operation::Explicit:
            s.advance_explicit(i,stage,dt,save_stage_start);
            break;
        }
    }
    // После изменения nu_tilde считаем строку заново и сразу используем
    // полученную правую часть для нормы BDF. Отдельный проход по полю не нужен.
    template<bool host>
    AERO_HOST_DEVICE double updated_defect(MeshIndex k) const {
        transport.residual<true,host>(k,false);
        return magnitude(Norm::Bdf,k);
    }
    // Возвращает модуль величины SA, выбранной для контроля сходимости.
    AERO_HOST_DEVICE double magnitude(Norm norm, MeshIndex k) const {
        const auto i = transport.node(k);
        const auto &s = transport.sa;
        if (norm == Norm::SaveStartBdf) {
            s.old[i] = s.w[i];
            norm = Norm::Bdf;
        }
        if (norm==Norm::Bdf && s.zero_working_viscosity(i)) return ::fabs(s.w[i]);
        double value = norm == Norm::Bdf ? defect(i) : s.rate[i];
        // При нулевом значении рабочей вязкости допускается только неотрицательное обновление.
        if (norm == Norm::Bdf && s.w[i] == 0. && value > 0.)
            value = 0.;
        return ::fabs(value) <= max_finite_double ? ::fabs(value) : HUGE_VAL;
    }
    // Включает одну строку в редукцию максимума, одинаковую для CPU и GPU.
    AERO_HOST_DEVICE static void include_magnitude(double value, double& maximum) {
        if (value > maximum) maximum = value;
    }

    // В обычном обходе норма вычисляется по уже подготовленным узловым данным.
    AERO_HOST_DEVICE void collect_maximum(Norm which, MeshIndex row, double& maximum) const {
        include_magnitude(magnitude(which,row), maximum);
    }

};
}
}
