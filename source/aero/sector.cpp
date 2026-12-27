#include "../cv/mesh_geometry.h"
#include "case_geometry.h"
#include "symmetry.h"
#include "partition_operator.h"
#include "../parallel/parallel_for.h"
#include "../initial/initial.h"
#include "mpi_periodic_detail.h"
#include "../io/settings.h"
#include <cstring>

namespace aero {
using namespace periodic_mpi;
namespace {
// Дополняет пару осью блока и проверяет, что поворот коммутирует с движением сетки.
// Возвращает преобразование из первого среза во второй в исходных координатах.
PeriodicPair sector_settings(const RunSettings& run,const CaseGeometry& geometry) {
    if (geometry.periodic() || geometry.boundaries.sectors.size()!=1)
        throw MeshError("rotational_periodic requires one pair without translations");
    auto p=geometry.boundaries.sectors.front();
#ifdef AERO_HAS_ROTATION
    if (!run.rotation_blocks.empty()) {
        const auto& block=run.rotation_blocks.front();
        if (!p.has_center) p.center=block.center;
        if (!coordinate_length(p.axis)) p.axis=block.axis;
        if (coordinate_length(cross3(block.axis,p.axis))>1.e-10 ||
            coordinate_length(cross3(block.axis,p.center-block.center))>1.e-10)
            throw MeshError("rotational_periodic: axis differs from rotation axis");
        // Неподвижный профиль должен сохранять одну и ту же частоту
        // гашения на двух образах узла при любом повороте сетки.
        for (const auto& layer:run.sponge.profiles)
            if (!layer.invariant(block.center,block.axis))
                throw MeshError("rotational_periodic requires axisymmetric sponge");
        return p;
    }
#endif
    if (!p.has_center || !coordinate_length(p.axis))
        throw MeshError("rotational_periodic requires center and axis without rotation");
    for (const auto& layer:run.sponge.profiles)
        if (!layer.invariant(p.center,p.axis))
            throw MeshError("rotational_periodic requires axisymmetric sponge");
    return p;
}

// По глобальному ключу находит исходный локальный узел или ребро в сортированных таблицах.
// Владелец меньшего конца видит все ячейки ребра независимо от разреза MPI.
Id local_index(const MeshPartition& part,Key key) {
    const auto node=[&](Id global) -> Id {
        const auto it=std::lower_bound(part.nodes.begin(),part.nodes.end(),global);
        if (it==part.nodes.end() || *it!=global) throw MeshError("rotational_periodic: missing endpoint");
        return it-part.nodes.begin();
    };
    const auto a=node(key.first);
    if (key.first==key.second) return a;
    const auto b=node(key.second);
    const auto m=part.mesh.view();
    const auto range=std::equal_range(m.edge_begin,m.edge_begin+m.edge_count,a);
    const auto last=m.edge_end+(range.second-m.edge_begin);
    const auto it=std::lower_bound(m.edge_end+(range.first-m.edge_begin),last,b);
    if (it==last || *it!=b) throw MeshError("rotational_periodic: missing edge");
    return it-m.edge_end;
}
}

// Сборщик работает только на этапе подготовки. Обмен затрагивает срезы и
// межпроцессные рёбра на них, полного цилиндра ни на одном ранге не возникает.
struct SectorAssembly {
    const MeshPartition& part; // Локальная сетка с исходными номерами.
    MedianDual& dual; // Изменяемые объёмы и площади контрольных поверхностей.
    const SectorMap& sector; // Соответствие узлов и поворот в осях сетки.
    double* swept; // Интегралы w·n на рёбрах, объём/время. В покое отсутствуют.

    // Меняет местами геометрические доли в weights и рабочие объёмы в dual.
    static void swap_weights(MedianDual& dual,std::vector<std::pair<Id,double>>& weights) {
        for (auto& item:weights) std::swap(dual.volumes_[item.first],item.second);
    }

    // Возвращает направление исходного ребра e, чтобы согласовать знак при другой нумерации.
    Coordinate direction(Id e) const {
        const auto m=part.mesh.view();
        return m.coordinate(m.edge_end[e])-m.coordinate(m.edge_begin[e]);
    }

    // Пересылает владельцу парного элемента объём либо ориентированную
    // площадь и интеграл скорости. Векторы уже в осях получателя.
    void send(const SectorLinks& links,Messages& out) const {
        for (const auto& entry:links) {
            const auto key=entry.first;
            const auto& link=entry.second;
            const auto i=local_index(part,key);
            if (!link.step) {
                // На оси сумма повёрнутых копий равна осевой проекции, умноженной
                // на число секторов. Тот же множитель объёма сокращается.
                if (key.first!=key.second) {
                    auto& area=dual.edge_areas_[i];
                    const auto axis=sector.pair.axis;
                    area=vector(axis*dot3(axis,point(area)));
                }
                continue;
            }
            auto& msg=out[link.mate.rank];
            put(msg,link.mate.key);
            if (key.first==key.second) {
                put_real(msg,dual.volumes_[i]);
                put_real(msg,dual.min_heights_[i]);
                continue;
            }
            auto dir=direction(i),area=point(dual.edge_areas_[i]);
            const auto turn=sector.turn(link.step);
            turn.apply(3,dir.begin());
            turn.apply(3,area.begin());
            put(msg,dir);
            put(msg,area);
            if (swept) put_real(msg,swept[i]);
        }
    }

    // У парных узлов будет одна сумма невязок и один объём. Сдвоенное
    // ребро получает по половине общей площадки в каждой из двух строк.
    void receive(Reader& r) const {
        const auto key=r.key();
        const auto i=local_index(part,key);
        if (key.first==key.second) {
            dual.volumes_[i]+=r.real();
            dual.min_heights_[i]=std::min(dual.min_heights_[i],r.real());
            return;
        }
        const double sign=dot3(direction(i),r.point())>0. ? 1. : -1.;
        auto& area=dual.edge_areas_[i];
        area=vector((point(area)+r.point()*sign)*.5);
        if (swept) swept[i]=.5*(swept[i]+sign*r.real());
    }

    // Второй конец общего ребра получает готовый поток по штатному MPI-обмену,
    // но для спектрального CFL ему также нужна исправленная мера площадки.
    void share_areas(const SectorLinks& links,const Processes& world) const {
        if (world.size==1) return;
        exchange(world,[&](Messages& out) {
            for (const auto& entry:links) {
                const auto key=entry.first;
                if (key.first==key.second) continue;
                const auto i=local_index(part,key);
                const auto rank=part.node_owners[part.mesh.view().edge_end[i]];
                if (rank==world.rank) continue;
                put(out[rank],key);
                put(out[rank],point(dual.edge_areas_[i]));
                if (swept) put_real(out[rank],swept[i]);
            }
        },[&](Reader& r,int) {
            const auto i=local_index(part,r.key());
            dual.edge_areas_[i]=vector(r.point());
            if (swept) swept[i]=r.real();
        });
    }
};

// Проверяет настройки run и задаёт преобразование между срезами в g.
void prepare_sector_settings(const RunSettings& run,CaseGeometry& g) {
    g.sector.reset(new SectorMap);
    g.sector->pair=sector_settings(run,g);
}

// Применяет связи links к геометрии g. Проверка площадок checks и обмен
// вкладами на разрезе part используют одни и те же сообщения между процессами.
void periodic_mpi::assemble_sector(const RunSettings& run,const MeshPartition& part,const Processes& world,
                                   CaseGeometry& g,const SectorLinks& links,const FaceChecks& checks) {
    if (run.report_every || run.exact_solution!=ExactSolution::Off) {
        // Отчёт охватывает исходный сектор. У общей вершины две разные
        // геометрические доли, суммарный объём нужен только оператору.
        for (const auto& entry:g.sector->nodes) if (entry.second.step) {
            const auto node=local_index(part,{entry.first,entry.first});
            g.sector_weights.emplace_back(node,g.dual->view().volumes[node]);
        }
    }
    double* swept=nullptr;
#ifdef AERO_HAS_ROTATION
    if (g.motion && g.motion->moving()) swept=g.motion->flux.data();
#endif
    const SectorAssembly assembly{part,*g.dual,*g.sector,swept};
    const auto turn=g.sector->turn(1);
    checks.exchange_geometry(world,g.dual->view(),&turn,
        [&](Messages& out) { assembly.send(links,out); },
        [&](Reader& r,int) { assembly.receive(r); });
    assembly.share_areas(links,world);
}

// Объёмы GPU к этому моменту уже загружены. Report и ExactError копируют
// веса в конструкторе, поэтому дополнительных массивов на шаге нет.
void CaseGeometry::swap_sector_weights(bool finish) {
    if (sector_weights.empty()) return;
    SectorAssembly::swap_weights(*dual,sector_weights);
    if (finish) decltype(sector_weights)().swap(sector_weights);
}

// Нормали площадок уже выражены в осях импульса. Пересечение ограничений
// вычисляется один раз на CPU, в том числе для общих вершин соседних меток.
void PartitionOperator::bind_symmetry(const MeshPartition& part,const ResidualFrame& frame) {
    SymmetryBuilder builder(symmetry_,grid_.dim);
    for (Id f=grid_.edges;f<grid_.faces;++f) {
        const auto& s=surfaces_[f];
        builder.add(s,grid_.patches,s.begin,[&] {
            Coordinate velocity{};
#ifdef AERO_HAS_ROTATION
            if (motion_ && motion_->moving()) {
                const auto v=vector(motion_->block.velocity(part.mesh.view().coordinate(s.begin)));
                for (unsigned k=0;k<grid_.dim;++k) velocity[k]=frame.axis[k].dot(v);
            }
#else
            (void)part;
            (void)frame;
#endif
            return velocity;
        });
    }
}

// При старте меняем собственные узлы на CPU до обмена полями. Внутри шага
// исправляем только узлы с ограничениями, включая уже обновлённый кэш газа.
void PartitionOperator::apply_symmetry(std::vector<double>& field,bool host) {
    if (symmetry_.empty()) return;
    SymmetryUpdate work{symmetry_.data(),grid_.dim,grid_.options.background.active(),
                        field.data(),host ? nullptr : grid_.packed.gas,grid_.options.gamma};
#ifdef AERO_WITH_KOKKOS_GPU
    if (!host && gpu_) {
        work.rows=device_symmetry_;
        work.field=gpu_->active_grid().state;
        work.gas=gpu_->active_grid().geometry.packed.gas;
        project_symmetry(work,symmetry_.size(),true);
        return;
    }
#endif
    project_symmetry(work,symmetry_.size(),false);
}

// Нумеруем строки по первому срезу. Тогда на обоих процессах порядок пар
// в отправке и приёме совпадает даже при обратной нумерации второго среза.
void PartitionOperator::bind_sector(const SectorMap& map,const ResidualFrame& frame,bool cuda,bool sa) {
    const auto stride=sa?SectorNode::moments(grid_.dim):width_+1;
    sector_.reset(new SectorStorage(world_.size,stride));
    auto& storage=*sector_;
    storage.copies=static_cast<unsigned>(std::round(360./std::abs(map.pair.angle)));
    storage.transport=sa;
    storage.turn=map.turn(1);
    const auto axis=vector(map.pair.axis);
    if (grid_.dim==2) {
        storage.turn.axis=planar_axis(axis,frame.axis,[](double x,double y) {
            return x>1.e-10 || y>1.e-10;
        },"rotational_periodic requires a normal axis in 2D");
    } else for (unsigned k=0;k<3;++k) storage.turn.axis[k]=axis.dot(frame.axis[k]);

    const auto& background=grid_.options.background;
    if (background.active()) {
        double v[3]{};
        std::copy_n(background.velocity,grid_.dim,v);
        storage.turn.apply(grid_.dim,v);
        check_periodic_initial(v,background.velocity,grid_.dim,0,0);
    }
    std::map<Id,Id> face,slot;
    for (Id f=grid_.edges;f<grid_.faces;++f) {
        const auto& s=surfaces_[f];
        if (grid_.patches.by_patch[s.patch].type()==BoundaryType::RotationalPeriodic) {
            surfaces_[f].sector=3;
            face.emplace(ids_[s.begin],f);
        }
    }
    for (const auto& entry:map.nodes) slot.emplace(entry.first,slot.size());
    if (face.size()!=slot.size()) throw MeshError("rotational_periodic: missing seam surfaces");
    std::map<Key,Id> remote;
    storage.rows.resize(slot.size());
    for (const auto& entry:map.nodes) {
        const auto id=entry.first;
        const auto mate=entry.second;
        const auto i=slot.at(id),f=face.at(id);
        auto& row=storage.rows[i];
        const Id node=surfaces_[f].begin;
        const Id index=Id(std::lower_bound(owned.begin(),owned.end(),node)-owned.begin());
        row={node,f,i,SectorNode::encode(index,mate.step)};
        surfaces_[f].sector=mate.step?1:2;
        // У граничной площадки нет второго узла. Используем свободный индекс
        // для адреса пакета, без таблицы на все узлы сетки.
        surfaces_[f].end=i;
        if (mate.rank==world_.rank) row.mate=slot.at(mate.id);
        else remote.emplace(Key{Id(mate.rank),mate.step>0 ? id : mate.id},i);
    }
    Id receive=slot.size();
    for (const auto& link:remote) {
        const auto rank=link.first.first,i=link.second;
        storage.exchange.exports[rank].push_back(i);
        storage.exchange.imports[rank].push_back(receive);
        storage.rows[i].mate=receive++;
    }
    storage.exchange.allocate(cuda);
    storage.sums.resize(receive*stride);
}

// Плотность и энергия совпадают, импульс переносим в базис второго среза.
// Для осевой точки проверка с ненулевым углом выявляет поперечную скорость.
template<class Read> void PartitionOperator::check_sector_rows(const Read& read) {
    if (!sector_) return;
    auto& s=*sector_;
    const unsigned stride=width_+1;
    for (Id i=0;i<s.rows.size();++i) {
        const auto node=s.rows[i].node;
        auto* dst=s.sums.data()+stride*i;
        read(node,dst);
        // До запуска расчёта место суммы CFL свободно. Передаём там исходный
        // номер для диагностики удалённой пары без округления 64-битного индекса.
        static_assert(sizeof(Id)==sizeof(double),"unexpected mesh index size");
        std::memcpy(dst+width_,&ids_[node],sizeof(Id));
    }
    if (world_.size>1) s.exchange.transfer(world_,{stride,s.sums.data(),nullptr});
    world_.local([&] {
        for (const auto& row:s.rows) if (row.step()>=0) {
            double q[5]{};
            read(row.node,q);
            s.turn.apply(grid_.dim,q+1);
            const auto* src=s.sums.data()+stride*row.mate;
            Id mate;
            std::memcpy(&mate,src+width_,sizeof(Id));
            check_periodic_initial(q,src,width_,ids_[row.node],mate);
        }
    });
}

// Проверяет начальный или восстановленный газ field в полной нумерации.
void PartitionOperator::check_sector_state(const std::vector<double>& field) {
    check_sector_rows([&](Id node,double* out){std::copy_n(field.data()+width_*node,width_,out);});
}

// Сверяет коэффициенты и внешний эталон до передачи данных на карту.
// Внутри шва нужны только собственные строки, включая процессы с пустым слоем.
void PartitionOperator::check_sector_sponge(bool external) {
    if (!sector_) return;
    const auto& data=*sponge_;
    const sponge::Rows rows={{},data.slots.data(),data.count,0};
    check_sector_rows([&](Id node,double* out) {
        const auto i=rows.index(node);
        std::fill_n(out,width_,0.);
        if (i<data.count) out[0]=data.rates[i];
    });
    if (external) check_sector_rows([&](Id node,double* out) {
        const auto i=rows.index(node);
        if (i<data.count) std::copy_n(data.reference.data()+width_*i,width_,out);
        else std::fill_n(out,width_,0.);
    });
}

// Вязкость меняется после поправки SA без повторной сборки газовых потоков.
void PartitionOperator::complete_sector_diffusion() {
    if (!sector_ || !aes_) return;
    auto* rows=aes_->view().rows;
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) rows=gpu_->viscosity_view().rows;
#endif
    complete_sector({SectorField::Viscous,reinterpret_cast<double*>(rows),width_+1,false});
}

// Опоры находятся в конце буфера состояния, не входят в список обновляемых
// контрольных объёмов и не требуют изменения ядра реконструкции.
void PartitionOperator::update_sector_images(double* field,EulerState* gas,bool scalar) const {
    const auto count=stencil_.images.size();
    SectorImages work{stencil_.images.data(),sector_->turn.axis,state_nodes()-count,grid_.dim,
                      field,gas,grid_.options.gamma,scalar};
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        work.images=sector_->device_images;
        device_work::check(device_work::aero_device_sector_images(work,count));
        return;
    }
#endif
    parallel_for(count,work);
}

// Собираем частичные суммы после штатной передачи потоков общих рёбер.
// Все чтения закончены до дополнения, в том числе для двух локальных концов пары.
void PartitionOperator::complete_sector(SectorField field) {
    if (!sector_) return;
    auto& s=*sector_;
    const Id count=s.rows.size();
    SectorBalance work{s.rows.data(),grid_,flux_.data(),
                       world_.size>1 ? s.sums.data() : nullptr,s.turn,field};
#ifdef AERO_WITH_KOKKOS_GPU
    if (gpu_) {
        const auto& active=gpu_->active_grid();
        work={s.device_rows,active.geometry,active.flux,world_.size>1?s.device_sums:nullptr,s.turn,field};
    }
#endif
    // Диффузию суммируем отдельно. При повторном решении SA меняется только она.
    work.grid.options.diffusion=nullptr;
    // Выполняет одну фазу шва в памяти активного исполнителя.
    const auto phase=[&](bool finish) {
        if (!count) return;
#ifdef AERO_WITH_KOKKOS_GPU
        if (gpu_) {
            device_work::check(device_work::aero_device_sector_balance(work,count,finish));
            return;
        }
#endif
        parallel_for(count,[&](Id i) { work.process(i,finish); });
    };
    phase(false);
    if (world_.size>1) {
        s.exchange.transfer(world_,{field.data?field.width:width_+1,work.sums,nullptr},device());
        phase(true);
    }
}
}
