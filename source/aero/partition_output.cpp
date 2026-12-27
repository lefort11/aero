#include "partition_output.h"
#ifdef AERO_HAS_ROTATION
#include "../rotation/history.h"
#endif
#include "partition_operator.h"
#include "mpi_fields.h"
#include "../io/visualization/zone_files.h"
#include "../io/flow_values.h"
#include "../io/sha256.h"
#include <cstring>
#include <set>
#include "startup.h"
#include <fstream>
#include <numeric>
#include <iostream>

namespace aero {
namespace {
// Каждое ребро учитывается на процессе, которому принадлежит его начало.
FieldNodeSelection select_field_nodes(const MeshPartition& part, const Processes& world) {
    const auto mesh = part.mesh.view();
    MeshIndex local_edges = 0;
    for (MeshIndex edge = 0; edge < mesh.edge_count; ++edge) {
        if (part.node_owners[mesh.edge_begin[edge]] == world.rank) {
            ++local_edges;
        }
    }
    return {part.nodes,
            part.mesh_sha256,
            mesh.dimension,
            {{part.global_counts[0], world.sum(local_edges), part.global_counts[1], part.global_counts[2]}}};
}

// Рядом с локальными полями сохраняем сетку и соответствие локальных узлов исходным.
void write_local_mesh(const MeshPartition& part, const std::string& directory) {
    part.mesh.write(directory + "/grid.mesh");
    std::ofstream out(directory + "/nodes.tsv");
    out << "# local\tglobal\towner\n";
    for (MeshIndex node = 0; node < part.nodes.size(); ++node) {
        out << node << '\t' << part.nodes[node] << '\t' << part.node_owners[node] << '\n';
    }
    out.close();
    if (!out) {
        throw std::runtime_error("Cannot write " + directory + "/nodes.tsv");
    }
}
}

// Выбирает узлы вывода и строит распределённую раскладку записей файла.
PartitionFileLayout::PartitionFileLayout(const RunSettings& run, const MeshPartition& part,
                                         const PeriodicPartition* seam, const Processes& world)
    : selection(select_field_nodes(part, world)),
      rank_directory("rank-" + std::to_string(world.rank) + "-of-" + std::to_string(world.size)) {
    for (const auto& zone : run.output_zones) {
        if (zone.monitor && world.size==1) continue;
        if (world.size > 1 && zone.global) {
            global_fields = true;
        } else {
            local_fields = true;
        }
    }
    if (global_fields && part.mesh_sha256.empty()) {
        throw FieldError(
            "Global field output needs the original mesh SHA-256; regenerate the .mdec with meshdec");
    }
    if (global_fields && local_fields) {
        world.local([&] {
            for (const auto& zone : run.output_zones) {
                if (!zone.global) {
                    continue;
                }
                const auto path = output_path_key(output_filename(zone, 1));
                if (path.substr(0, path.find('/')) == rank_directory) {
                    throw FieldError("Global field output overlaps rank directory: " + zone.file);
                }
            }
        });
    }
    // Итоговая контрольная точка всегда использует исходные номера узлов.
    world.local([&] {
        const bool averaging = std::any_of(run.output_zones.begin(), run.output_zones.end(),
                                           [](const OutputZone& z) { return z.average; });
        // Датчики, снимки и recovery используют одну таблицу. Когда число строк
        // известно, выделяем её сразу без временной второй копии при росте вектора.
        if (world.size == 1) rows.reserve(part.nodes.size());
        if (averaging) average_rows.reserve(part.nodes.size());
        for (MeshIndex node = 0; node < part.nodes.size(); ++node) {
            const auto slot = seam ? seam->node_dof[node] : node;
            const auto representative = seam ? seam->ids[slot] : part.nodes[node];
            const OwnedNode row{part.nodes[node], representative, slot};
            if (averaging) average_rows.push_back(row);
            if (part.node_owners[node] == world.rank) rows.push_back(row);
        }
    });
}

// Готовит зоны вывода и запись поля для текущей подобласти.
PartitionOutput::PartitionOutput(const RunSettings& run, const MeshPartition& part,
                                 const PartitionFileLayout& layout, const Processes& world,
                                 const std::string& directory, std::vector<MeshIndex>& node_dof,
                                 PartitionOperator* op, const BoundaryPatches& patches, std::map<std::string,FieldAverage>& averages)
    : schedule(run.output_zones, layout.selection.dimension), op_(op), steady_(run.steady()),
      history_reference_{}, averages_(averages), world_(world), layout_(layout),
      directory_(directory), background_(run.background), gamma_(run.gamma) {
    if (std::any_of(run.output_zones.begin(), run.output_zones.end(), [](const OutputZone& z) { return z.zip; }))
        queue_.reset(new OutputQueue(run.zip_queue_frames, run.zip_queue_mib * 1024 * 1024));
    const auto state_nodes=op?op->state_nodes():part.mesh.view().node_count;
    for (auto it = averages_.begin(); it != averages_.end();) {
        if (!schedule.uses_average(it->first)) it = averages_.erase(it);
        else ++it;
    }
    for (const auto& row : layout.average_rows) sample_slots_.push_back(row.slot);
    std::sort(sample_slots_.begin(), sample_slots_.end());
    sample_slots_.erase(std::unique(sample_slots_.begin(), sample_slots_.end()), sample_slots_.end());
    const bool single = world.size == 1;
    if (std::any_of(run.output_zones.begin(),run.output_zones.end(),[&](const OutputZone& z) {
            return z.compact_sources() && (run.background.active() || !z.source_mass());
        })) {
        if (run.background.active()) {
            for (size_t d=0;d<3;++d) source_wind_[d]=run.background.velocity[d];
        } else {
            const FreestreamGas gas{run.gamma,run.mach,run.reference_phi,run.reference_theta};
            const auto exterior=gas.primitive(3,run.ambient,run.mach_inf);
            for (size_t d=0;d<3;++d) source_wind_[d]=exterior[d+1];
        }
    }
    for (const auto& zone:run.output_zones) {
        if (!zone.appends_history()) continue;
        const bool linear=run.background.active();
        if (!linear && !run.ambient.p && !run.mach)
            throw FieldError("Surface history requires gas.txt: p_inf or mach > 0");
        const auto ambient=linear ? AmbientGas{run.background.rho,run.background.p} :
                                    FreestreamGas{run.gamma,run.mach,0.,0.}.ambient(run.ambient);
        history_reference_={ambient.rho,ambient.p,linear};
#ifdef AERO_HAS_ROTATION
        if (!run.rotation_blocks.empty()) {
            history_reference_.motion=*run.rotation_blocks.front().output_motion(run.steady());
        }
#endif
        break;
    }
    prepare_surfaces(run,part,patches);
    // Для скользящих блоков привязку выполняет владелец их оператора.
    if (op_ && run.viscosity.law!="off") for (const auto& zone:run.output_zones) if (zone.fwh_wall()) {
        const auto& names=part.mesh.data().patch_names;
        const auto it=std::find(names.begin(),names.begin()+part.physical_patches,zone.wall_label);
        if (it==names.begin()+part.physical_patches) throw FieldError("Unknown FW-H wall: "+zone.wall_label);
        const auto id=static_cast<MeshIndex>(it-names.begin());
        if (patches.by_patch[id].type()!=BoundaryType::Wall) continue;
        bind_panels(zone,op_->wall_surfaces(),[&](history::Wall& wall){op_->prepare_force(wall,{id});},
                    [this](const std::vector<double>& state,double p){return op_->wall_data(state,p);});
    }
    // Локальный вывод обходится сеткой раздела. Общая визуализация требует исходной нумерации.
    if (!single && !world.rank && std::any_of(run.output_zones.begin(), run.output_zones.end(),
            [](const OutputZone& z) { return z.global && z.visualize() && z.wall_label.empty() && z.submesh.empty(); }))
        global_mesh_.reset(new Mesh(read_archive_geometry(run.mesh_path)));
    prepare_walls(run,part,patches,node_dof);
    if (layout.local_fields) {
        const auto node_count = part.mesh.view().node_count;
        if (node_dof.empty() && state_nodes != node_count) {
            // Дополнительные узлы шаблона не входят в записываемую сетку.
            node_dof.resize(node_count);
            std::iota(node_dof.begin(), node_dof.end(), MeshIndex(0));
        }
        const auto rank_path = directory + "/" + layout.rank_directory;
        const auto fields_path = single ? directory : rank_path + "/fields";
        local_ = LocalFieldOutput(fields_path, part.mesh, run.gamma, std::move(node_dof), state_nodes, background_);
        if (!single) {
            prepare_zone_directories(fields_path, run.output_zones, false);
            write_local_mesh(part, rank_path);
        }
    }
    if (single) {
        auto output_run = run;
        output_run.directories.output = directory;
        prepare_output_directories(output_run);
    }
    if (!world.rank && layout.global_fields) {
        prepare_zone_directories(directory, run.output_zones, true);
    }
}

// Параметры нормировки одинаковы для всех исполнителей. У каждой секции собственная ось.
void history::Monitor::prepare(const RunSettings& run,const OutputZone& zone,unsigned dimension,unsigned block) {
    const bool thrust=requests_thrust(zone.variables);
    wall.torque=requests_torque(zone.variables);
    ref.vector_force=requests_force_vector(zone.variables);
    ref.vector_moment=wall.vector_moment=requests_moment_vector(zone.variables);
#ifdef AERO_HAS_ROTATION
    power=std::any_of(zone.variables.begin(),zone.variables.end(),[](const std::string& name) {
        return name=="power" || name=="CP_rotor";
    });
    if (!run.rotation_blocks.empty()) motion=&run.rotation_blocks.at(block);
    // Для вязкого осевого момента требуется и касательная сила. Проецируем
    // общий вектор момента на ось после суммирования по владельцам.
    if (motion && wall.torque && run.viscosity.law!="off") wall.vector_moment=true;
#else
    (void)block;
#endif
    if (thrust || wall.torque || wall.vector_moment) {
        const std::string quantity=thrust?"thrust":wall.torque?"torque":"moment";
#ifdef AERO_HAS_ROTATION
        if (!motion) throw FieldError("history.txt: "+quantity+" requires rotation = on and an axis in rotation.txt");
        if (thrust && dimension!=3) throw FieldError("history.txt: axial thrust requires a 3D mesh");
        if (thrust) ref.thrust_axis=&motion->axis;
#else
        throw FieldError("history.txt: "+quantity+" requires the source/rotation module and AERO_ENABLE_ROTATION");
#endif
    }
#ifdef AERO_HAS_ROTATION
    if (zone.monitor->rotor_radius) {
        if (!motion || dimension!=3) throw FieldError("history.txt: rotor coefficients require a 3D rotor");
        if (run.rotation_blocks.size()>1) for (const auto& label:zone.monitor->walls)
            if (label.substr(0,label.find(':'))!=motion->name)
                throw FieldError("history.txt: rotor coefficients require walls of a single rotor");
        const FreestreamGas gas{run.gamma,run.mach,run.reference_phi,run.reference_theta};
        ref.prepare_rotor(gas.ambient(run.ambient).rho,zone.monitor->rotor_radius,motion->omega);
    }
#endif
    if (!needs_coefficients(zone.variables)) {
        const FreestreamGas gas{run.gamma,run.mach,run.reference_phi,run.reference_theta};
        ref.pressure=run.background.active()?0.:gas.ambient(run.ambient).p;
        return;
    }
    const double area=zone.monitor->area;
    if (run.background.active()) {
        const auto* u=run.background.velocity;
        ref.prepare(run.background.rho,0.,{{u[0],u[1],u[2]}},area);
    } else {
        const FreestreamGas gas{run.gamma,run.mach,run.reference_phi,run.reference_theta};
        const auto q=gas.primitive(dimension,run.ambient,run.mach_inf);
        Coordinate velocity{};
        std::copy_n(q.begin()+1,dimension,velocity.begin());
        ref.prepare(q.front(),q.back(),velocity,area);
    }
}

// Привязывает именованные метки к номерам сетки до передачи node_dof локальному выводу.
void PartitionOutput::prepare_walls(const RunSettings& run,const MeshPartition& part,
                                    const BoundaryPatches& patches,const std::vector<MeshIndex>& node_dof) {
    const auto mesh=part.mesh.view();
    // Имена и типы проверяем до первой выборки, даже если окно начнётся много позже.
    const auto wall_patch=[&](const std::string& label) {
        const auto& names=part.mesh.data().patch_names;
        const auto last=names.begin()+part.physical_patches;
        const auto found=std::find(names.begin(),last,label);
        if (found==last) throw FieldError("Unknown wall_label: "+label);
        const auto patch=static_cast<MeshIndex>(found-names.begin());
        if (!solid_wall(patches.by_patch[patch].type())) throw FieldError("Expected a solid wall: "+label);
        return patch;
    };
#ifdef AERO_HAS_ROTATION
    // Если есть средние, секции с теми же стенками используют один интеграл
    // на каждом принятом слое. Без средних оставляем прежнюю раскладку.
    std::map<std::vector<std::string>,std::shared_ptr<history::WallSource>> averaged;
    const auto set_key=[](std::vector<std::string> labels) {
        std::sort(labels.begin(),labels.end());
        return labels;
    };
    for (const auto& zone:run.output_zones) if (zone.monitor && zone.monitor->turns)
        averaged.emplace(set_key(zone.monitor->walls),nullptr);
#endif
    for (const auto& zone:run.output_zones) {
        if (zone.monitor) {
            auto& table=tables_[zone.name];
            if (zone.monitor->forces()) {
                std::vector<MeshIndex> ids;
                for (const auto& label:zone.monitor->walls) ids.push_back(wall_patch(label));
                table.prepare(run,zone,mesh.dimension,0);
                if (!op_) throw FieldError("Wall history needs the block's spatial operator");
#ifdef AERO_HAS_ROTATION
                if (!averaged.empty()) {
                    auto group=averaged.find(set_key(zone.monitor->walls));
                    if (group!=averaged.end()) {
                        auto& source=group->second;
                        if (!source) {
                            source=std::make_shared<history::WallSource>();
                            op_->prepare_force(source->wall,ids);
                        }
                        source->include(table.wall);
                        table.shared=source;
                        continue;
                    }
                }
#endif
                op_->prepare_force(table.wall,ids);
            }
            if (std::find(zone.variables.begin(),zone.variables.end(),"Cp")==zone.variables.end()) continue;
        } else if (zone.fwh_wall() || zone.wall_label.empty() || walls_.count(zone.wall_label)) continue;
        if (background_.active()) {
            // В линейной системе давление уже записано как отклонение от фона.
            dynamic_pressure_=.5*background_.rho*euler_detail::dot(mesh.dimension,background_.velocity,background_.velocity);
            if (!(dynamic_pressure_>0.)) throw FieldError("Cp needs a nonzero background speed");
        } else {
            if (!(run.mach>0.)) throw FieldError("Cp needs gas.txt: mach > 0");
            reference_pressure_=1./(gamma_*run.mach*run.mach);
            dynamic_pressure_=.5; // В принятых безразмерных единицах rho_inf = U_inf = 1.
        }
        if (zone.monitor) continue;
        const auto patch=wall_patch(zone.wall_label);
        // Одна вершина может входить в несколько граней выбранной метки.
        std::set<MeshIndex> nodes;
        for (MeshIndex f=0;f<mesh.boundary_face_count;++f) if (mesh.boundary_patch[f]==patch)
            for (auto n:mesh.face_nodes(mesh.boundary_faces[f])) nodes.insert(n);
        auto& wall=walls_[zone.wall_label];
        for (auto n:nodes) wall.push_back({part.nodes[n],node_dof.empty()?n:node_dof[n],mesh.coordinate(n)});
    }
}

// Для Cp в файл попадают только узлы указанной стенки. На общей границе
// двух разделов один и тот же исходный номер попадает в общий снимок один раз.
void PartitionOutput::write_wall(const OutputZone& zone, std::uint64_t step, double time,
                                 const std::vector<double>& state, const diagnostic::Fields& data) {
    // Номер узла стенки, его координаты и коэффициент давления для записи.
    struct Row {MeshIndex id; Coordinate xyz; double cp;};
    const bool global=zone.global && world_.size>1;
    const auto dim=layout_.selection.dimension;
    std::vector<Row> rows;
    world_.local([&] {
        for (const auto& n:walls_.at(zone.wall_label)) {
            const double* u=state.data()+n.slot*(dim+2);
            const double p=data.averaged ? data.averaged[n.slot] / data.average_count : output_values(dim,u,gamma_,n.slot,background_)[diagnostic::Pressure];
            rows.push_back({n.id,n.point,pressure_coefficient(p)});
        }
    });
    if (global) {
        Processes::Messages messages;
        world_.local([&] {
            messages.resize(world_.size);
            if (!rows.empty()) messages[0].assign(reinterpret_cast<const char*>(rows.data()),rows.size()*sizeof(Row));
        });
        const auto received=world_.exchange(messages);
        world_.local([&] {
            rows.clear();
            if (world_.rank) return;
            for (const auto& bytes:received) {
                const auto first=rows.size();
                if (bytes.size()%sizeof(Row)) throw FieldError("Invalid surface record");
                rows.resize(first+bytes.size()/sizeof(Row));
                if (!bytes.empty()) std::memcpy(rows.data()+first,bytes.data(),bytes.size());
            }
        });
    }
    world_.local([&] {
        if (global && world_.rank) return;
        std::sort(rows.begin(),rows.end(),[](const Row& a,const Row& b){return a.id<b.id;});
        rows.erase(std::unique(rows.begin(),rows.end(),[](const Row& a,const Row& b){return a.id==b.id;}),rows.end());
        FieldSnapshot snap;
        const OutputSlot slot(queue_for(zone), rows.size(), 5);
        snap.dimension=dim; snap.counts[0]=rows.size(); snap.step=step; snap.time=time;
        for (const char* label:{"node_id","x","y","z","Cp"}) {
            snap.fields.push_back(output_field(label));
            snap.fields.back().values.reserve(rows.size());
        }
        // Нумерация и координаты стенки остаются точными, округляется только физическое поле Cp.
        snap.fields.back().precision=zone.precision;
        // Отпечаток относится к выборке точек, его можно сверять между снимками и разбиениями.
        io_detail::Sha256Buffer hash;
        std::ostream key(&hash);
        key<<zone.wall_label<<'\n';
        for (const auto& row:rows) {
            key.write(reinterpret_cast<const char*>(&row.id),sizeof(row.id));
            key.write(reinterpret_cast<const char*>(row.xyz.values),sizeof(row.xyz.values));
            snap.fields[0].values.push_back(static_cast<double>(row.id));
            for (unsigned k=0;k<3;++k) snap.fields[k+1].values.push_back(row.xyz[k]);
            snap.fields[4].values.push_back(row.cp);
        }
        snap.mesh_sha256=hash.hex_digest();
        const auto directory=global || world_.size==1?directory_:directory_+"/"+layout_.rank_directory+"/fields";
        write_zone_files(directory, zone, nullptr, std::move(snap), slot);
    });
}

// Запоминает параметры текущей попытки. Диагностика узлов нужна только на шагах выборки.
void PartitionOutput::begin_step(std::uint64_t number, double time, double cfl, double dt) {
    if (!op_) throw FieldError("Block output requires the accepted common step");
    step_={cfl,dt,dt>0. ? std::max(dt,op_->largest_step(dt)) : 0.};
    if (!local_values_ || !number) return;
    if (!schedule.column_due(history::LocalDt,number,time,false) &&
        !schedule.column_due(history::LocalCourant,number,time,false)) return;
    world_.local([&] {
        for (auto& item:slices_) if (item.second.local) op_->sample_steps(*item.second.local,dt);
    });
}

// Контрольная точка становится видимой только после завершения всех предшествующих записей.
void PartitionOutput::flush() {
    if (queue_) queue_->flush();
    if (!world_.rank) for (auto& item:tables_) if (item.second.file.ready()) item.second.file.flush();
}

// Складываем нагрузки владельцев, затем переводим запрошенные векторы в общие оси.
void history::Monitor::append(const Processes& world,const std::string& directory,const OutputZone& zone,
        std::uint64_t step,double time,const Step& info,Load load,bool steady,double drive,const InterfaceValues* joint) {
    if (world.size>1) {
        if (ref.thrust_axis || ref.divisor || ref.vector_force)
            for (auto& v:load.force) v=world.reduce_double(v,false);
        if (wall.vector_moment) {
            for (auto& v:load.moment) v=world.reduce_double(v,false);
        } else if (wall.torque) load.torque=world.reduce_double(load.torque,false);
#ifdef AERO_HAS_ROTATION
        if (power && combined) drive=world.reduce_double(drive,false);
#endif
    }
    world.local([&] {
        if (world.rank) return;
#ifdef AERO_HAS_ROTATION
        if (wall.torque && wall.vector_moment) load.torque=dot3(load.moment,motion->axis);
        if (power && !combined) drive=rotation::shaft_power(*motion,load.torque);
#else
        (void)steady;
#endif
        auto force=load.force;
#ifdef AERO_HAS_ROTATION
        // Как и у одного блока, коэффициенты относятся к осям решателя.
        // Суммарная сила поступает в лабораторных осях, вернём её в опорный базис.
        if (combined && ref.divisor) {
            const double angle=rotation::history_angle(*motion,time,steady);
            force=rotation::rodrigues(motion->axis,force,-std::sin(angle),std::cos(angle));
        }
#endif
        auto values=ref.loads(force,load.torque,drive);
#ifdef AERO_HAS_ROTATION
        if (motion && !combined && (ref.vector_force || ref.vector_moment))
            rotation::laboratory_load(*motion,time,steady,load.force,load.moment);
#endif
        for (unsigned k=0;k<3;++k) {
            if ((ref.vector_force && !std::isfinite(load.force[k])) ||
                (ref.vector_moment && !std::isfinite(load.moment[k]))) throw FieldError("history: nonfinite wall load");
            values[Fx-Cx+k]=load.force[k];
            values[Mx-Cx+k]=load.moment[k];
        }
        if (!file.ready()) file.open(directory,zone,{});
        file.append(step,time,info,{},&values,joint);
    });
}

// Использует ту же таблицу для нагрузок и общих параметров принятого шага.
void PartitionOutput::write_summary(const OutputZone& zone,std::uint64_t step,double time,
                                    const std::vector<double>& state) {
    auto& table=tables_.at(zone.name);
    history::Load load{};
    if (zone.monitor->forces()) world_.local([&] {
        const auto integrate=[&](const history::Wall& wall){return op_->wall_force(wall,state,table.ref.pressure);};
#ifdef AERO_HAS_ROTATION
        if (table.shared) load=table.shared->sample(step,table.motion->axis,table.wall.torque,integrate);
        else
#endif
        load=integrate(table.wall);
    });
    table.append(world_,directory_,zone,step,time,step_,load,steady_);
}

// Записывает назначенные зоны из одного уже доступного на CPU состояния.
void PartitionOutput::write(std::uint64_t step, double time, const std::vector<double>& state, bool final_field,const diagnostic::Fields& scalars) {
    schedule.write_due(step, time, [&](const OutputZone& zone, const std::vector<unsigned>& columns, bool sample, bool publish) {
        auto data = scalars;
        if (zone.average) {
            auto& average = averages_[zone.average_key];
            if (sample) world_.local([&] {
                const std::vector<unsigned> pressure{diagnostic::Pressure};
                const unsigned dim = layout_.selection.dimension;
                average.sample(step, {state.data(), dim, gamma_, background_, scalars, zone.wall_label.empty() ? columns : pressure},
                               sample_slots_, state.size() / (dim + 2));
            });
            if (!publish) return;
            if (!average.count) {
                if (!world_.rank) std::cerr << "[" << zone.name << "] no samples in window ["
                    << time-zone.interval << ", " << time << "]\n";
                averages_.erase(zone.average_key);
                return;
            }
            data.average_count = static_cast<double>(average.count);
            data.averaged = average.sums.data();
        }
        if (zone.monitor && (zone.monitor->points.empty() || columns.empty())) write_summary(zone,step,time,state);
        else if (zone.monitor || !zone.submesh.empty() || zone.fwh_wall()) write_slice(zone,columns,step,time,state,data);
        else if (!zone.wall_label.empty()) write_wall(zone,step,time,state,data);
        else if (world_.size > 1 && zone.global) {
            write_global_fields(world_, directory_, zone, columns, layout_.selection, layout_.rows, gamma_,
                                step, time, state, background_,data, global_mesh_.get(), queue_for(zone));
        } else {
            world_.local([&] { local_.write(zone, columns, step, time, state,data,queue_for(zone)); });
        }
        if (zone.average) averages_.erase(zone.average_key);
    }, final_field);
}
}
