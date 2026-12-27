#include "../parallel/mpi_records.h"
#include "row_execution.h"
#include "aes.h"
#include "volume_simplices.h"
#include "../parallel/parallel_for.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <set>

namespace aero {
namespace viscosity {
bool Aes::has_walls() const {
    return !thermal.empty() || std::find(wall.begin(),wall.end(),1)!=wall.end();
}

void Aes::set_temperature(MeshIndex node,double ratio) {
    const double energy=ratio/(op_.law.temperature_scale*(op_.law.gamma-1.));
    if (!(energy>0.) || !std::isfinite(energy)) throw MeshError("invalid isothermal wall energy");
    auto& code=wall[node];
    if (code>=WallData::first) {
        const WallData data{nullptr,thermal.data()};
        if (data.at(wall.data(),node,op_.dim).internal!=energy)
            throw MeshError("different isothermal wall temperatures at one node");
        return;
    }
    // Одинаковая температура всех лопастей занимает одно число на процесс.
    // Узел на границе с теплоизолированным участком получает заданную температуру.
    constexpr std::size_t capacity=WallData::overflow-WallData::first;
    const auto end=thermal.begin()+std::min(capacity,thermal.size());
    const auto found=std::find(thermal.begin(),end,energy);
    const auto index=static_cast<std::size_t>(found-thermal.begin());
    code=static_cast<unsigned char>(WallData::first+index);
    if (index==capacity) {
        thermal.resize(capacity+wall.size());
        thermal[capacity+node]=energy;
    } else if (found==end) thermal.push_back(energy);
}

namespace {
// Разбивает одинаковые проверки ячеек на независимые группы. Каждая группа
// останавливается при первом несовпадении и пишет только в собственный флаг.
template<class Check>
bool all_cells(MeshIndex count, const Check& check) {
    const auto groups=std::min<MeshIndex>(64,count);
    std::array<unsigned char,64> failed{};
    parallel_for(groups,[&](MeshIndex group) {
        for (MeshIndex e=count*group/groups;e<count*(group+1)/groups;++e) {
            if (check(e)) continue;
            failed[group]=1;
            return;
        }
    },2);
    return std::find(failed.begin(),failed.begin()+groups,1)==failed.begin()+groups;
}

// Определяет топологический тип и локальные вершины объёмного элемента.
Element describe(const MeshPartition& part, const PeriodicPartition* seam, const ResidualFrame& frame,
                 MeshIndex local) {
    Element e{};
    const auto mesh = part.mesh.view();
    const auto vertices = mesh.cell_nodes(local);
    e.id = part.cells.empty() ? local : part.cells[local];
    if (vertices.size > 8) throw MeshError("AES: unsupported cell at " + std::to_string(e.id));
    e.count = static_cast<unsigned>(vertices.size);
    const auto origin = mesh.coordinate(vertices[0]);
    for (unsigned k = 0; k < e.count; ++k) {
        const auto node = vertices[k];
        const auto slot = seam ? seam->node_dof[node] : node;
        e.nodes[k] = seam ? seam->ids[slot] : part.nodes[node];
        e.owners[k] = seam ? seam->owners[slot] : part.node_owners[node];
        const Coordinate dx = mesh.coordinate(node) - origin;
        for (unsigned m = 0; m < mesh.dimension; ++m) {
            const auto a = frame.axis[m];
            e.position[k][m] = a.x*dx[0] + a.y*dx[1] + a.z*dx[2];
        }
    }
    for (auto edge : mesh.cell_edges(local)) {
        const auto a = std::find(vertices.begin(), vertices.end(), mesh.edge_begin[edge]) - vertices.begin();
        const auto b = std::find(vertices.begin(), vertices.end(), mesh.edge_end[edge]) - vertices.begin();
        e.neighbours[a] |= 1u << b;
        e.neighbours[b] |= 1u << a;
    }
    return e;
}

// Столько независимых диапазонов ячеек обрабатываем при сборке и упаковке метрик.
MeshIndex metric_blocks(MeshIndex cells) {
    return std::min<MeshIndex>(64,(cells+511)/512);
}

}

// Все блоки одной ячейки помещаются в локальный буфер. После вычисления
// исходных оценок CFL сохраняем только аффинную форму и тепловые веса.
void Aes::build_shape(const Element& e, Cell& cell, MeanGradient& mean, MeshIndex first, MeshIndex block) {
    cell.count = e.count;
    cell.inverse_count = 1. / e.count;
    cell.first_pair = 0;
    std::array<PairMetric,28> pairs;
    GradientBuilder::build_metrics(e, op_.dim, op_.law.gamma, op_.law.prandtl,
                                   pairs.data(), cell.diffusion, &mean);
    const auto shape = make_affine_hex(e, cell, mean, pairs.data(), op_.dim);
    cell.first_pair = first;
    for (unsigned p = 0; p < e.pair_count(); ++p) pair_heat_[first+p] = pairs[p].heat;
    if (hex_mesh_) {
        affine_[first / 28] = shape;
    } else {
        // Адрес в словах double представим точно для любого доступного объёма памяти.
        pair_heat_[first + e.pair_count()] = static_cast<double>(block);
        pack_affine(shape, op_.dim, e.count, coefficients_.data()+block);
    }
}

// Обрабатываем независимые диапазоны элементов. Ограничение в 64 блока
// сохраняет кэш одинаковых форм внутри каждого диапазона и ограничивает память.
void Aes::prepare_local_cells(const MeshPartition& part, const PeriodicPartition* seam,
                              const ResidualFrame& frame, const Locate& locate) {
    const auto mesh = part.mesh.view();
    // Все узлы принадлежат этому процессу. Подготавливаем отображение один раз,
    // в том числе для периодической сетки с несколькими копиями одного узла.
    std::vector<MeshIndex> slots(mesh.node_count);
    for (MeshIndex n = 0; n < mesh.node_count; ++n) {
        const MeshIndex global = seam ? seam->ids[seam->node_dof[n]] : part.nodes[n];
        slots[n] = locate(global,0);
    }
    const MeshIndex blocks = metric_blocks(mesh.cell_count);
    // Каждой форме нужен один верхний треугольник. Сначала находим повторы
    // внутри блока и точную длину его диапазона в общей таблице.
    std::vector<MeshIndex> source_cell(mesh.cell_count), offsets(blocks+1), words(blocks+1);
    parallel_for(blocks, [&](MeshIndex b) {
        std::map<GradientBuilder::ShapeKey,MeshIndex> cache;
        MeshIndex count = 0;
        for (MeshIndex c = mesh.cell_count*b/blocks; c < mesh.cell_count*(b+1)/blocks; ++c) {
            const Element e = describe(part,seam,frame,c);
            const auto key = GradientBuilder::shape_key(e,mesh.dimension);
            const auto found = cache.find(key);
            if (found != cache.end()) {
                source_cell[c] = found->second;
                continue;
            }
            if (cache.size() >= GradientBuilder::cache_limit) cache.clear();
            cache.emplace(key,c);
            source_cell[c] = c;
            count += heat_words(e);
            if (!hex_mesh_) words[b+1] += AffineView::words(op_.dim, e.count);
        }
        offsets[b+1] = count;
    }, 2);
    std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());
    std::partial_sum(words.begin(), words.end(), words.begin());
    pair_heat_.resize(offsets.back());
    if (hex_mesh_) affine_.resize(offsets.back()/28);
    else coefficients_.resize(words.back());
    cells_.resize(mesh.cell_count);
    if (keep_affine_input_) affine_input_.resize(mesh.cell_count);
    parallel_for(blocks, [&](MeshIndex b) {
        MeshIndex next_pair = offsets[b], block = words[b];
        for (MeshIndex c = mesh.cell_count*b/blocks; c < mesh.cell_count*(b+1)/blocks; ++c) {
            const Element e = describe(part,seam,frame,c);
            auto& cell = cells_[c];
            if (source_cell[c] == c) {
                MeanGradient mean{};
                build_shape(e, cell, mean, next_pair, block);
                next_pair += heat_words(e);
                if (!hex_mesh_) block += AffineView::words(op_.dim, e.count);
            } else {
                // Первую ячейку с такой формой уже обработал тот же поток.
                cell = cells_[source_cell[c]];
            }
            if (keep_affine_input_) remember_affine_input(c,e);
            const auto nodes = mesh.cell_nodes(c);
            for (unsigned i = 0; i < cell.count; ++i) cell.node[i] = slots[nodes[i]];
        }
    }, 2);
}

// Сохраняет исходную аффинную геометрию для последующего фильтра LES/DDES.
void Aes::remember_affine_input(MeshIndex cell,const Element& element) {
    auto& input=affine_input_[cell];
    std::copy_n(element.position,element.count,input.position);
    input.adjacency=0;
    for (unsigned i=0;i<element.count;++i)
        input.adjacency |= std::uint64_t(element.neighbours[i])<<(8*i);
}

// Геометрия уже упакована на этапе прохода по формам. На GPU остаётся
// ограничить объём промежуточного поля градиентов размером одной плитки.
bool Aes::use_affine_geometry() {
    if (!op_.affine || device_cell_gradients_) return false;
    prepare_device_cell_gradients();
    prepare_affine_filter_coordinates();
    return true;
}

// На неподвижной сетке достаточно хранить координаты каждого узла один раз.
// Исходный фильтр использует разности в локальном базисе. После поворота осей
// или склейки периодических вершин те же индексы могут давать другие числа.
void Aes::prepare_affine_filter_coordinates() {
    if (filter_extents_.empty() || tetra_cells_.size()!=cells_.size() ||
        tetra_position_.size()>=8*filter_extents_.size()) return;
    const bool exact=all_cells(cells_.size(),[&](MeshIndex e) {
        const auto& cell=cells_[e];
        const auto origin=tetra_position_[tetra_cells_[e].vertex[0]];
        for (unsigned i=0;i<cell.count;++i) {
            const auto n=tetra_cells_[e].vertex[i];
            const Coordinate delta=tetra_position_[n]-origin;
            if (cell.node[i]!=n || std::memcmp(&delta,&affine_input_[e].position[i],sizeof(delta))) return false;
        }
        return true;
    });
    if (!exact) return;
    coordinate_filters_.assign(filter_extents_.begin(),filter_extents_.end());
}

// Для координат и готовых аффинных блоков используются одни и те же срезы.
void Aes::prepare_device_cell_gradients() {
    device_cell_gradients_ = true;
    // У самостоятельно подготовленного CPU-оператора уже могут быть срезы
    // с короткими индексами. Для той же связности они пригодны и на карте.
    if (gradient_tiles_.empty()) prepare_gradient_tiles();
}

// Формы нумеруются по первому появлению. В конце плитки может стоять повтор
// более ранней формы, поэтому для частичного кэша нужен наибольший индекс.
MeshIndex Aes::affine_shapes(MeshIndex cells) const {
    if (cells == cells_.size()) return affine_.size();
    if (cells_.size() == affine_.size()) return cells;
    MeshIndex shapes=0;
    for (MeshIndex c=0;c<cells;++c) shapes=std::max(shapes,cells_[c].first_pair/28+1);
    return shapes;
}

// Все нужные устройству геометрические коэффициенты уже собраны.
void Aes::finish_device_geometry() {
    release_device_geometry_input();
}

// Обе раскладки дают один вязкий оператор. Граница проходит между плитками,
// поэтому координатное и аффинное ядро записывают непересекающиеся градиенты.
bool Aes::cache_affine_tiles(MeshIndex available) {
    affine_prefix_=0;
    if (coordinate_geometry_ && coordinate_all_hex_ && !implicit_coordinates_ &&
        op_.node_scale.active && op_.c_des>0. && !gradient_tiles_.empty() && available>256) {
        const MeshIndex capacity=(available-256)/sizeof(AffineHex);
        for (const auto& tile:gradient_tiles_) {
            if (tile.first_cell+tile.cells>capacity) break;
            affine_prefix_=tile.first_cell+tile.cells;
        }
    }
    return affine_prefix_!=0;
}

// Исходная нумерация вершин повторяется на многих элементах. Только список из
// тетраэдров общий для такой нумерации, координаты каждой ячейки индивидуальны.
bool Aes::use_coordinate_geometry(bool implicit) {
    if (coordinate_geometry_ || cells_.empty() || tetra_cells_.size()!=cells_.size()) return false;
    if (!device_cell_gradients_) {
        // На смешанной сетке нет промежуточной таблицы гексаэдров. Сравним размеры
        // с исходными коэффициентами перед переходом непосредственно к координатам.
        const auto raw=tetra_position_.size()*sizeof(Coordinate)+cells_.size()*sizeof(VolumeCellNodes);
        if (raw >= coefficients_.size()*sizeof(double) + affine_.size()*sizeof(AffineHex)) return false;
        prepare_device_cell_gradients();
    }
    std::map<std::uint64_t,std::uint32_t> types;
    for (MeshIndex e=0;e<cells_.size();++e) {
        const auto mask=affine_input_[e].adjacency;
        auto inserted=types.emplace(mask,static_cast<std::uint32_t>(types.size()));
        tetra_cells_[e].pattern=inserted.first->second;
        if (!inserted.second) continue;
        Element shape{};
        shape.count=cells_[e].count;
        for (unsigned n=0;n<shape.count;++n) shape.neighbours[n]=static_cast<unsigned>((mask>>(8*n))&255);
        VolumePattern pattern{};
        unsigned t=0, count[8]{};
        const bool valid=for_volume_tetrahedra(shape,[&](double weight,unsigned a,unsigned b,unsigned c,unsigned d) {
            const unsigned vertices[]={a,b,c,d};
            if (t>=24) throw MeshError("AES: too many tetrahedra in volume element");
            for (unsigned j=0;j<4;++j) {
                const auto n=vertices[j];
                if (count[n]>=12) throw MeshError("AES: invalid tetrahedron incidence");
                pattern.nodes(t,j)=static_cast<unsigned char>(n);
                pattern.incidence(n,count[n]++)=static_cast<unsigned char>(4*t+j);
            }
            pattern.volume_divisor=6./weight;
            ++t;
        });
        if (!valid) throw MeshError("AES: unsupported volume element");
        pattern.tetrahedra=static_cast<unsigned char>(t);
        for (unsigned n=0;n<shape.count;++n) pattern.degree[n]=static_cast<unsigned char>(count[n]);
        pattern.prepare_pairs();
        tetra_patterns_.push_back(pattern);
    }
    if (!filters_.empty() && box_nodes_.empty()) {
        // Одинаковые формы уже получили один индекс при подготовке фильтра.
        // Храним средние производные один раз на форму, включая призмы и пирамиды.
        coordinate_filters_.resize(filters_.size());
        const bool from_areas=implicit && prepare_mean_areas();
        if (!from_areas) tetra_means_.resize(filters_.size());
        parallel_for(filters_.size(),[&](MeshIndex i) {
            const auto& shape=filters_[i];
            coordinate_filters_[i]=shape;
            if (from_areas) return;
            auto& mean=tetra_means_[i];
            mean.volume=shape.volume;
            std::copy_n(shape.gradient,8,mean.basis);
        });
    }
    coordinate_all_hex_=std::all_of(cells_.begin(),cells_.end(),[](const Cell& cell) { return cell.count==8; });
    implicit_coordinates_=implicit;
    share_coordinate_nodes();
    if (implicit) {
        // Во время сборки Якобиана буфер узловых строк свободен. Если группа
        // помещается целиком, вычисляем геометрию один раз для всех пяти столбцов.
        // На большой сетке исходные группы уже помещаются и пересчёт списка не нужен.
        const auto capacity=CoordinatePairTile::capacity(op_.row_count*sizeof(Row));
        const auto largest=gradient_tiles_.empty() ? cells_.size() : gradient_tiles_.front().cells;
        if (capacity && capacity<largest) prepare_gradient_tiles(capacity);
    }
    coordinate_geometry_=true;
    return true;
}

// Не предполагаем определённого типа ячеек, порядка узлов или отсутствия
// периодичности. На каждой ячейке сравниваем столько номеров, сколько у неё вершин.
void Aes::share_coordinate_nodes() {
    shared_coordinate_nodes_=all_cells(cells_.size(),[&](MeshIndex e) {
        const auto& cell=cells_[e];
        return std::equal(cell.node,cell.node+cell.count,tetra_cells_[e].vertex);
    });
    if (!shared_coordinate_nodes_ || tetra_patterns_.size()==1) return;
    // Связность уже есть, дополнительно нужен лишь номер разбиения. При одной
    // форме все номера нулевые и массив вовсе не выделяется.
    tetra_pattern_ids_.resize(cells_.size());
    parallel_for(cells_.size(),[&](MeshIndex e){tetra_pattern_ids_[e]=tetra_cells_[e].pattern;});
}

// На произвольной сетке ориентацию каждого тетраэдра определяем по фактическим
// координатам. Только после этого можно разделить одну формулу между ячейками.
bool Aes::prepare_mean_areas() {
    std::vector<std::uint32_t> masks(cells_.size());
    const std::uint32_t invalid=std::numeric_limits<std::uint32_t>::max();
    parallel_for(cells_.size(),[&](MeshIndex e) {
        const auto& cell=tetra_cells_[e];
        const auto& pattern=tetra_patterns_[cell.pattern];
        const VolumePoints points{tetra_position_.data(),&cell};
        std::uint32_t mask=0;
        for (unsigned t=0;t<pattern.tetrahedra;++t) {
            const double det=TetrahedronGeometry(points,pattern.nodes.row(t)).determinant;
            if (!std::isfinite(det) || det==0.) { mask=invalid; break; }
            if (det<0.) mask |= std::uint32_t(1)<<t;
        }
        masks[e]=mask;
    });
    // Сохраняем готовую таблицу double, если она занимает меньше места,
    // например на сетке из большого числа одинаковых форм.
    const MeshIndex previous=filters_.size()*sizeof(MeanGradient);
    std::map<std::uint64_t,std::uint32_t> indices;
    std::vector<MeanAreaForm> forms;
    std::vector<MeanAreaTerm> terms;
    for (MeshIndex e=0;e<cells_.size();++e) {
        const auto mask=masks[e], pattern=tetra_cells_[e].pattern;
        if (mask==invalid) return false;
        const auto key=(std::uint64_t(pattern)<<32) | mask;
        const auto found=indices.emplace(key,static_cast<std::uint32_t>(indices.size()));
        if (found.second) {
            forms.push_back(append_mean_area_form(tetra_patterns_[pattern],mask,terms));
            const MeshIndex bytes=forms.size()*sizeof(MeanAreaForm)+terms.size()*sizeof(MeanAreaTerm)
                                 +(forms.size()>1 ? masks.size()*sizeof(masks[0]) : 0);
            if (bytes>=previous) return false;
        }
        masks[e]=found.first->second;
    }
    mean_area_forms_.swap(forms);
    mean_area_terms_.swap(terms);
    if (mean_area_forms_.size()>1) mean_area_ids_.swap(masks);
    return true;
}

// Градиенты газа нужны, пока суммируются вклады в узлы. Обрабатываем одну группу
// элементов и затем отдаём ту же рабочую память следующей группе. При склейке MPI
// несколько локальных вершин могут обозначать один узел, поэтому используем готовую incidence_.
void Aes::prepare_gradient_tiles(MeshIndex capacity) {
    if (cells_.size()<=capacity) return;
    const MeshIndex count=(cells_.size()-1)/capacity+1;
    gradient_tiles_.resize(count);
    // Вхождения в узел отсортированы по номеру элемента. В каждом диапазоне
    // достаточно одного отрезка на узел, внутри него суммирование идёт в порядке исходной сетки.
    std::vector<MeshIndex> sizes(count);
    for (unsigned pass=0;pass<2;++pass) {
        for (MeshIndex node=0;node<op_.row_count;++node) {
            MeshIndex first=offsets_[node];
            const MeshIndex end=offsets_[node+1];
            do {
                const MeshIndex tile=first==end ? 0 : incidence_[first]/8/capacity;
                MeshIndex next=first;
                while (next<end && incidence_[next]/8/capacity==tile) ++next;
                if (!pass) ++sizes[tile];
                else gradient_slices_[sizes[tile]++]={node,first,next};
                first=next;
            } while (first<end);
        }
        if (pass) break;
        MeshIndex offset=0;
        for (MeshIndex t=0;t<count;++t) {
            const auto length=sizes[t];
            gradient_tiles_[t]={t*capacity,std::min<MeshIndex>(capacity,cells_.size()-t*capacity),offset,length,
                                cells_[t*capacity].first_vertex};
            sizes[t]=offset;
            offset+=length;
        }
        gradient_slices_.resize(offset);
    }
}

// Собирает список вязких вкладов каждого узла в исходном порядке элементов.
void Aes::index_local_vertices() {
    // Формируем строки в исходном порядке ячеек: порядок сложения вязкой невязки сохраняется.
    offsets_.assign(op_.row_count+1,0);
    for (auto& cell : cells_) {
        cell.first_vertex = op_.vertex_count;
        op_.vertex_count += cell.count;
        op_.neighbour_count += cell.count*(cell.count-1);
        for (unsigned i = 0; i < cell.count; ++i) ++offsets_[cell.node[i]+1];
    }
    std::partial_sum(offsets_.begin(),offsets_.end(),offsets_.begin());
    incidence_.resize(offsets_.back());
    auto next = offsets_;
    for (MeshIndex c = 0; c < cells_.size(); ++c) {
        const auto& cell = cells_[c];
        for (unsigned i = 0; i < cell.count; ++i) incidence_[next[cell.node[i]]++] = 8*c+i;
    }
}

// До склейки периодических узлов запоминает геометрические координаты и тип локальных ячеек.
void Aes::prepare_coordinates(const MeshPartition& part, const ResidualFrame& frame, const Processes& world) {
    const auto mesh = part.mesh.view();
    keep_affine_input_=keep_affine_input_ && mesh.dimension==3 && mesh.cell_count>0;
    // Геометрический номер берём до склейки периодических узлов. Так один
    // расчётный узел может по-прежнему иметь разные координаты на двух границах.
    if (keep_affine_input_ && world.size==1 && mesh.node_count<=UINT32_MAX) {
        tetra_cells_.resize(mesh.cell_count);
        tetra_position_.resize(mesh.node_count);
        parallel_for(mesh.node_count,[&](MeshIndex n) {
            const auto point=mesh.coordinate(n);
            for (unsigned k=0;k<3;++k) {
                const auto axis=frame.axis[k];
                tetra_position_[n][k]=axis.x*point[0]+axis.y*point[1]+axis.z*point[2];
            }
        });
        parallel_for(mesh.cell_count,[&](MeshIndex e) {
            const auto nodes=mesh.cell_nodes(e);
            for (unsigned j=0;j<nodes.size;++j) tetra_cells_[e].vertex[j]=static_cast<std::uint32_t>(nodes[j]);
        });
    }
    op_.dim = mesh.dimension;
    // На целом разделе тип можно определить до выделения массивов.
    // Для MPI итоговый набор ячеек известен после обмена.
    hex_mesh_ = mesh.dimension == 3 && mesh.cell_count != 0;
    if (world.size == 1) {
        for (MeshIndex i = 0; i < mesh.cell_count && hex_mesh_; ++i)
            hex_mesh_ = mesh.cell_nodes(i).size == 8;
    }
}

// Упаковывает вершины прямоугольных гексаэдров для фильтра с учётом порядка обхода CPU и GPU.
void Aes::prepare_box_nodes() {
    // Если вся локальная сетка состоит из прямоугольных гексаэдров,
    // выписываем восемь номеров в одинаковом геометрическом порядке.
    // На GPU одновременные обращения соседних потоков лежат подряд.
    if (op_.computes_les() && !op_.node_scale.active && op_.dim==3 && !cells_.empty() &&
        std::all_of(filters_.begin(),filters_.end(),[](const turbulence::FilterCell& f){return f.rectangular_box;})) {
        bool narrow=true;
        for (const auto& cell:cells_)
            for (auto n:cell.node) if (n>UINT32_MAX) narrow=false;
        if (narrow) {
            op_.box_stride=gpu_filter_ ? cells_.size() : 1;
            op_.box_pitch=gpu_filter_ ? 1 : 8;
            box_nodes_.resize(cells_.size()*8);
            for (size_t e=0;e<cells_.size();++e) for (unsigned k=0;k<8;++k) {
                const auto i=filters_[filter_indices_[e]].corner_node[k];
                box_nodes_[op_.box_pitch*e+op_.box_stride*k]=static_cast<std::uint32_t>(cells_[e].node[i]);
            }
        }
    }
}

// Строит геометрию и рабочие связи AES для выбранной подобласти и базиса импульса.
void Aes::prepare(const MeshPartition& part, const PeriodicPartition* seam, const ResidualFrame& frame,
                  const Processes& world, const ViscositySettings& settings, double gamma, double mach,
                  MeshIndex rows, const Locate& locate, MeshIndex first_row, std::vector<MeshIndex>* cell_ids) {
    const bool append=first_row!=~MeshIndex(0);
    if (!append) first_row=0;
    const auto mesh = part.mesh.view();
    prepare_coordinates(part,frame,world);
    // Блоки могут состоять из разных типов элементов. Упаковка для чисто
    // гексаэдральной сетки требует однородности всей таблицы, включая будущие блоки.
    if (append) hex_mesh_=false;
    op_.row_count = first_row+rows;
    op_.law = {gamma,gamma*mach*mach,1./settings.reynolds,settings.prandtl,
               settings.law == "sutherland" ? settings.sutherland_s/settings.t_amb : 0.};
    std::vector<std::vector<MeshIndex>> by_node;
    bool parallel_cells = !cell_ids && !append && world.size == 1 && mesh.cell_count >= 8192;
    parallel_cells = parallel_cells && (!op_.computes_les() || op_.node_scale.active);
    // Самостоятельный оператор AES может использовать поэлементный градиент.
    // Статический Δmax в этом режиме всё равно строится на полном узловом шаблоне.
    const bool standalone_max=!op_.node_scale.active && op_.c_des>0. &&
        op_.les.scale==turbulence::Scale::Max && mesh.dimension==3;
    if (standalone_max) {
        turbulence::NodeScaleStorage storage;
        turbulence::NodeScale geometry{};
        storage.prepare(geometry,part,seam,frame,world,op_.les.scale,rows,true);
        ddes_nodes_.resize(rows);
        const auto& ids=seam ? seam->ids : part.nodes;
        const auto& owners=seam ? seam->owners : part.node_owners;
        for (MeshIndex n=0;n<ids.size();++n) if (owners[n]==world.rank) {
            const auto row=locate(ids[n],owners[n]);
            ddes_nodes_[row].grid_length=op_.c_des*geometry.edge_length[n];
        }
    }
    if (op_.node_scale.active && op_.c_des>0.) {
            ddes_nodes_.resize(first_row+rows);
        if (op_.fixed_ddes_length) for (MeshIndex n=0;n<rows;++n) {
                const auto i=first_row+n;
            const double length=op_.les.scale==turbulence::Scale::Vol ?
                    op_.node_scale.volume_length(i,op_.dim) : op_.node_scale.edge_length[i];
                ddes_nodes_[i].grid_length=op_.c_des*length;
        }
    }
    if (!parallel_cells) world.local([&] { by_node.resize(rows); });
    // Сохраняем адрес уже упакованной формы и средние производные для фильтра.
    using CachedShape = std::pair<MeshIndex, MeanGradient>;
    std::map<GradientBuilder::ShapeKey, CachedShape> shapes;
    // Индекс первой геометрической пары AES уже служит точным ключом формы:
    // порядок вершин, связность и относительные координаты при совпадении одинаковы.
    std::map<MeshIndex,MeshIndex> filter_by_shape;
    // Добавляет элементный вклад в строящуюся геометрию AES.
    const auto add = [&](const Element& e) {
        MeanGradient mean{};
        Cell cell{};
        const auto key = GradientBuilder::shape_key(e, op_.dim);
        const auto found = shapes.find(key);
        if (found == shapes.end()) {
            const MeshIndex first = pair_heat_.size(), block = coefficients_.size();
            pair_heat_.resize(first + heat_words(e));
            if (hex_mesh_) affine_.emplace_back();
            else coefficients_.resize(block + AffineView::words(op_.dim, e.count));
            build_shape(e, cell, mean, first, block);
            if (shapes.size() >= GradientBuilder::cache_limit) shapes.clear();
            shapes.emplace(key, CachedShape{cells_.size(), mean});
        } else {
            cell = cells_[found->second.first];
            mean = found->second.second;
        }
        if (op_.computes_les() && !op_.node_scale.active) {
            auto shape=filter_by_shape.emplace(cell.first_pair,filters_.size());
            filter_indices_.push_back(shape.first->second);
            if (shape.second) {
                turbulence::FilterCell filter{};
                filter.volume=mean.volume;
                filter.vol_length=mesh.dimension==3 ? std::cbrt(mean.volume) :
                                  mesh.dimension==2 ? std::sqrt(mean.volume) : mean.volume;
                filter.min_edge=std::numeric_limits<double>::max();
                for (unsigned i=0;i<e.count;++i) {
                    filter.position[i]=e.position[i];
                    filter.gradient[i]=mean.basis[i];
                    for (unsigned j=0;j<i;++j) if (e.edge(i,j)) {
                        const double length=coordinate_length(e.position[i]-e.position[j]);
                        filter.min_edge=std::min(filter.min_edge,length);
                        filter.max_edge=std::max(filter.max_edge,length);
                    }
                }
                for (unsigned j=0;j<mesh.dimension;++j) {
                    double sum=0.;
                    for (unsigned i=0;i<e.count;++i) sum+=std::abs(mean.basis[i][j]);
                    filter.gradient_sum=std::max(filter.gradient_sum,sum);
                }
                filter.prepare_geometry(e.count,op_.les.scale==turbulence::Scale::OmegaTilde ||
                                                op_.les.scale==turbulence::Scale::Sla);
                if (filter.rectangular_box) {
                    // Для формулы среднего градиента важны и координаты, и
                    // связность: три ребра каждого угла идут вдоль трёх осей.
                    for (unsigned k=0;k<8;++k) for (unsigned axis=0;axis<3;++axis) {
                        if (!e.edge(filter.corner_node[k],filter.corner_node[k^(1u<<axis)]) ||
                            !std::isfinite(filter.face_gradient[axis]))
                            filter.rectangular_box=false;
                    }
                }
                filters_.push_back(filter);
            }
        }
        if (keep_affine_input_) {
            affine_input_.emplace_back();
            remember_affine_input(cells_.size(),e);
        }
        cell.first_vertex = op_.vertex_count;
        op_.vertex_count += cell.count;
        for (unsigned i = 0; i < e.count; ++i) {
            cell.node[i] = locate(e.nodes[i],e.owners[i]);
            if (e.owners[i] == world.rank) {
                by_node.at(cell.node[i]-first_row).push_back(8*cells_.size()+i);
                op_.neighbour_count += e.count-1;
            }
        }
        cells_.push_back(cell);
        if (cell_ids) cell_ids->push_back(e.id);
    };

    if (keep_affine_input_ && !parallel_cells) affine_input_.reserve(mesh.cell_count);
    if (parallel_cells) {
        prepare_local_cells(part,seam,frame,locate);
        index_local_vertices();
    } else if (world.size == 1) {
        for (MeshIndex i = 0; i < mesh.cell_count; ++i) add(describe(part,seam,frame,i));
    } else {
        Processes::Messages send;
        world.local([&] {
            send.resize(world.size);
            for (MeshIndex i = 0; i < mesh.cell_count; ++i) {
                // Единственная исходная вершина назначает отправителя. Это исключает повторное
                // включение приграничного элемента после обмена периодическими представителями.
                if (part.node_owners[mesh.cell_nodes(i)[0]] != world.rank) continue;
                const auto e = describe(part,seam,frame,i);
                const std::set<int> destinations(e.owners,e.owners+e.count);
                for (int p : destinations) mpi_records::pack(send[p],e);
            }
        });
        const auto received = world.exchange(send);
        world.local([&] {
            // Глобальный порядок элементов даёт одинаковый порядок сложения в строке на одном и нескольких процессах.
            std::map<MeshIndex,Element> sorted;
            for (const auto& message:received)
                mpi_records::each<Element,MeshError>(message,"AES: incomplete MPI element",[&](const Element& e) {
                    if (!sorted.emplace(e.id,e).second) throw MeshError("AES: duplicate MPI element");
                });
            hex_mesh_ = !append && mesh.dimension == 3 && !sorted.empty();
            for (const auto& item : sorted) hex_mesh_ = hex_mesh_ && item.second.count == 8;
            for (const auto& item : sorted) add(item.second);
        });
    }
    world.local([&] {
        if (!parallel_cells) offsets_.resize(first_row+1,incidence_.size());
        for (const auto& row : by_node) {
            incidence_.insert(incidence_.end(),row.begin(),row.end());
            offsets_.push_back(incidence_.size());
            if (op_.computes_les() && !op_.node_scale.active) {
                double sum=0., squared_length=0.;
                for (MeshIndex entry:row) {
                    const auto e=entry/8;
                    const auto& filter=filters_[filter_indices_[e]];
                    const double weight=filter.volume*cells_[e].inverse_count;
                    sum+=weight;
                    if (op_.fixed_ddes_length && !standalone_max)
                        squared_length+=weight*filter.length_squared(op_.les.scale,cells_[e].count,Coordinate{});
                }
                les_volumes_.push_back(sum);
                if (op_.c_des>0. && !standalone_max) {
                    const double length=op_.fixed_ddes_length && sum>0. ? op_.c_des*std::sqrt(squared_length/sum) : 0.;
                    ddes_nodes_.push_back({length,0.});
                }
            }
        }
        prepare_box_nodes();
        prepare_hex_filter();
        if (!append) prepare_material_vertices();
        op_.element_order = hex_mesh_;
        op_.affine = affine_.empty() ? nullptr : affine_.data();
        op_.affine_cells = hex_mesh_ ? cells_.size() : 0;
        op_.cell_count = cells_.size();
        op_.cells = cells_.data();
        op_.stencil = {coefficients_.empty() ? nullptr : coefficients_.data(), pair_heat_.data()};
        op_.offsets = offsets_.data();
        op_.incidence = incidence_.data();
        wall.resize(op_.row_count,0);
    });
}
// Формирует связи элементов с узлами для осреднения материальных коэффициентов.
void Aes::prepare_material_vertices() {
    if (cells_.empty() || (!material_from_sa_ && !op_.computes_les())) return;
    // Для однородной сетки таблица материалов хранит одинаковое число вершин на ячейку.
    const auto count = cells_.front().count;
    if (count != 3 && count != 4 && count != 6 && count != 8) return;
    if (!std::all_of(cells_.begin(), cells_.end(), [=](const Cell& cell) { return cell.count == count; })) return;
    op_.vertices_per_cell = count;
    if (!gpu_filter_ || !cache_material_) return;

    // Дополнительные плитки строим только по прежнему плану памяти ускорителя.
    for (const auto& cell : cells_)
        for (unsigned i = 0; i < count; ++i)
            if (cell.node[i] > UINT32_MAX) return;
    const unsigned lanes = Operator::material_lanes;
    packed_material_ = true;
    if (!hex_nodes_.empty()) return; // Исходный порядок вершин уже записан фильтром в такой же раскладке.
    const auto blocks=(cells_.size()-1)/lanes+1;
    if (blocks>material_vertices_.max_size()/(lanes*count)) {
        packed_material_ = false;
        return;
    }
    material_vertices_.resize(blocks*lanes*count);
    parallel_for(cells_.size(),[&](MeshIndex e) {
        auto* first=material_vertices_.data()+(e/lanes)*count*lanes+e%lanes;
        for (unsigned i=0; i<count; ++i) first[i*lanes]=static_cast<std::uint32_t>(cells_[e].node[i]);
    });
}
// Готовит геометрию гексаэдрального фильтра LES/DDES.
void Aes::prepare_hex_filter() {
    using Table=turbulence::HexFilterData;
    // Для повторяющихся форм таблица исходной геометрии уже помещается в кэш.
    // Дополнительную раскладку строим только для неоднородной сетки гексаэдров.
    const auto count=cells_.size();
    if (!op_.computes_les() || op_.dim!=3 || !count || !box_nodes_.empty() ||
        filters_.size()<count/8 || filters_.empty()) return;
    for (const auto& cell:cells_) {
        if (cell.count!=8) return;
        for (auto node:cell.node) if (node>UINT32_MAX) return;
    }
    const unsigned lanes=gpu_filter_ ? 32u : 1u;
    const auto blocks=(count-1)/lanes+1;
    if (blocks>hex_coefficients_.max_size()/(lanes*Table::Coefficients)) return;
    const auto padded=blocks*lanes;
    hex_coefficients_.resize(padded*Table::Coefficients);
    hex_nodes_.resize(padded*8);
    op_.hex_filter={hex_nodes_.data(),hex_coefficients_.data(),lanes};
    if (gpu_filter_) {
        // Для запасного расчёта диаметра нужны восемь координат, а производные
        // уже лежат в hex_coefficients_. Копируем между записями только общую часть.
        filter_extents_.resize(filters_.size());
        parallel_for(filters_.size(),[&](MeshIndex i) { filter_extents_[i]=filters_[i]; });
    }
    parallel_for(count,[&](MeshIndex e) {
        const auto& geometry=filters_[filter_indices_[e]];
        auto* col=hex_coefficients_.data()+op_.hex_filter.first(e,Table::Coefficients);
        auto* nodes=hex_nodes_.data()+op_.hex_filter.first(e,8);
        col[Table::Volume*lanes]=geometry.volume;
        col[Table::VolumeLength*lanes]=geometry.vol_length;
        col[Table::GradientSum*lanes]=geometry.gradient_sum;
        col[Table::OtherDiameter*lanes]=geometry.bounded_diameter ? geometry.remaining_length2 : -1.;
        for (unsigned k=0; k<8; ++k) {
            nodes[k*lanes]=static_cast<std::uint32_t>(cells_[e].node[k]);
            if (k) for (unsigned j=0; j<3; ++j)
                col[(Table::Basis+3*(k-1)+j)*lanes]=geometry.gradient[k][j];
        }
        if (geometry.bounded_diameter) for (unsigned k=0; k<4; ++k) {
            const auto diagonal=geometry.long_diagonal(k);
            for (unsigned j=0; j<3; ++j) col[(Table::Diagonals+3*k+j)*lanes]=diagonal[j];
        }
    });
}

// Буфер на 8192 гексаэдра занимает 2 МиБ. При точной упаковке индексов
// используем на CPU то же представление связности, что и при загрузке на GPU.
void Aes::prepare_host_tiles() {
    if (op_.gradient_tile_count) return;
    prepare_gradient_tiles(8192);
    if (gradient_tiles_.empty()) return;
    if (pack_indices(short_incidence_,incidence_.size(),incidence_.data())) {
        op_.incidence=IndexArray<MeshIndex>(short_incidence_.data());
        std::vector<MeshIndex>().swap(incidence_);
    }
    if (pack_records(short_slices_,gradient_slices_.size(),gradient_slices_.data())) {
        op_.gradient_slices=CompactTable<GradientSlice,GradientSlice32>(short_slices_.data());
        std::vector<GradientSlice>().swap(gradient_slices_);
    } else op_.gradient_slices=gradient_slices_.data();
    op_.host_gradient_tiles=gradient_tiles_.data();
    op_.gradient_tile_count=gradient_tiles_.size();
}

// Выделяет рабочие массивы вязкого оператора на CPU.
void Aes::allocate_host(MeshIndex nodes, bool implicit) {
    if (op_.element_order) {
        // На неявном шаге производные нужны повторно. При подготовке карты
        // размер групп выберет планировщик устройства.
        if (!implicit && !keep_affine_input_) prepare_host_tiles();
        gradient_cache_.resize(op_.gradient_tile_count ? 8*gradient_tiles_.front().cells : op_.vertex_count);
        op_.gradient_cache=gradient_cache_.data();
    }
    if (op_.node_scale.active && op_.computes_les()) {
        node_scale_storage_.host_work(op_.node_scale,nodes,op_.uses_node_vtm());
        op_.no_slip=wall.data();
        if (op_.c_des>0.) op_.sa.ddes=ddes_nodes_.data();
        else {
            eddy_nu_.resize(nodes);
            op_.eddy_nu=eddy_nu_.data();
        }
    } else if (op_.computes_les()) {
        samples_.resize(cells_.size());
        if (op_.c_des>0.) {
            cell_gradient_norm_.resize(cells_.size());
            op_.sa.ddes=ddes_nodes_.data();
            op_.cell_gradient_norm=cell_gradient_norm_.data();
        } else {
            eddy_nu_.resize(nodes);
            op_.eddy_nu=eddy_nu_.data();
        }
        op_.no_slip=wall.data();
        op_.filter_indices=filter_indices_.data(); op_.les_volumes=les_volumes_.data();
        op_.box_nodes=box_nodes_.empty() ? nullptr : box_nodes_.data();
        op_.filters=filters_.data(); op_.samples=samples_.data();
    }
    gas_.resize(nodes);
    material_.resize(cells_.size());
    rows_.resize(wall.size());
    op_.node_count = nodes;
    op_.gas = gas_.data();
    op_.material = material_.data();
    op_.rows = rows_.data();
}
// После явной стадии на одном процессе узловая вязкость уже готова.
// В остальных случаях пересчитываем её по текущему полю, включая узлы соседей.
void Aes::evaluate(const double* state, const EulerState* cached, bool gas_is_current, Evaluation phase,bool collect_cfl) {
    host_parallel::ensure_runtime();
    auto stage=op_;
    stage.collect_cfl=collect_cfl;
    execution::evaluate(host_parallel::Execution(),stage,state,cached,phase,!gas_is_current && stage.needs_gas(phase));
}
}
}
