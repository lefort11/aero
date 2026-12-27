#include "scheduled_output.h"
#include "history/table.h"
#include "fwh/sources.h"
#include "async_output/queue.h"
#include "sha256.h"
#include <iomanip>
#include <locale>
#include "visualization/zone_files.h"
#include "../mesh/mesh.h"
#include "../riemannsolver/euler.h"
#include "../parallel/parallel_for.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <iostream>
#include <numeric>
#include <utility>

namespace aero {
// Накопление по уникальным расчётным узлам, включая периодические отображения.
void FieldAverage::sample(std::uint64_t step, const FieldRows& rows, const std::vector<std::size_t>& slots, std::size_t nodes) {
    if (count && step == last_sample) return;
    columns = static_cast<unsigned>(rows.columns.size());
    const auto width = columns;
    if (!width || nodes > sums.max_size() / width || (!slots.empty() && slots.back() >= nodes) ||
        (count && sums.size() != nodes * width))
        throw FieldError("output: incompatible averaging field size");
    if (!count) sums.assign(nodes * width, 0.);
    parallel_for(slots.size(), [&](std::size_t i) {
        const auto slot = slots[i];
        rows.visit(slot, slot, [&](std::size_t k, double value) { sums[slot * width + k] += value; });
    });
    ++count;
    last_sample = step;
}

// Создаёт выходное поле с заданным именем, точностью и размером.
Field output_field(const std::string& name, FieldPrecision precision) {
    Field f;
    f.name = name;
    f.precision = precision;
    f.location = FieldLocation::Node;
    f.components = {"value"};
    return f;
}

// Связывает расписание зон с геометрией и полями для записи снимков.
ScheduledOutput::ScheduledOutput(const std::vector<OutputZone>& zones, const std::string& directory,
                                 const Mesh& mesh, double gamma, std::vector<std::uint64_t> node_dof,
                                 std::size_t state_nodes)
    : OutputSchedule(zones, mesh.data().dimension), gamma_(gamma), dimension_(mesh.data().dimension) {
    if (std::any_of(zones.begin(),zones.end(),[](const OutputZone& z){return z.average;})) {
        slots_.assign(node_dof.begin(), node_dof.end());
        if (slots_.empty()) {
            slots_.resize(mesh.view().node_count);
            std::iota(slots_.begin(), slots_.end(), std::size_t(0));
        } else {
            std::sort(slots_.begin(), slots_.end());
            slots_.erase(std::unique(slots_.begin(), slots_.end()), slots_.end());
        }
    }
    if (!zones.empty())
        local_ = LocalFieldOutput(directory, mesh, gamma, std::move(node_dof), state_nodes);
}
// Подготавливает локальную запись полей с учётом нумерации узлов.
LocalFieldOutput::LocalFieldOutput(const std::string& directory, const Mesh& mesh, double gamma,
                                   std::vector<std::uint64_t> node_dof, std::size_t state_nodes, const LinearBackground& background)
    : mesh_(&mesh), directory_(directory), gamma_(gamma), background_(background) {
    if (directory.empty() || !std::isfinite(gamma) || gamma <= 1)
        throw std::invalid_argument("output: invalid directory or gamma");
    metadata_ = FieldSnapshot(mesh);
    const auto count = metadata_.counts[0];
    const unsigned d = metadata_.dimension;
    const auto limit = std::vector<double>().max_size() / (d + 2);
    if (count > limit || state_nodes > limit)
        throw FieldError("output: too many nodes");
    nodes_ = static_cast<std::size_t>(count);
    if (!node_dof.empty()) {
        if (node_dof.size() != nodes_)
            throw FieldError("output: wrong node map length");
        const auto maximum = *std::max_element(node_dof.begin(), node_dof.end());
        // Массив состояния раздела может также содержать узлы соседей, отсутствующие в его выходной сетке.
        if (maximum >= (state_nodes ? state_nodes : count))
            throw FieldError("output: invalid node map");
        nodes_ = state_nodes ? state_nodes : static_cast<std::size_t>(maximum + 1);
        node_dof_ = std::move(node_dof);
    } else if (state_nodes && state_nodes != nodes_)
        throw FieldError("output: missing node map");
}
// Создаёт расписание зон и выбирает их столбцы по размерности задачи.
OutputSchedule::OutputSchedule(const std::vector<OutputZone>& zones, unsigned dimension) {
    validate_output_zones(zones);
    for (const auto& config : zones) {
        Zone z;
        z.config = config;
        z.config.variables.clear();
        // Добавляет выбранное поле в набор данных записываемой зоны.
        const auto append=[&](unsigned c) {
            if (c >= diagnostic::ColumnCount) throw FieldError("["+config.name+"] unknown diagnostic column");
            const unsigned axis=c>=diagnostic::DensityPrime && c<=diagnostic::EnergyPrime ? c-diagnostic::DensityPrime : c;
            if(axis<=3 && axis>dimension) throw FieldError("["+config.name+"] "+diagnostic::name(c)+" exceeds mesh dimension");
            if(std::find(z.columns.begin(),z.columns.end(),c)!=z.columns.end())
                throw FieldError("["+config.name+"] duplicate expanded column "+diagnostic::name(c));
            z.columns.push_back(c); z.config.variables.emplace_back(diagnostic::name(c));
        };
        if (config.fwh_wall()) {
            if (dimension!=3) throw FieldError("fwh_wall requires a three-dimensional flow");
            z.columns={diagnostic::Pressure};
            z.config.variables=config.variables;
        } else if (config.compact_sources()) {
            if (dimension!=3) throw FieldError("FW-H sources require a three-dimensional flow");
            z.columns={diagnostic::Density,diagnostic::Ux,diagnostic::Uy,diagnostic::Uz,diagnostic::Pressure};
            z.config.variables=config.variables;
        } else for(const auto& key:config.variables) {
            if(key=="primary" || key=="fluctuations") {
                const unsigned start=key=="primary"?diagnostic::Density:diagnostic::DensityPrime;
                for(unsigned c=0;c<6;++c) if(c<=dimension || c>=4) append(start+c);
            } else if(key=="turbulence") {append(diagnostic::WorkingNu);append(diagnostic::EddyNu);}
            else {
                const unsigned c = config.monitor ? history::column(key) : history::End;
                if (c == history::End) {
                    append(diagnostic::column(key));
                    continue;
                }
                // Общие величины пишутся один раз, вне цикла интерполяции по точкам.
                if (!history::common(c)) z.columns.push_back(c);
                z.config.variables.push_back(key);
            }
        }
        // Для поворота одного столбца скорости нужны и другие проекции.
        // Дополняем только вектор мгновенного снимка в подвижных осях.
        // Исходный порядок запрошенных полей остаётся прежним.
        if (config.motion && (config.motion->phase || config.motion->omega) &&
            !config.monitor && !config.compact_sources() && !config.fwh_wall()) {
            const auto selected=[&](unsigned c) {
                return std::find(z.columns.begin(),z.columns.end(),c)!=z.columns.end();
            };
            if (selected(diagnostic::Ux) || selected(diagnostic::Uy) || selected(diagnostic::Uz))
                for (unsigned j=0;j<dimension;++j)
                    if (!selected(diagnostic::Ux+j)) append(diagnostic::Ux+j);
        }
        if (config.average) {
            io_detail::Sha256Buffer hash;
            std::ostream key(&hash);
            key.imbue(std::locale::classic());
            key << std::setprecision(17) << config.tmin << ' ' << config.interval << ' ' << config.every_time
                << ' ' << (config.every_time ? 0 : config.every_steps) << ' ' << config.name << '\n';
            for (const auto& name : z.config.variables) key << name << '\n';
            z.config.average_key = hash.hex_digest();
        }
        z.next_tick = config.tmin > 0. || config.monitor || config.appends_history() || config.average ? 0 : 1;
        zones_.push_back(z);
    }
}
// Вычисляет ближайшее физическое время записи зоны по целочисленному номеру срока.
double OutputSchedule::Zone::deadline() const {
    const double target = config.tmin + static_cast<double>(next_tick) * config.every_time;
    if (target <= config.tmax) return target;
    const double tolerance = std::min(config.every_time * .25, 4 * std::numeric_limits<double>::epsilon() * config.tmax);
    return target - config.tmax <= tolerance ? config.tmax : std::numeric_limits<double>::infinity();
}
namespace {
// Возвращает допуск сравнения сроков с учётом интервала и текущего времени.
double time_tolerance(double interval, double time) {
    return std::min(interval * .25, 4 * std::numeric_limits<double>::epsilon() * time);
}
}

// Вычисляет конец окна по его номеру, не накапливая ошибку отдельных приращений.
double OutputSchedule::Zone::window_end() const {
    if (!window) return std::numeric_limits<double>::infinity();
    const double end = config.tmin + static_cast<double>(window) * config.interval;
    return end > config.tmax && end - config.tmax <= time_tolerance(config.interval, config.tmax)
        ? config.tmax : end;
}

// Проверяет достижение срока закрытия окна в заданный момент.
bool OutputSchedule::Zone::closing(double time) const {
    const double end = window_end();
    return std::isfinite(end) && end <= config.tmax && end - time <= time_tolerance(config.interval, end);
}

// Проверяет, нужно ли учитывать шаг в текущем окне усреднения.
bool OutputSchedule::Zone::sampling(std::uint64_t step, double time) const {
    if (!config.every_time) return step > 0 && step % config.every_steps == 0;
    const double target = deadline();
    return std::isfinite(target) && std::abs(time - target) <= time_tolerance(config.every_time, target);
}

// Проверяет срок выдачи зоны по шагу или физическому времени.
bool OutputSchedule::Zone::due(std::uint64_t step, double time, bool final_field) const {
    if (config.average) {
        if (!window || window_end() > config.tmax || time > config.tmax ||
            time + time_tolerance(config.interval, time) < config.tmin || (wrote && step <= last_step)) return false;
        return sampling(step,time) || closing(time);
    }
    // Для интеграла нужен слой с каждой стороны границ окна, в том числе
    // начальное поле. Дополнительных ограничений на физический шаг нет.
    if (config.monitor && config.monitor->per_revolution()) return window && (!wrote || step>last_step);
    if (time < config.tmin || time > config.tmax) return false;
    // Для CSV завершение только сбрасывает буфер. Вне расписания строк не добавляем.
    if (config.monitor) return (!wrote || step>last_step) && sampling(step,time);
    if (final_field) return !config.appends_history() || !wrote || step!=last_step;
    if (step==0 && !wrote && config.appends_history() && config.every_time && config.tmin==0.) return true;
    if (step <= last_step)
        return false;
    if (!config.every_time)
        return step % config.every_steps == 0;
    const double target = deadline();
    if (!std::isfinite(target))
        return false;
    // Объединяем сроки, отличающиеся лишь округлением, например 3 × 0.1 и 0.3.
    const double tolerance =
        std::min(config.every_time * 0.25, 4 * std::numeric_limits<double>::epsilon() * target);
    if (time - target > tolerance)
        throw FieldError("[" + config.name + "] missed output time; use limit_dt before stepping");
    return target - time <= tolerance;
}
// Переносит расписание за восстановленные шаг и время, исключая повтор старых снимков.
void OutputSchedule::resume(std::uint64_t step, double time) {
    for (auto& zone : zones_) {
        zone.last_step = step;
        zone.wrote = true;
        if (zone.config.monitor && zone.config.monitor->per_revolution() && time>=zone.config.tmax)
            zone.window=0;
        if (zone.config.average && time >= zone.config.tmin) {
            double elapsed = (time-zone.config.tmin)/zone.config.interval;
            if (!(elapsed < static_cast<double>(std::numeric_limits<std::uint64_t>::max())))
                throw FieldError("output: restored window exceeds schedule range");
            zone.window = static_cast<std::uint64_t>(elapsed) + 1;
            if (zone.closing(time)) ++zone.window;
            if (zone.config.multi == OutputFileMode::Replace && zone.window > 1) zone.window = 0;
        }
        if (!zone.config.every_time || time < zone.config.tmin || time >= zone.config.tmax)
            continue;
        const double passed = std::floor((time - zone.config.tmin) / zone.config.every_time);
        const double limit = static_cast<double>(std::numeric_limits<std::uint64_t>::max());
        if (!(passed >= 0 && passed < limit))
            throw FieldError("output: restored time exceeds schedule range");
        zone.next_tick = static_cast<std::uint64_t>(passed) + 1;
        const double target = zone.deadline();
        const double tolerance =
            std::min(zone.config.every_time * 0.25, 4 * std::numeric_limits<double>::epsilon() * target);
        if (std::isfinite(target) && target - time <= tolerance)
            ++zone.next_tick;
        if (!(zone.deadline() > time))
            throw FieldError("output: restored deadline cannot advance");
    }
}
// Ограничивает шаг ближайшим сроком записи активной зоны.
double OutputSchedule::limit_dt(double time, double candidate) const {
    if (!(time >= 0 && std::isfinite(time) && candidate > 0 && std::isfinite(candidate)))
        throw FieldError("output: invalid time or proposed dt");
    return std::min(candidate, next_deadline(time) - time);
}

// Находит ближайший срок среди всех зон для ограничения следующего шага.
double OutputSchedule::next_deadline(double time) const {
    double nearest = std::numeric_limits<double>::infinity();
    for (const auto& zone : zones_) {
        if (zone.config.average) {
            const double end = zone.window_end();
            if (!zone.window || end > zone.config.tmax) continue;
            if (!(end > time)) throw FieldError("[" + zone.config.name + "] averaging window cannot advance");
            nearest = std::min(nearest, end);
        }
        if (zone.config.every_time > 0 && time < zone.config.tmax) {
            const double target = zone.deadline();
            if (!(target > time))
                throw FieldError("[" + zone.config.name + "] pending output at current time");
            nearest = std::min(nearest, target);
        }
    }
    return nearest;
}
// Проверяет, наступил ли шаг или физическое время записи зоны.
bool OutputSchedule::due(std::uint64_t step, double time, bool final_field) const {
    if (!(time >= 0 && std::isfinite(time)))
        throw FieldError("output: invalid accepted time");
    bool any = false;
    for (const auto& zone : zones_)
        if (zone.due(step, time, final_field))
            any = true;
    return any;
}
// Проверяет, понадобится ли столбец хотя бы одной зоне именно в этом снимке.
bool OutputSchedule::column_due(unsigned column, std::uint64_t step, double time, bool final_field) const {
    for (const auto& zone : zones_)
        if (zone.due(step, time, final_field) && (!zone.config.average || zone.sampling(step,time)) &&
            std::find(zone.columns.begin(), zone.columns.end(), column) != zone.columns.end())
            return true;
    return false;
}
// Отсчёт сил history и запись fwh_wall могут иметь разные сроки. Для обеих зон
// достаточно одного прохода Д2 по стенкам принятого слоя (step, time, final_field).
bool OutputSchedule::wall_load_due(std::uint64_t step, double time, bool final_field) const {
    for (const auto& zone : zones_) {
        const auto& config=zone.config;
        if (((config.monitor && config.monitor->forces()) || config.fwh_wall()) &&
            zone.due(step,time,final_field)) return true;
    }
    return false;
}
// Параметры шага и редукция силы не требуют выгрузки поля. Для диагностики
// производных и средних сохраняем общий путь с полными снимками.
OutputReadback OutputSchedule::readback(std::uint64_t step, double time) const {
    auto mode=OutputReadback::None;
    for (const auto& zone : zones_) if (zone.due(step,time)) {
        if (zone.config.average || (!zone.config.monitor && zone.config.submesh.empty() && !zone.config.fwh_wall()))
            return OutputReadback::Full;
        if (zone.columns.empty()) continue;
        for (auto c : zone.columns)
            if (c>diagnostic::Energy && c!=diagnostic::Mach && c!=diagnostic::Cp &&
                c!=history::LocalDt && c!=history::LocalCourant) return OutputReadback::Full;
        if (!zone.config.monitor) mode=OutputReadback::Surfaces;
        else if (mode==OutputReadback::None) mode=OutputReadback::Probes;
    }
    return mode;
}
// Ищет зону усреднения с таким же ключом, как в контрольной точке.
bool OutputSchedule::uses_average(const std::string& key) const {
    return std::any_of(zones_.begin(),zones_.end(),[&](const Zone& z){return z.config.average && z.config.average_key == key;});
}

// Обрабатывает принятый шаг, накапливает средние и записывает назначенные снимки.
void ScheduledOutput::write(std::uint64_t step, double time, const std::vector<double>& state) {
    write_due(step, time, [&](const OutputZone& zone, const std::vector<unsigned>& columns, bool sample, bool publish) {
        diagnostic::Fields data;
        if (zone.average) {
            auto& average = averages_[zone.name];
            const LinearBackground background{};
            if (sample) average.sample(step, {state.data(), dimension_, gamma_, background, data, columns},
                                       slots_, state.size() / (dimension_ + 2));
            if (!publish) return;
            if (!average.count) {
                std::cerr << "[" << zone.name << "] no samples in window ending at " << time << '\n';
                return;
            }
            data.average_count = static_cast<double>(average.count);
            data.averaged = average.sums.data();
        }
        local_.write(zone, columns, step, time, state, data);
        if (zone.average) averages_.erase(zone.name);
    });
}
// Записывает зоны, срок которых наступил на принятом шаге.
void OutputSchedule::write_due(std::uint64_t step, double time, const Writer& writer, bool final_field) {
    if (!final_field && !due(step, time))
        return;
    for (auto& zone : zones_)
        if (zone.due(step, time, final_field)) {
            const bool sample = !zone.config.average || zone.sampling(step,time);
            const bool publish = !zone.config.average || zone.closing(time);
            writer(zone.config, zone.columns, sample, publish);
            if (zone.config.monitor && zone.config.monitor->per_revolution() && time>=zone.config.tmax)
                zone.window=0;
            if (zone.config.average && publish)
                zone.window = zone.config.multi == OutputFileMode::Replace ? 0 : zone.window + 1;
            zone.wrote = true;
            zone.last_step = step;
            if (sample && (zone.config.average || !final_field) && zone.config.every_time > 0)
                ++zone.next_tick;
        }
}
// Формирует выбранные поля и записывает снимок зоны в нужном формате.
void LocalFieldOutput::write(const OutputZone& zone, const std::vector<unsigned>& columns, std::uint64_t step,
                             double time, const std::vector<double>& state,const diagnostic::Fields& scalars,
                             OutputQueue* queue) const {
    const unsigned width = metadata_.dimension + 2;
    if (state.size() != nodes_ * width)
        throw FieldError("output: incorrect conservative state size");
    auto snap = metadata_;
    snap.step = step;
    snap.time = time;
    const auto count = static_cast<std::size_t>(snap.counts[0]);
    const OutputSlot slot(queue, count, columns.size());
    for (const auto& name : zone.variables) {
        snap.fields.push_back(output_field(name,zone.precision));
        snap.fields.back().values.resize(count);
    }
    const FieldRows rows{state.data(), snap.dimension, gamma_, background_, scalars, columns};
    parallel_for(count, [&](std::size_t i) {
        const auto node = node_dof_.empty() ? i : static_cast<std::size_t>(node_dof_[i]);
        rows.visit(node, node, [&](std::size_t k, double value) { snap.fields[k].values[i] = value; });
    });
    write_zone_files(directory_, zone, mesh_, std::move(snap), slot);
}
}
