#pragma once
#include "partition_operator.h"
#include "run_control.h"
#include "steady_control.h"
#include "time_loop.h"
#include "../io/settings_text.h"
#include <locale>
#include <set>

namespace aero {

// Один регулятор на всю задачу. Оператор задаёт нумерацию и раскладку поля,
// обмен метками и обновление параметров уже подготовленных потоков.
// Пробный шаг и возврат поля передаются отдельно, чтобы использовать штатные
// буферы стадий и Ньютона и не копировать сетку при каждом изменении CFL.
template<class Operator>
class StabilizedStepper {
protected:
    using Id = MeshIndex; // Локальный или сквозной номер узла.
    Operator& op_; // Действия над полями и расчётной сеткой.
    ControlFile control_file_;           // Файл команд в корне --output сохраняется и при продолжении.
    const Processes& world_;             // Процессы, участвующие в общем шаге.
    bool runtime_steady_steps_ = false; // Параметры псевдошага из control.txt сохраняются и при stabilization=off.
    bool runtime_settings_ = false; // Записываем ручные настройки вместе с полем для --recover.
    RunSettings& run_;             // Схема по времени, допуски и выбранная карта.
    std::set<Id> master_low_; // Глобальные номера узлов с пониженным порядком на процессе 0.
    std::set<Id> report_failed_; // Уникальные отказавшие узлы с предыдущего Report.
    // Число отказов и размер сетки для статистики шага.
    Id failed_count_ = 0, total_cells_ = 0;
    bool have_marks_ = false; // Одинаков на всех процессах, включая пустые подобласти.
    // Состояние адаптивного регулятора CFL.
    AdaptiveCourant courant_;
    std::vector<double> marks_; // Признак понижения порядка в начале каждой строки обмена.
    bool accepted_fluxes_ = false; // Верны ли балансы при текущих настройках и состоянии.

    // Добавляет к ошибке номер шага и выбранный порядок BDF.
    std::runtime_error implicit_error(const TimeStep& step, const std::exception& error) const {
        return std::runtime_error(std::string(run_.implicit_settings.second_order ? "BDF2 step " : "BDF1 step ")
                                  + std::to_string(step.number) + ": " + error.what());
    }

public:
    // Связывает регулятор с оператором, процессами и изменяемыми настройками задачи.
    StabilizedStepper(Operator& op, const Processes& world, RunSettings& run)
        : op_(op), world_(world), run_(run), courant_(run.stabilization, run.cfl) {
        if (!run.background.active() && (run.first_order_start(0., 0) || run.reconstruction.scheme == ReconstructionScheme::FirstOrder))
            total_cells_ = world.sum(op.owned.size());
    }

    // Текущее безразмерное число Куранта для ближайшей попытки.
    double courant() const { return courant_.value(); }

    // При изменении реконструкции или CFL нужна повторная сборка первого баланса.
    bool needs_refresh() const { return !accepted_fluxes_; }

    // Запоминает успешную сборку баланса для следующей попытки.
    void refreshed() { accepted_fluxes_ = true; }

    // Возвращает число уникальных отказов с последнего отчёта и начинает новый интервал.
    Id take_failures() {
        const Id count = report_failed_.size();
        report_failed_.clear();
        return count;
    }

    // Снимаем локальные метки также на обменных узлах MPI и в таблице граней на GPU.
    void reset_marks() {
        if (!have_marks_) return;
        std::fill(marks_.begin(), marks_.end(), 0.);
        op_.set_low_order(marks_);
        marks_.clear();
        master_low_.clear();
        have_marks_ = false;
        accepted_fluxes_ = false;
    }

    // После принятия шага все ранги уже прочитали один набор команд. Меняем
    // только правило выбора dt: поле и накопленная пространственная матрица остаются пригодными.
    void set_steady_steps(LocalStepMode local, double max_ratio) {
        world_.local([&] { op_.set_steady_steps(local, max_ratio); });
        run_.local_time_step = local;
        run_.local_time_step_max_ratio = max_ratio;
        runtime_steady_steps_ = true;
    }

    // Создаёт файл интерактивных команд на корневом процессе.
    void prepare_control_file() {
        if (!world_.rank) control_file_.open(run_.directories.output);
    }

    // Читает команды управления и применяет изменения к расчёту.
    bool control(Id step, bool& settings_changed) {
        RunControl command(run_, courant());
        if (!command.read(control_file_, world_)) return false;
        settings_changed = command.change_steady_steps || command.change_cfl || command.reset ||
                           run_.upw_coeff != command.upwind || run_.mp6_hybrid != command.hybrid;
        if (command.change_steady_steps) set_steady_steps(command.local_time_step, command.local_time_step_max_ratio);
        if (command.reset) reset_marks();
        if (command.change_cfl) {
            const double previous_cfl = courant();
            run_.stabilization = command.limits;
            courant_.configure(command.limits, command.cfl);
            op_.set_courant(previous_cfl, courant(), run_.uses_implicit_time());
            runtime_settings_ = true;
            accepted_fluxes_ = false;
        }
        if (run_.upw_coeff != command.upwind || run_.mp6_hybrid != command.hybrid) {
            run_.upw_coeff = command.upwind;
            run_.mp6_hybrid = command.hybrid;
            world_.local([&] { op_.set_flux_weights(command.upwind, command.hybrid); });
            runtime_settings_ = true;
            accepted_fluxes_ = false;
        }
        if (command.change_cfl && run_.stabilization.mode == "low" && courant() >= .99 * command.limits.maximum)
            reset_marks();
        if (!world_.rank) {
            command.report_accepted(std::cout);
            std::cout << "Control applied after step " << step << ", CFL = " << courant()
                      << ", upw_coeff = " << command.upwind << ", mp6_hybrid = " << command.hybrid
                      << ", cfl_min = " << command.limits.minimum << ", cfl_max = " << command.limits.maximum
                      << ", cfl_num_steps = " << command.limits.interval << ", cfl_coeff = " << command.limits.factor
                      << ", first-order cells = " << first_order_cells() << std::endl;
        }
        return command.stop;
    }

    // Фиксирует успешный шаг и обновляет параметры следующей попытки.
    void accepted(bool startup_finished = false) {
        const double previous_cfl = courant();
        // Последний принятый шаг первого порядка уже попал в отчёт со своим CFL.
        // В recovery записываем CFL следующего шага и новый счётчик успешных шагов.
        if (startup_finished) {
            const auto& limits = run_.stabilization;
            const double initial = std::max(limits.minimum, std::min(run_.cfl, limits.maximum));
            courant_.configure(limits, initial);
            if (!world_.rank)
                std::cout << "First-order startup complete: restarting CFL at " << initial << '\n';
        } else if (!courant_.accept()) return;
        op_.set_courant(previous_cfl, courant(), run_.uses_implicit_time());
        accepted_fluxes_ = false;
        if (run_.stabilization.mode == "low" && have_marks_ &&
            courant() >= .99 * run_.stabilization.maximum) {
            reset_marks();
            if (!world_.rank) std::cout << "Restored reconstruction, first-order cells = " << first_order_cells() << '\n';
        }
    }

    // advance выполняет пробу. backup(false) подготавливает сохранение,
    // backup(true) возвращает поле при отказе. Каждая операция сама согласует ошибки
    // обмена. Результат false требует повтора с тем же номером.
    template<class Advance, class Backup>
    bool attempt(const TimeStep& step, Advance&& advance, Backup&& backup) {
        if (run_.stabilization.active()) backup(false);
        try {
            advance();
            return true;
        } catch (const implicit::LinearSolveFailure& e) {
            if (run_.local_time_step != LocalStepMode::Auto) throw implicit_error(step,e);
            op_.retry_auto_step(step.dt);
            accepted_fluxes_ = false;
            if (!world_.rank)
                std::cout << "RETRY step " << step.number << " | " << e.what()
                          << " | dt_min " << step.dt << " -> " << .5*step.dt << std::endl;
            return false;
        } catch (RejectedGasState& rejection) {
            record_failed_nodes(rejection.local_nodes, rejection.total);
            backup(true);
            if (run_.stabilization.local_order()) {
                op_.set_low_order(marks_);
                have_marks_ = true;
            }
            const double previous_cfl = courant();
            courant_.reject();
            op_.set_courant(previous_cfl, courant(), run_.uses_implicit_time());
            // При повторе уменьшаем поле шагов отказавшей попытки. Новый старт
            // по геометрическому CFL мог увеличить dt там, где auto уже его сократил.
            const bool auto_retry = run_.local_time_step == LocalStepMode::Auto;
            const double retry_dt = auto_retry ? op_.reduce_auto_attempt(step.dt, courant()/previous_cfl) : 0.;
            accepted_fluxes_ = false;
            if (!world_.rank) {
                // Сообщаем сразу при каждом откате, даже если периодический отчёт выключен.
                std::ostringstream message;
                message << std::setprecision(17) << "RETRY step " << step.number
                        << " | CFL " << previous_cfl << " -> " << courant() << " | failed nodes = " << failed_count_;
                if (auto_retry) message << " | dt_min " << step.dt << " -> " << retry_dt;
                std::cout << message.str() << std::endl;
            }
            return false;
        }
    }

    // Возвращает активное расписание или nullptr при отключённой грубой коррекции.
    multigrid::CycleSchedule* active_cycle() const {
        if (run_.implicit_settings.steady_multigrid) return &op_.coarse_schedule();
        return nullptr;
    }

    // Храним глобальные номера. После перезапуска разбиение MPI может измениться.
    std::string checkpoint() const {
        if (world_.rank) return {};
        const auto* spread = op_.step_spread();
        const bool save_spread = spread && spread->reference() >= 0.;
        if (!save_spread && !run_.implicit_settings.steady_multigrid && !run_.stabilization.active() &&
            !runtime_settings_ && !runtime_steady_steps_) return {};
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::setprecision(17) << "ready " << runtime_settings_ << ' ';
        if (runtime_settings_) {
            const auto& limits = run_.stabilization;
            out << run_.upw_coeff << ' ' << run_.mp6_hybrid << ' ' << limits.minimum << ' '
                << limits.maximum << ' ' << limits.factor << ' ' << limits.interval << ' ';
        }
        out << run_.stabilization.mode << ' ' << std::setprecision(17) << courant() << ' ' << courant_.successes();
        for (const auto* group : {&master_low_, &report_failed_}) {
            out << ' ' << group->size();
            for (Id node : *group) out << ' ' << node;
        }
        // Старые recovery заканчиваются списками узлов. Дописываем режим только
        // после ручной команды, чтобы в остальных случаях действовал текущий implicit.txt.
        if (runtime_steady_steps_) {
            out << " local_time_step " << local_step_name(run_.local_time_step) << ' ';
            if (run_.local_time_step_max_ratio) out << run_.local_time_step_max_ratio;
            else out << "off";
        }
        if (save_spread || active_cycle())
            steady_detail::save(out,steady_detail::reconstruction_key(run_,op_.first_order_start),active_cycle(),spread);
        return out.str();
    }

    // Восстанавливает сохранённые настройки адаптации CFL и стабилизации.
    void resume(const std::string& data) {
        if (data.empty()) return; // Старый снимок содержит только газодинамические поля.
        std::istringstream in(data);
        in.imbue(std::locale::classic());
        std::string mode;
        double value;
        Id count;
        in >> mode;
        const bool ready = mode == "ready";
        if (ready) {
            in >> runtime_settings_;
            if (runtime_settings_) {
                auto& limits = run_.stabilization;
                in >> run_.upw_coeff >> run_.mp6_hybrid >> limits.minimum >> limits.maximum >> limits.factor >> limits.interval;
                world_.local([&] { op_.set_flux_weights(run_.upw_coeff, run_.mp6_hybrid); });
            }
            in >> mode;
        }
        if (!(in >> value >> count) || mode != run_.stabilization.mode)
            throw std::runtime_error("Incompatible checkpoint stabilization mode");
        const double previous_cfl = courant();
        courant_.configure(run_.stabilization, value, count);
        op_.set_courant(previous_cfl, value, run_.uses_implicit_time());
        for (auto* group : {&master_low_, &report_failed_}) {
            if (!(in >> count)) throw std::runtime_error("Invalid checkpoint cell count");
            for (Id i = 0, node; i < count; ++i) {
                if (!(in >> node)) throw std::runtime_error("Invalid checkpoint cell ID");
                group->insert(node);
            }
        }
        std::string key, local, ratio;
        while (in >> key) {
            if (key == "local_time_step" && (in >> local >> ratio)) {
                if (run_.steady()) set_steady_steps(settings_detail::parse_local_time_step(local, key),
                    settings_detail::parse_local_step_ratio(ratio, "checkpoint local_time_step_max_ratio"));
            } else if (!steady_detail::resume(in,key,steady_detail::reconstruction_key(run_,op_.first_order_start),
                                                active_cycle(),op_.step_spread()))
                throw std::runtime_error("Invalid checkpoint local time step settings");
        }
        have_marks_ = !master_low_.empty();
        if (have_marks_) {
            marks_.assign(op_.state_nodes() * op_.mark_stride(), 0.);
            const Id width = op_.mark_stride();
            for (Id node : op_.owned)
                if (master_low_.count(op_.global_node(node))) marks_[width*node] = 1.;
            op_.set_low_order(marks_);
        }
        if (world_.rank) { master_low_.clear(); report_failed_.clear(); }
        if (!ready) accepted(); // В прежнем формате повышение CFL выполнялось после записи.
    }

    // Количество контрольных объёмов с первым порядком для вывода на процессе 0.
    Id first_order_cells() const {
        return (op_.first_order_start || run_.reconstruction.scheme == ReconstructionScheme::FirstOrder) ? total_cells_ : master_low_.size();
    }

    // Проверяет собственные строки после явной стадии или коррекции Ньютона.
    // Отказ одного ранга отменяет пробу у всех. true разрешает повторно
    // использовать уже декодированный газ оператора при сборке потоков.
    bool validate_stage(const std::vector<double>& field) {
        std::vector<Id> failed;
        bool cached=false;
        world_.local([&] { cached=op_.failed_nodes(field,failed,run_.uses_implicit_time()); });
        RejectedGasState::check(world_,failed);
        return cached;
    }

private:
    // Состояние узла и граничный поток отклоняют шаг одинаково. К моменту
    // записи меток все ранги уже знают, что попытка завершилась отказом.
    void record_failed_nodes(std::vector<Id>& failed, Id total) {
        failed_count_ = total;
        const Id width = op_.mark_stride();
        world_.local([&] {
            for (Id& node : failed) {
                if (run_.stabilization.local_order()) {
                    if (marks_.empty()) marks_.resize(op_.state_nodes() * op_.mark_stride());
                    marks_[node * width] = 1.;
                }
                node = op_.global_node(node);
            }
        });
        // Владельцы передают только глобальные номера отказавших узлов.
        // По ним master знает и число, и состав проблемных объёмов всей сетки.
        std::ostringstream ids;
        for (Id node : failed) ids << node << ' ';
        const auto records = world_.gather_text(ids.str());
        if (!world_.rank) {
            for (const auto& record : records) {
                std::istringstream in(record);
                Id node;
                while (in >> node) {
                    if (run_.report_every) report_failed_.insert(node);
                    if (run_.stabilization.local_order()) master_low_.insert(node);
                }
            }
        }
        if (run_.stabilization.local_order() && marks_.empty()) marks_.resize(op_.state_nodes() * op_.mark_stride());
    }
};
}
