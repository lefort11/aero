#ifndef AERO_IO_SETTINGS_H
#define AERO_IO_SETTINGS_H
#include "output_settings.h"
#include "freestream.h"
#include "../reconstruction/scheme.h"
#include "../timestep/local_step_mode.h"
#ifdef AERO_HAS_ROTATION
#include "../rotation/angle_step.h"
#endif
#include "../sponge/settings.h"
#include "../viscosity/settings.h"
#include "../turbulence/sa.h"
#include "../timestep/stabilization.h"
#include "../implicit/bdf1_step.h"
#include "../riemannsolver/linear_euler.h"

#include <map>
#include <string>
#include <cstdint>
#include <vector>

namespace aero {
// Каталоги постановки и результатов с переопределениями настроек командной строки.
struct RunDirectories {
    std::string input, output;  // Каталоги постановки и результатов запуска.
    // Параметры командной строки по именам ключей.
    using Parameters = std::map<std::string, std::string>;
    std::map<std::string, Parameters> overrides; // Значения по имени файла и ключу для этого запуска.
    bool interactive;           // Разрешить паузу для редактирования граничных условий.
    bool geometry_only = false; // Записать геометрию контрольных объёмов.
    bool recover = false;       // Возобновить расчёт с контрольной точки.
    int recovery_slot = -1;     // Без номера выбираем новейший пригодный слот.
    // Сохраняет каталоги входа и выхода и режим интерактивной подготовки.
    RunDirectories(std::string in = "", std::string out = "", bool edit = false)
        : input(in), output(out), interactive(edit) {}
};

// Источник точных значений для узловых норм ошибки.
enum class ExactSolution { Off, Formula, Fields };

#ifdef AERO_HAS_PETROVGALERKIN
// Разностная формула газового Jv и способ выбора возмущения в PG.
enum class PgJv : unsigned char { Central, Yildirim, AdaptiveCentral, AdaptiveForward };

// Варианты поправки PG. Оба режима компенсации проверяют энергию старших мод.
enum class PgMultigridCorrection : unsigned char {
    Means,  // V-цикл корректирует только средние.
    Common, // Один множитель у поправки средних и отклика старших мод.
    Split   // Множитель отклика можно уменьшить независимо от средних.
};

// Возвращает написание метода method в implicit.txt и отчёте при запуске.
inline const char* pg_jv_name(PgJv method) {
    switch (method) {
    case PgJv::Central: return "central";
    case PgJv::Yildirim: return "yildirim";
    case PgJv::AdaptiveCentral: return "adaptive_central";
    case PgJv::AdaptiveForward: return "adaptive_forward";
    }
    return "unknown";
}
#endif

// Названия схем проверяются при чтении настроек независимо от подключённых модулей солвера.
struct RunSettings {
    mutable std::vector<std::string> input_warnings; // Диагностика пополняется при чтении файлов, зависящих от размерности сетки.
    // Фон для вычислений линеаризованных уравнений.
    LinearBackground background;
#ifdef AERO_HAS_ROTATION
    rotation::AngleStep rotation_step; // Общий предел физического шага в единицах времени задачи.
    std::vector<rotation::InputBlock> rotation_blocks; // Пустой список оставляет расчёт на неподвижной сетке.
    unsigned check_phases=7; // Число положений стыков для многоблочного --geometry-only.
#endif
    sponge::Settings sponge; // Профили поглощения и источник опорного решения.
    // Настройки модели турбулентности данного запуска.
    turbulence::Settings turbulence;
    std::string turbulence_zone; // Неподвижная зона LES/DDES. Пустая строка сохраняет всю область.
    ViscositySettings viscosity; // Настройки переноса из main.txt и gas.txt.
    unsigned background_velocities = 0; // Число заданных компонент, проверяем по размерности сетки.
    RunDirectories directories; // Режим запуска и каталоги из командной строки.
    // Разрешённые пути к сетке и файлам исходных условий.
    std::string mesh_path, initial_path,
        boundary_path;                    // Разрешённые пути к сетке, начальному полю и границам.
    ReconstructionSettings reconstruction; // Общие параметры восстановления следов на грани.
    // Возвращает признак запроса узлового шаблона. При проверке геометрии
    // скользящих стыков лучи строятся и для PG, где в расчёте работает свой оператор.
    bool needs_stencil() const {
        return reconstruction.scheme != ReconstructionScheme::FirstOrder &&
               (directories.geometry_only || !is_sparse_pg(reconstruction.scheme));
    }
#ifdef AERO_HAS_PETROVGALERKIN
    double pg_delta=0.; // Сдвиг global или верхний предел local в единицах длины. Ноль включает автоподбор.
    std::size_t pg_max_addresses=0; // Предел числа адресов в строке PG. Ноль отключает ограничение.
#endif
    std::string reconstruction_variables; // В каких переменных восстанавливаются следы.
    std::string time_scheme;              // Эйлер, SSPRK3, BDF1, BDF2 или выход на стационар.
    implicit::NewtonSettings implicit_settings; // Допуски и предел итераций из implicit.txt для неявных схем.
    double turkel_min_mach = 0.; // Безразмерный нижний предел β после чтения gas.txt.
    bool steady_absolute = false;         // Сравнивать норму напрямую или относительно начального поля.
    bool turkel = false; // Включить предобусловливание газа по псевдовремени и в потоках.
#ifdef AERO_HAS_PETROVGALERKIN
    bool pg_sipg=false; // Заменить газовую вязкость AES формой SIPG средних и мод.
    bool pg_sa_modal=false; // Хранить рабочую кинематическую вязкость SA в средних и модах PG.
    bool pg_local_delta=false; // Вычислять сдвиги и ограничение шага PG по локальной геометрии рёбер.
    bool pg_delta_directional=false; // В local измерять длину по оси каждой производной.
    bool pg_separate_wall_groups=false; // В local собирать стеночные и внутренние узлы PG в разные группы.
    bool pg_v_cycle=false; // В steady применять V-цикл на средних вместо штатных агрегатов.
    double pg_sipg_jv_cutoff=0.; // Безразмерный порог замораживания Д2 в пробах линейного решателя.
    PgJv pg_jv=PgJv::Central; // Разность и правило выбора длины газовой пробы BiCGSTAB.
    bool pg_mode_lines=false; // В steady применять прогонку LF по жёстким связям групп в BiCGSTAB.
    bool pg_lf_diagonal=false; // Предобусловливать старшие моды газа диагональю LF в BiCGSTAB.
    bool pg_mode_coupled=false; // Вычитать из дефекта мод вклад уже найденных поправок собственных средних группы.
    bool pg_mode_roe=false; // Решать газовый блок Роу на каждой моде с учётом направлений распространения волн.
    PgMultigridCorrection pg_multigrid_correction=PgMultigridCorrection::Means; // Состав и масштаб поправки PG.
    bool pg_edge_time=false; // В steady связывать приращения средних и мод через скачок следа на ребре.
    double pg_stiff_lts_ratio=0.; // Предел отношения шагов мод по сильным рёбрам, 0 отключает.
    double pg_wall_lts_ratio=0.; // Безразмерный предел отношения шагов мод соседних групп стенки и первого слоя. Ноль отключает предел.
    // Возвращает признак вязкого блока Д2 для мод и средних. Геометрия
    // этого блока нужна для модальной SA и для выборочного газового Jv.
    bool pg_sipg_mode_block() const {
        return pg_sipg && uses_implicit_time() && pg_lf_diagonal && !pg_mode_lines && !pg_mode_coupled;
    }
    // Показывает, нужны ли отклик старших мод и проверка его энергии в V-цикле.
    bool pg_compensates_modes() const { return pg_multigrid_correction!=PgMultigridCorrection::Means; }
    // Возвращает имя выбранной поправки для журнала и сообщений об ошибках.
    const char* pg_multigrid_correction_name() const {
        switch (pg_multigrid_correction) {
        case PgMultigridCorrection::Means: return "means";
        case PgMultigridCorrection::Common: return "common";
        case PgMultigridCorrection::Split: return "split";
        }
        return "unknown";
    }
    // Возвращает для журнала запуска имя предобусловливателя мод из implicit.txt.
    // Строка указывает и вид диагонали, и наличие связи со средними.
    const char* pg_mode_preconditioner_name() const {
        if (pg_mode_lines) return "lf_lines";
        if (pg_mode_roe) return pg_mode_coupled ? "roe_coupled" : "roe_diagonal";
        if (pg_lf_diagonal) return pg_mode_coupled ? "lf_coupled" : "lf_diagonal";
        return "none";
    }
    // Возвращает выбор расщепления внутренних строк PG. Поток на физической
    // границе и приближённый якобиан задаются независимо от этой проверки.
    bool pg_characteristic_roe() const {
        return reconstruction_variables=="characteristic" && riemann_solver=="roe";
    }
    // Возвращает признак штатного ограничения полиномов PG на принятом слое
    // и после восстановления. Способ выбора множителя сам ограничитель не включает.
    bool pg_limiter_active() const {
        return is_sparse_pg(reconstruction.scheme) && steady() && !background.active() && stabilization.mode=="low";
    }
#endif
    double local_time_step_max_ratio = 0.; // Предел dt_i/dt_min в steady. Ноль отключает ограничение.
    double local_time_step_neighbor_ratio = 0.; // Допустимое отношение шагов на двух концах одного ребра.
    AdaptiveStepSettings adaptive_step; // Целевые изменения полей и множители узлового псевдошага.
    ResidualLimit local_time_step_residual_limit = ResidualLimit::Off; // Выбор местной проверки невязки и общей адаптации по работе BiCGSTAB.
    std::uint64_t local_time_step_probe_node = ~std::uint64_t(0); // Необязательный глобальный номер узла для отчёта.
    LocalStepMode local_time_step = LocalStepMode::Off; // Свой псевдошаг CFL в каждом узле при установлении.
    double steady_tol = 1.e-6;            // Порог в единицах выбранного критерия.
    unsigned steady_max_steps = 10000;    // Предел числа псевдошагов с начала расчёта, включая восстановленные шаги.
    // Проверяет выбор стационарного режима расчёта.
    bool steady() const { return time_scheme == "steady"; }
    // Возвращает название выбранного способа грубой коррекции для журнала запуска.
    const char* steady_multigrid_name() const {
#ifdef AERO_HAS_PETROVGALERKIN
        if (pg_v_cycle) return "v_cycle";
#endif
        return implicit_settings.steady_multigrid ? "on" : "off";
    }
    // Возвращает настройки для резервирования памяти оператора подобласти.
    // V-цикл PG работает на хосте и не создаёт граф агрегатов на карте.
    // В настройках решателя расписание проб при этом остаётся включённым.
    implicit::NewtonSettings gpu_workspace_settings() const {
        auto settings=implicit_settings;
#ifdef AERO_HAS_PETROVGALERKIN
        if (pg_v_cycle) settings.steady_multigrid=false;
#endif
        return settings;
    }
    // Проверяет, требует ли выбранный режим неявного временного интегратора.
    bool uses_implicit_time() const { return steady() || time_scheme == "bdf1" || time_scheme == "bdf2"; }
    std::string riemann_solver;           // Численный поток Roe или LF.
    double mp6_hybrid; // Вес связанной центральной коррекции двух следов.
    double entropy_fix = 0.; // Ширина сглаживания всех характеристик Роу в долях скорости звука.
    double upw_coeff; // Доля диссипации LF/Roe и доля EBR при смешивании с центральной реконструкцией.
    Stabilization stabilization; // Управление откатом шага и локальным порядком.
    double cfl;                           // Число Куранта для шага по времени.
    bool cell_height_cfl = true;          // Шаг по высоте ячейки; false включает сумму по площадкам.
    bool cfl_gas_only = false;            // Выбирать общий и локальный шаг только по уравнениям газа.
    std::uint64_t control_every = 16; // Интервал проверки control.txt в принятых шагах. Ноль отключает управление.
    double t_fo = 0.; // До этого времени (псевдовремени для steady) весь расчёт идёт с первым порядком по пространству.
    std::uint64_t steps_fo = 0; // Число принятых шагов с первым порядком с начала расчёта.
    // Определяет действие начального периода первого порядка.
    bool first_order_start(double time, std::uint64_t accepted_steps) const {
        return reconstruction.scheme != ReconstructionScheme::FirstOrder && (time < t_fo || accepted_steps < steps_fo);
    }
    double final_time;                    // Физическое время окончания расчёта.
    double mach = 0.; // Опорное число Маха для нормировки расчёта.
    double mach_inf = 0.; // Физическое число Маха внешнего газа, по умолчанию равно mach.
    AmbientGas ambient{1.,0.}; // По умолчанию rho_inf = 1. Отсутствующее давление восстанавливается по mach.
    double reference_phi = 0., reference_theta = 0.; // Направление reference_state из gas.txt, в градусах.
    double gamma;                         // Отношение теплоёмкостей идеального газа.
    // Границы допустимого отношения реконструированной величины к узловой.
    double trace_ratio_min,
        trace_ratio_max;                  // Границы отношения восстановленной плотности и давления к узловым.
    bool use_cuda;                        // Вычислять потоки и стадии на GPU.
    std::vector<int> devices;             // Разрешённые локальные номера GPU.
    int omp_threads;                      // Ноль сохраняет стандартный выбор OpenMP.
    std::size_t zip_queue_frames = 2;     // Вместимость фоновой записи вместе с активным кадром.
    std::size_t zip_queue_mib = 128;      // Максимальный объём данных очереди одного ранга в МиБ.
    std::vector<double> mpi_rank_weights; // Относительная скорость каждого MPI-процесса.
    std::vector<double> mpi_node_memory_mib, mpi_gpu_memory_mib; // Бюджеты памяти узлов и видеокарт в МиБ.
    bool mpi_balance = false;     // Учитывать заданные параметры баланса при распределении листьев.
    ExactSolution exact_solution = ExactSolution::Off; // Формулы или снимок полей из exact.txt.
    bool mpi_timing = false;      // Собирать время операций по процессам.
    bool mpi_detail = false;      // Разделять локальные интервалы MPI и пересылок на каждом ранге.
    bool mpi_cpu_calibration = false; // Явное auto запрашивает измерение скорости и на CPU.
    bool mpi_interface_balance = true; // При планировании учитывать площадки скольжения из .mdec.
    double mpi_memory_factor = 4; // Множитель оценки памяти по данным архива.
    std::uint64_t prophecy_every_step = 0; // Интервал прогноза в принятых шагах; ноль отключает вывод.
    std::uint64_t report_every, recovery_every_steps = 0; // Интервалы отчёта и контрольной точки в шагах.
    std::vector<OutputZone> output_zones; // Какие поля, куда и с какой частотой записывать.
};

// Разбирает каталоги запуска и переопределения параметров командной строки.
RunDirectories parse_run_arguments(int argc, const char* const argv[]);
// Читает main.txt, gas.txt, необязательный output.txt и параметры CUDA из cuda.txt.
// Начальные и граничные условия разбираются после загрузки сетки.
std::vector<std::string> read_exact_formulas(const RunDirectories&, const std::vector<std::string>& names, std::vector<std::string>* warnings = nullptr);
// Читает и согласует настройки постановки, модулей и командной строки.
RunSettings read_run_settings(const RunDirectories& directories);
}
#endif
