#ifndef AERO_IO_SETTINGS_H
#define AERO_IO_SETTINGS_H
#include "output_settings.h"
#include "freestream.h"
#include "../timestep/local_step_mode.h"
#include "../parallel/modules.h"
#ifdef AERO_HAS_SPONGE
#include "../sponge/settings.h"
#endif
#ifdef AERO_HAS_VISCOSITY
#include "../viscosity/settings.h"
#endif
#ifdef AERO_HAS_TURBULENCE
#include "../turbulence/sa.h"
#endif
#include "../timestep/stabilization.h"
#include "../implicit/bdf1_step.h"
#include "../eulersolver/linear_euler.h"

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

// Названия схем проверяются при чтении настроек независимо от подключённых модулей солвера.
struct RunSettings {
    mutable std::vector<std::string> input_warnings; // Диагностика пополняется при чтении файлов, зависящих от размерности сетки.
    // Фон для вычислений линеаризованных уравнений.
    LinearBackground background;
#ifdef AERO_HAS_SPONGE
    sponge::Settings sponge; // Профили поглощения и источник опорного решения.
#endif
#ifdef AERO_HAS_TURBULENCE
    // Настройки модели турбулентности данного запуска.
    turbulence::Settings turbulence;
    std::string turbulence_zone; // Неподвижная зона LES/DDES. Пустая строка сохраняет всю область.
#endif
#ifdef AERO_HAS_VISCOSITY
    ViscositySettings viscosity; // Настройки переноса из main.txt и gas.txt.
#endif
    unsigned background_velocities = 0; // Число заданных компонент, проверяем по размерности сетки.
    RunDirectories directories; // Режим запуска и каталоги из командной строки.
    // Разрешённые пути к сетке и файлам исходных условий.
    std::string mesh_path, initial_path,
        boundary_path;                    // Разрешённые пути к сетке, начальному полю и границам.
    std::string reconstruction;           // Схема построения следов слева и справа от грани.
    std::string reconstruction_variables; // В каких переменных восстанавливаются следы.
    std::string time_scheme;              // Эйлер, SSPRK3, BDF1, BDF2 или выход на стационар.
    implicit::NewtonSettings implicit_settings; // Допуски и предел итераций из implicit.txt для неявных схем.
    bool steady_absolute = false;         // Сравнивать норму напрямую или относительно начального поля.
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
    // Проверяет, требует ли выбранный режим неявного временного интегратора.
    bool uses_implicit_time() const { return steady() || time_scheme == "bdf1" || time_scheme == "bdf2"; }
    std::string euler_solver;             // Численный поток Roe или LF.
    // Способ построения геометрического шаблона.
    std::string stencil_geometry = "straight";
    // Предельный угол отклонения при выборе продолжения шаблона, в градусах.
    double stencil_max_angle = 36.;
    bool mpweno_ad_corr; // Антидиссипативная поправка к весам MPWENO5 из scheme.txt.
    double mp6_hybrid; // Вес связанной центральной коррекции двух следов.
    double entropy_fix = 0.; // Ширина сглаживания акустических скоростей Роу в долях скорости звука.
    double upw_coeff; // Доля диссипации LF/Roe и доля EBR при смешивании с центральной реконструкцией.
    Stabilization stabilization; // Управление откатом шага и локальным порядком.
    double cfl;                           // Число Куранта для шага по времени.
    bool cell_height_cfl = true;          // Шаг по высоте ячейки; false включает сумму по площадкам.
#ifdef AERO_HAS_TURBULENCE
    bool cfl_gas_only = false;            // Выбирать общий и локальный шаг только по уравнениям газа.
#endif
    std::uint64_t control_every = 16; // Интервал проверки control.txt в принятых шагах. Ноль отключает управление.
    double t_fo = 0.; // До этого времени (псевдовремени для steady) весь расчёт идёт с первым порядком по пространству.
    std::uint64_t steps_fo = 0; // Число принятых шагов с первым порядком с начала расчёта.
    // Определяет действие начального периода первого порядка.
    bool first_order_start(double time, std::uint64_t accepted_steps) const {
        return reconstruction != "first_order" && (time < t_fo || accepted_steps < steps_fo);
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
