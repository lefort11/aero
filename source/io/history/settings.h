#pragma once
#include "../output_settings.h"
#include "../diagnostic_fields.h"

namespace aero {
namespace rotation { class HistoryAngles; class Revolutions; }
namespace history {
// Индексы после штатных полей не попадают в бинарный формат снимков.
enum Column : unsigned {
    Courant = diagnostic::ColumnCount, Dt, DtMin, DtMax, LocalCourant, LocalDt,
    Cx, Cy, Cz, Cxa, Cya, Cza,
    Thrust, // Проекция силы газа на положительное направление оси блока, в единицах силы задачи.
    Torque, // Момент относительно оси вращения, в единицах силы, умноженной на длину.
    Fx, Fy, Fz, // Сила в общих неподвижных осях, в единицах силы задачи.
    Mx, My, Mz, // Момент относительно центра блока, в единицах силы на длину плеча.
    Power, // Мощность на валах выбранных блоков, работа за единицу времени.
    RotorThrust, // CT по площади диска и скорости конца лопасти.
    RotorTorque, // CQ привода с учётом направления вращения.
    RotorPower, // CP_rotor по положительной величине скорости конца лопасти.
    Azimuth, // Положение блока в градусах в пределах оборота.
    Revolutions, // Число оборотов с дробной частью от начала движения.
    RelativeAzimuth, // Положение относительно другого блока, градусы.
    InterfaceArea, // Длина стыка в 2D или площадь в 3D, единицы сетки.
    CoverageError, // Наибольшая ошибка покрытия одной части стыка в тех же единицах.
    MomentError, // Штатный абсолютный дефект интеграла нормали и первого момента.
    MassImbalance, // Дисбаланс массового расхода, масса за единицу времени.
    MomentumImbalance, // Наибольший дисбаланс компоненты потока импульса, единицы силы.
    EnergyImbalance, // Дисбаланс потока энергии, единицы мощности.
    FluxImbalance, // Максимум по компонентам газового потока, как в журнале.
    RaysUsed, // Число выборов сквозной пары строк за шаг.
    RaysFallback, // Число возвратов к локальной паре строк за шаг.
    FallbackFraction, // Доля возвратов среди выборов пары строк, от 0 до 1.
    Evaluations, // Число вычислений потоков за принятую попытку.
    End
};

// Дополнительные параметры одной секции history.txt.
struct Settings {
    std::string points;             // Путь к списку неподвижных датчиков.
    std::vector<std::string> walls; // Метки стенок для суммарной силы перед проекцией и нормировкой.
    std::string relative_to;       // Имя второго блока для relative_azimuth.
#ifdef AERO_HAS_ROTATION
    std::shared_ptr<rotation::Revolutions> turns; // Период и накопители для одной секции нагрузок.
    std::shared_ptr<const rotation::HistoryAngles> angles; // Закон положения, общий для копий секции.
#endif
    unsigned interface_id=0;      // Номер interfaceN из rotation.txt, ноль для прочих таблиц.
    double area = 0.;               // Опорная площадь или длина для плоского расчёта.
    double rotor_radius=0.;        // Радиус одного винта в единицах сетки, ноль без CT, CQ и CP_rotor.
    std::uint64_t buffer = 1024;    // Число строк до принудительной записи.
    // Проверяет, нужен ли интеграл по твёрдой стенке.
    bool forces() const { return !walls.empty(); }
    // Определяет режим выборки на каждом принятом слое, включая начальное поле.
    bool per_revolution() const {
#ifdef AERO_HAS_ROTATION
        return bool(turns);
#else
        return false;
#endif
    }
};

// Возвращает код дополнительного столбца, для неизвестного имени возвращает End.
unsigned column(const std::string& name);
// Проверяет применимость переменной к выбранному типу истории.
bool supports(const Settings& settings, const std::string& name, bool field);
// Разбирает параметры, специфичные для таблиц. Общие параметры читает output_settings.
bool entry(Settings& settings, const std::string& key, const std::string& value, const std::string& where);
// Определяет по списку столбцов, нужна ли проекция силы на ось вращения.
bool requests_thrust(const std::vector<std::string>& variables);
// Проверяет запрос азимута, оборотов или разности фаз в списке variables.
bool requests_angles(const std::vector<std::string>& variables);
// Определяет по списку столбцов, требуется ли осевой момент для torque или power.
bool requests_torque(const std::vector<std::string>& variables);
// Проверяет запрос декартовых компонент силы или момента в неподвижных осях.
bool requests_force_vector(const std::vector<std::string>& variables);
// Для векторного момента нужен первый момент каждой площадки ещё при сборке сетки.
bool requests_moment_vector(const std::vector<std::string>& variables);
// Возвращает true, если среди столбцов есть хотя бы один коэффициент силы.
bool needs_coefficients(const std::vector<std::string>& variables);
// Проверяет совместимость источников данных и нормировки с запрошенными столбцами.
// В сообщение об ошибке добавляет имя секции prefix.
void validate(const Settings& settings, const std::vector<std::string>& variables, const std::string& prefix);
}
}
