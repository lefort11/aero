#pragma once
#include "settings.h"
#include "../../mesh/coordinate.h"
#include <fstream>

namespace aero {
namespace history {
// Один неподвижный датчик в исходной системе координат сетки.
struct Point {
    std::string name; // Уникальная часть имени столбца CSV.
    Coordinate xyz;   // Координаты в единицах длины сетки.
};

// Читает точки из файла path, дополняя отсутствующие оси до трёх нулями.
std::vector<Point> read_points(const std::string& path, unsigned dimension);

// Признак одного общего значения на шаг, независимо от количества датчиков.
inline bool common(unsigned c) { return c>=Courant && c<End && c!=LocalDt && c!=LocalCourant; }

// Параметры принятой попытки до изменения CFL и режима шага из control.txt.
struct Step {
    double cfl;     // Число Куранта, заданное для этой попытки.
    double dt;      // Продвижение расчётного времени, минимум при LTS.
    double maximum; // Наибольший фактический шаг, в тех же единицах.
};

// Индекс величины в строке интегральных нагрузок равен номеру её столбца минус Cx.
using WallValues=std::array<double,RotorPower-Cx+1>;
// Одна строка диагностики стыка. Индекс равен коду столбца минус InterfaceArea.
using InterfaceValues=std::array<double,End-InterfaceArea>;

// Нормировка и скоростные оси для одной группы стенок.
struct Reference {
    double pressure;    // p_inf или ноль, если поле уже содержит пульсацию.
    double divisor=0.;  // Скоростной напор, умноженный на S_ref. Ноль для тяги без коэффициентов.
    Coordinate x,y,z;   // Продольная, подъёмная и боковая оси в базисе решателя.
    const Coordinate* thrust_axis=nullptr; // Единичная ось из неизменных настроек блока, живущих до закрытия истории.

    bool vector_force=false; // Нужны компоненты силы в неподвижных осях.
    bool vector_moment=false; // Нужны компоненты момента относительно центра блока.

    // Вычисляет постоянный базис по скорости набегающего потока и запоминает нормировку.
    void prepare(double rho, double p, Coordinate velocity, double area);
    double rotor_force=0.;  // Знаменатель CT в единицах силы, ноль без коэффициентов винта.
    double rotor_moment=0.; // Знаковый знаменатель CQ для момента газа в единицах момента.
    double rotor_power=0.;  // Знаменатель CP_rotor в единицах мощности.
    // Сохраняет масштабы диска радиуса radius при плотности rho и угловой скорости omega.
    void prepare_rotor(double rho,double radius,double omega);
    // Собирает столбцы по суммарной силе газа, моменту газа и мощности привода всех рангов.
    WallValues loads(Coordinate force, double torque, double drive=0.) const;
};

// Один файл одной секции. Поток открывает только ведущий процесс.
class Table {
    std::ofstream out_;          // Файловый буфер стандартной библиотеки.
    std::string path_;           // Путь для сообщений об ошибках.
    std::vector<unsigned> extra_; // Общие столбцы после значений в точках.
#ifdef AERO_HAS_ROTATION
    std::shared_ptr<rotation::Revolutions> turns_; // Накопитель обычных нагрузок по полным оборотам.
    std::shared_ptr<const rotation::HistoryAngles> angles_; // Закон для общих столбцов, включая датчики.
#endif
    std::uint64_t pending_=0;     // Строки с предыдущего сброса.
    std::uint64_t limit_=0;       // Интервал обязательного сброса в строках.

public:
    // Возвращает признак уже записанного заголовка.
    bool ready() const { return out_.is_open(); }
    // Создаёт таблицу с уже раскрытыми группами полей, не затирая чужой файл.
    void open(const std::string& directory, const OutputZone& zone, const std::vector<Point>& points);
    // Добавляет строку в порядке точек и полей, затем общие параметры и нагрузки.
    // Для стенок передают loads, для стыков joint. Оба указателя нужны только на время вызова.
    void append(std::uint64_t step, double time, const Step& info, const std::vector<double>& values,
                const WallValues* loads=nullptr,const InterfaceValues* joint=nullptr);
    // Завершает запись накопленных строк и проверяет состояние файла.
    void flush();
};
}
}
