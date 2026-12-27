#pragma once
#include "../mesh/coordinate.h"
#include "../io/block_path.h"
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace aero {
namespace sponge {
// Параметры одного слоя в физических координатах исходной сетки.
struct Layer {
    // Форма входной поверхности слоя.
    enum class Shape {
        Flat,     // Плоскость с заданной нормалью.
        Cylinder, // Круговой цилиндр с произвольной осью.
        Axicone   // Круговой конус, угол образующей отсчитывается от оси.
    };
    Shape shape = Shape::Flat;         // Выбранная геометрия входа.
    Coordinate origin{};               // Начало отсчёта плоскости или точка на оси вращения.
    Coordinate axis{};                 // Нормаль плоскости или направление оси вращения.
    double start = 0.;                 // Координата плоскости или радиус входа в сечении origin.
    double thickness = 0.;             // Расстояние от входа до выхода в выбранном направлении.
    bool reverse = false;              // Идти против нормали плоскости или к оси вращения.
    double angle_deg = 0.;             // Угол образующей, положительный при росте радиуса вдоль оси.
    bool radial = false;               // Измерять глубину по радиусу, иначе по нормали к образующей.
    double sound = 0.;                 // Скорость звука a в единицах расчёта.
    double velocity = 0.;              // Проекция скорости потока по направлению в слой.
    double epsilon = 0.;               // Отношение амплитуд на выходе и входе.
    double degree = 3.;                // Показатель d степенного профиля, как на рис. 2 статьи.
};

// Геометрию, тригонометрию и нормировку готовим один раз при чтении постановки.
class Profile {
public:
    // Проверяет исходные данные и вычисляет коэффициент A из §5.2, DOI 10.1134/S2070048223010088.
    explicit Profile(const Layer& layer) : origin_(layer.origin), start_(layer.start),
            thickness_(layer.thickness), degree_(layer.degree), flat_(layer.shape == Layer::Shape::Flat) {
        const double length = coordinate_length(layer.axis);
        if (!(length > 0. && std::isfinite(length)))
            throw std::invalid_argument("axis must be a nonzero finite vector");
        for (unsigned i = 0; i < 3; ++i) axis_[i] = layer.axis[i] / length;
        if (!(thickness_ > 0. && std::isfinite(thickness_)))
            throw std::invalid_argument("thickness must be positive");
        if (!flat_ && start_ < 0.)
            throw std::invalid_argument("start radius must be nonnegative");
        if (!(std::abs(layer.angle_deg) < 90.))
            throw std::invalid_argument("angle_deg must be between -90 and 90");
        if (!(layer.epsilon > 0. && layer.epsilon < 1.))
            throw std::invalid_argument("epsilon must be in (0,1)");
        if (!(degree_ > 0. && std::isfinite(degree_)))
            throw std::invalid_argument("d must be positive");
        const double speed = layer.sound + layer.velocity;
        if (!(layer.sound > 0. && speed > 0.))
            throw std::invalid_argument("a and a + v must be positive");
        amplitude_ = -std::log(layer.epsilon) * (degree_ + 1.) * speed / thickness_;
        if (!(amplitude_ > 0. && std::isfinite(amplitude_)))
            throw std::invalid_argument("invalid sponge rate A");

        const double sign = layer.reverse ? -1. : 1.;
        const double angle = layer.angle_deg * (std::acos(-1.) / 180.);
        radial_scale_ = sign * (layer.radial ? 1. : std::cos(angle));
        axial_scale_ = sign * (flat_ ? 1. : -(layer.radial ? std::tan(angle) : std::sin(angle)));
        start_ *= flat_ ? sign : radial_scale_;
        end_ = start_ + thickness_;
        if (!(end_ > start_ && std::isfinite(end_)))
            throw std::invalid_argument("layer endpoints cannot be distinguished at this scale");
    }

    // Координата x возрастает вдоль гашения. Для цилиндра угол равен нулю.
    // В режиме normal проецируем r - h*tan(angle) на нормаль к образующей.
    AERO_HOST_DEVICE double coordinate(const Coordinate& point) const {
        const auto offset = point - origin_;
        const double h = dot3(offset, axis_);
        if (flat_) return axial_scale_ * h;
        const double r = coordinate_length(cross3(offset, axis_));
        return radial_scale_ * r + axial_scale_ * h;
    }

    // Вне отрезка [x1,x2] профиль не продолжаем. Вход при d > 0 даёт нулевой вклад.
    double rate(const Coordinate& point) const {
        const double x = coordinate(point);
        if (!std::isfinite(x)) throw std::domain_error("sponge: nonfinite coordinate");
        return value(x);
    }

    // Вычисляет вклад по готовой координате x в единицах длины.
    // Данные профиля проверены при чтении, формула общая для CPU и GPU.
    AERO_HOST_DEVICE double value(double x) const {
        if (x <= start_ || x > end_) return 0.;
        // Сравниваем непосредственно с x2. Например, 0.7 + 0.3 даёт 1,
        // но проверка 1 - 0.7 > 0.3 потеряла бы всю крайнюю линию сетки.
        if (x == end_) return amplitude_;
        return amplitude_ * ::pow((x - start_) / thickness_, degree_);
    }

    // Проверка нужна и неподвижному сектору, включая сборку без rotation.
    // Возвращает true, если при вращении вокруг прямой (center,axis)
    // координата слоя постоянна. Параллельной плоскости достаточно
    // нормали вдоль оси, у круглых слоёв должна совпасть и сама прямая.
    bool invariant(Coordinate center,Coordinate axis) const {
        return coordinate_length(cross3(axis_,axis))==0. &&
               (flat_ || coordinate_length(cross3(origin_-center,axis))==0.);
    }

private:
    Coordinate origin_;   // Общая точка отсчёта для проекций.
    Coordinate axis_;     // Единичное направление оси или нормали.
    double start_;         // Координата x1 входной поверхности вдоль направления гашения.
    double end_;           // Координата x2 выходной поверхности в том же направлении.
    double thickness_;     // Длина пути волны в слое.
    double degree_;        // Степень нормированной координаты s.
    bool flat_;            // Для плоскости достаточно одной проекции.
    double radial_scale_;  // Множитель радиального смещения с учётом направления.
    double axial_scale_;   // Множитель осевого смещения с учётом угла.
    double amplitude_;     // Максимальная скорость релаксации A в обратных единицах времени.
};

// Все слои одной постановки стремятся к одному и тому же стационарному решению.
struct Settings {
    std::vector<Profile> profiles; // Пустой список отключает подготовку и применение слоя.
#ifdef AERO_HAS_ROTATION
    std::string block;            // Имя выбранной шайбы. Пустое имя включает все блоки.

    // Проверяет, участвует ли блок name в подготовке общего слоя.
    bool includes(const std::string& name) const {return block.empty() || block==name;}

    // Возвращает путь к глобальному снимку конкретной сетки, заменяя
    // маркер {block} именем шайбы. Обычный путь остаётся без изменений.
    std::string block_path(const std::string& name) const {
        return block_field_path(path,name);
    }
#endif
    std::string path;             // Путь к снимку. Пустая строка означает исходное поле решателя.
    std::string field;            // Имя составного поля. При пропуске читаем скаляры rho, ux, …, p.

    // Последовательное гашение к одному эталону перемножает экспоненты.
    // В пересечении складываем их показатели один раз до начала расчёта.
    double rate(const Coordinate& point) const {
        double total = 0.;
        for (const auto& profile : profiles) total += profile.rate(point);
        if (!std::isfinite(total)) throw std::overflow_error("sponge: nonfinite total rate");
        return total;
    }
};
}
}
