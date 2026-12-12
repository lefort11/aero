#pragma once
#include "options.h"
#include "../../cv/cv.h"
#include <cmath>
#include <stdexcept>

namespace aero {
namespace sem {
// Плавное включение от нуля до единицы с нулевыми производными на концах.
inline double smooth(double fraction) {
    return fraction*fraction*(3.-2.*fraction);
}

// Преобразует координаты сетки в вектор для проекции на базис импульса.
inline CvVector vector(const Coordinate& point) {
    return {point[0],point[1],point[2]};
}

// Координаты центра относительно поперечной решётки и два направления скорости.
// Только этот адаптер зависит от формы сечения. Ядро видит одну и ту же решётку.
struct SectionPoint {
    CvVector first;      // Первое поперечное направление в мировых осях.
    CvVector second;     // Второе направление, дополняющее правую тройку.
    double row;          // Координата по первому направлению в шагах решётки.
    double column;       // Координата по второму направлению в шагах решётки.
    double amplitude;    // Множитель пространственной огибающей.

    // Для произвольной формы плоского патча достаточно двух проекций.
    // У замкнутого сечения вторая координата периодическая, направление меняется с азимутом.
    bool project(const Options& p, const Coordinate& axis, const Coordinate& offset, double radius) {
        const bool cylindrical = p.geometry==Geometry::Cylindrical;
        const double s = cylindrical ? radius : dot3(offset,p.transverse);
        amplitude = 1.;
        if (p.windowed) {
            const auto& w = p.window;
            if (s<=w[0] || s>=w[2]) return false;
            amplitude = smooth(s<w[1] ? (s-w[0])/(w[1]-w[0]) : (w[2]-s)/(w[2]-w[1]));
        }
        row = s/p.length[1];
        first = vector(p.transverse);
        second = vector(axis).cross(first);
        if (cylindrical) {
            // Радиус ноль исключён окном. Ветви atan2 стыкуются при замыкании индекса.
            const auto local = vector(offset*(1./radius));
            const double angle = std::atan2(local.dot(second),local.dot(first));
            column = (angle<0. ? angle+circumference : angle)*p.period/circumference;
            first = local;
            second = vector(axis).cross(first);
        } else {
            column = vector(offset).dot(second)/p.length[2];
        }
        if (!(std::abs(row)<2147483647. && std::abs(column)<2147483647.))
            throw std::invalid_argument("SEM: transverse grid coordinate outside the int32 range");
        return true;
    }
};
}
}
