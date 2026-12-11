#ifndef AERO_MP6_HYBRID_H
#define AERO_MP6_HYBRID_H
#include "../parallel/fixed_matrix.h"
#include "mpweno5.h"

namespace aero {
namespace mp6 {
enum class MeanLimit { Shared, Transverse };
// Между энтропийной и последней акустической волной стоят поперечные волны.
// В локальных осях грани те же позиции занимают касательные компоненты импульса.
AERO_HOST_DEVICE inline MeanLimit face_mean_limit(unsigned component, unsigned width) {
    return component >= 2 && component + 1 < width ? MeanLimit::Transverse : MeanLimit::Shared;
}

// Ниже этого масштаба шум одной характеристики должен лишь постепенно влиять
// на поправку к остальным компонентам. Порог задан в тех же единицах, что и dS.
constexpr double mean_tolerance = 1.e-8;

// Какую долю среднего сдвига допускает эта характеристика при выборе общего веса ребра.
// Для сдвига крупнее scale берём разрешённую долю. Для меньшего сдвига вычитаем
// только запрещённую часть, отнесённую к scale. Обе формулы совпадают на границе.
AERO_HOST_DEVICE inline double mean_weight(double ds, double low, double high, double scale = mean_tolerance) {
    if (ds == 0. || (ds >= low && ds <= high))
        return 1.;
    const double limit = ds < low ? low : high;
    const double magnitude = ::fabs(ds);
    if (magnitude >= scale)
        return ::fmax(0., ::fmin(1., limit * inverse_value(ds)));

    // Ограничение может уменьшать сдвиг только в сторону нуля.
    const double allowed = ::fmax(0., ::fmin(magnitude, ds > 0. ? limit : -limit));
    return 1. - (magnitude - allowed) / scale;
}
struct LimitedCorrection {
    double left, right;  // Допустимые поправки s+d и s−d до блендинга.
    double keep;         // Доля поправки, разрешённая датчиком этой компоненты.
};

// Для одной гармоники на равномерном шаблоне все три значения
// B_i = u_i² − u_{i−1} u_{i+1} совпадают. Их разброс задаёт датчик J₂.
AERO_HOST_DEVICE inline double shock_indicator(double fl, double l, double c, double r, double fr) {
    double slopes[5] = {fl, l, c, r, fr};
    double scale = 0.;
    for (unsigned i = 0; i < 5; ++i)
        scale = ::fmax(scale, ::fabs(slopes[i]));
    if (scale == 0.) return 0.;
    for (unsigned i = 0; i < 5; ++i)
        slopes[i] /= scale;

    const double left   = slopes[1]*slopes[1] - slopes[0]*slopes[2];
    const double center = slopes[2]*slopes[2] - slopes[1]*slopes[3];
    const double right  = slopes[3]*slopes[3] - slopes[2]*slopes[4];
    const double low = ::fmin(left, ::fmin(center, right));
    const double high = ::fmax(left, ::fmax(center, right));
    return ::fmin(1., high - low);
}

// Разности соседних наклонов оценивают кривизну на четырёх участках шаблона.
// Постоянная кривизна даёт 1. Смена знака или изолированный скачок дают 0.
AERO_HOST_DEVICE inline double curvature_agreement(double fl, double l, double c, double r, double fr) {
    const double outer_left = l - fl, inner_left = c - l;
    const double inner_right = r - c, outer_right = fr - r;
    const double low = ::fmin(::fmin(outer_left, inner_left), ::fmin(inner_right, outer_right));
    const double high = ::fmax(::fmax(outer_left, inner_left), ::fmax(inner_right, outer_right));
    if (low == high) return 1.;
    if (low <= 0. && high >= 0.) return 0.;
    const double ratio = low > 0. ? low/high : high/low;
    // Порог 4 соответствует обнулению ограниченной кривизны в mp5::curvature.
    return ::fmax(0., (4.*ratio - 1.)/3.);
}

// В реконструкции MP6 все компоненты имеют один коэффициент связи мод.
// Константа принадлежит типу и не занимает место в локальном массиве волн.
struct Mp6Modes {
    static constexpr double coupling = 2.; // Коэффициент при разностной поправке в обеих связанных модах.
};

// Для отдельного расчёта ограничителя можно задать свой коэффициент связи.
struct VariableModes {
    double coupling; // Значение, переданное при подготовке данной пары интервалов.
};

// Первый проход сохраняет допустимые интервалы двух связанных мод. Второй
// ограничивает поправки с общим для ребра весом. Тип Modes задаёт способ хранения коэффициента.
template<class Modes>
struct WaveCorrection : Modes {
    double ds, dd;       // Требуемые поправки к среднему и полуразности приращений.
    double active;       // Средняя активность сторон: непрерывная в MP5, 0, 1/2 или 1 в MPWENO5.
    double smin, smax;   // Допустимое пересечение для среднего с учётом обеих сторон.
    double min1, max1;   // Границы для s + C*d.
    double min2, max2;   // Границы для s - C*d.

    // Наибольший положительный сдвиг среднего, совместимый с ограничениями
    // на s+C*d и s−C*d. Для нижней границы меняем знаки обеих границ и разности.
    AERO_HOST_DEVICE double upper_mean(double first, double second, double difference) const {
        if (difference == 0.)
            return ::fmin(first, second);
        return ::fmin(.5*(first+second), ::fmin(first - this->coupling*::fmin(0., difference),
                                                second + this->coupling*::fmax(0., difference)));
    }

    // Обе стороны передают интервалы, уже содержащие принятые приращения.
    AERO_HOST_DEVICE double prepare(double left, double right, double raw_l, double raw_r, double skip_l,
                                    double skip_r, double center, double h, mp5::Bounds l, mp5::Bounds r) {
        active = 1 - .5 * (skip_l + skip_r);
        ds = h * (1 + (1 - h) * active) * (center - .5 * (left + right));
        dd = .5 * h * active * ((raw_l - left) - (raw_r - right));
        const double lm = left - l.low, lp = l.high - left, rm = right - r.low, rp = r.high - right;
        // s+C*d = a*(s+d) - b*(s-d). Для второй моды стороны меняются местами.
        const double a = .5*(1. + this->coupling), b = .5*(this->coupling - 1.);
        min1 = -(a * lm + b * rp);
        max1 = a * lp + b * rm;
        min2 = -(a * rm + b * lp);
        max2 = a * rp + b * lm;
        // Нулевая поправка допустима. Достаточно проверить границу в направлении ds.
        const bool negative = ds < 0.;
        const double bound = negative ? upper_mean(-min1, -min2, -dd) : upper_mean(max1, max2, dd);
        const double allowed = ::fmin(::fabs(ds), bound);
        smin = negative ? -allowed : 0.;
        smax = negative ? 0. : allowed;
        return mean_weight(ds, smin, smax);
    }

    // Средний сдвиг s уже выбран. Пересекаем ограничения для s+C*d и s−C*d
    // с отрезком между нулём и целью dd. Ближайшая к dd точка даёт разностную поправку.
    KOKKOS_FORCEINLINE_FUNCTION double limited_difference(double s) const {
        const double dlo = ::fmax(::fmin(0., dd), ::fmax(min1 - s, s - max2) / this->coupling);
        const double dhi = ::fmin(::fmax(0., dd), ::fmin(max1 - s, s - min2) / this->coupling);
        return ::fmax(dlo, ::fmin(dhi, dd));
    }

    // Возвращает допустимые поправки к двум следам и вес после учёта гладкости.
    AERO_HOST_DEVICE LimitedCorrection limited(MeanLimit limit, double weight, double smoothness = 0.) const {
        const bool independent = limit == MeanLimit::Transverse;
        const double proposed = independent ? ds : weight * ds;
        // Малый сдвиг слабо влияет на соседние компоненты. Для него самого
        // обязательно местное ограничение, прежде чем выберем разностную поправку.
        const double s = ::fmax(smin, ::fmin(smax, proposed));
        if (dd == 0 && ds == s && s >= smin && s <= smax)
            return {s, s, 1.};
        // При выбранном s обе границы дают разрешённый интервал для d. Берём ближайшее к цели dd.
        const double d = limited_difference(s);
        const double delta = ds * ds + dd * dd;
        // При существенном ограничении уменьшаем вклад гибрида в пользу исходного значения на грани.
        double keep = 1;
        if (delta >= 1.e-16 && active < 1) {
            const double es = ds - s, ed = dd - d;
            const double error = es * es + (1. - smoothness) * ed * ed;
            keep -= (1 - active) * ::fmin(1., error * inverse_value(delta));
        }
        return {s + d, s - d, keep};
    }
};

// Самостоятельный вызов хранит переданный коэффициент до применения ограничений.
struct Correction : WaveCorrection<VariableModes> {
    // Выбирает коэффициент для этой волны и подготавливает интервалы общей функцией MP6.
    AERO_HOST_DEVICE double prepare(double left, double right, double raw_l, double raw_r, double skip_l,
                                    double skip_r, double center, double h, mp5::Bounds l, mp5::Bounds r,
                                    double mode_factor = Mp6Modes::coupling) {
        coupling = mode_factor;
        return WaveCorrection<VariableModes>::prepare(left,right,raw_l,raw_r,skip_l,skip_r,center,h,l,r);
    }
};

// Одна компонента в локальных осях или в базисе Роу. Вычисляем оба ограничения до выбора общего веса по компонентам.
template <bool weno, bool anchored, class Limits>
KOKKOS_FORCEINLINE_FUNCTION double prepare_wave(double fl, double l, double c, double r, double fr,
                                                        Mp5Settings settings, double h, Limits &correction,
                                                        double &left, double &right) {
    mp5::PairData data;
    if (weno) {
        mpweno5::pair<true,anchored>(fl,l,c,r,fr,settings.alpha,settings.correction,left,right,&data);
    } else {
        double limited_l, limited_r;
        mp5::pair<true>(fl,l,c,r,fr,settings.alpha,limited_l,limited_r,&data);
        if (!anchored) {
            left = limited_l;
            right = limited_r;
        }
    }
    // Гибрид включает принятый базовый след каждой стороны в её интервал,
    // в том числе при частичном ограничении и после поворота локального базиса.
    data.left.bounds.include(left);
    data.right.bounds.include(right);
    return correction.prepare(left,right,data.left.raw,data.right.raw,data.left.skip_weight,data.right.skip_weight,
                              c,h,data.left.bounds,data.right.bounds);
}

// Каждая строка хранит разности всех компонент. Порядок строк — центральная,
// ближняя слева, ближняя справа, дальняя слева, дальняя справа. Сначала собираем
// минимальный MP-вес по всем компонентам, затем применяем его к каждой по её назначению.
// Обычно left и right получают полные приращения. При anchored=true они уже
// содержат исходные приращения в осях грани и на выходе получают только поправки.
template <bool weno, bool anchored = false, unsigned rows, unsigned capacity, unsigned fixed_dimension = 0>
AERO_HOST_DEVICE inline void reconstruct(const FixedMatrix<double,rows,capacity>& slopes, unsigned components, Mp5Settings settings,
                                         double h, double *left, double *right) {
    const unsigned width = fixed_dimension ? fixed_dimension + 2 : components;
    WaveCorrection<Mp6Modes> corrections[capacity];
    double weight = 1;
    double shared_scale = mean_tolerance;
    for (unsigned k = 0; k < width; ++k) {
        const double c = slopes(0, k), l = slopes(1, k), r = slopes(2, k), fl = slopes(3, k), fr = slopes(4, k);
        const double t = prepare_wave<weno, anchored>(fl, l, c, r, fr, settings, h, corrections[k],
                                                      left[k], right[k]);
        if (width > 1) {
            // Наибольший сдвиг среди получателей общего веса задаёт масштаб.
            if (face_mean_limit(k, width) == MeanLimit::Shared)
                shared_scale = ::fmax(shared_scale, ::fabs(corrections[k].ds));
        } else {
            weight = ::fmin(weight, t);
        }
        // Исходное приращение уже выражено в осях грани. Возвращаем только
        // добавку: вызывающий код повернёт её обратно и прибавит к исходному приращению.
        if (anchored)
            left[k] = right[k] = 0.;
    }
    if (width > 1) {
        // Если маленькой компоненте запрещён сдвиг величины e, она уменьшит
        // общий сдвиг на другой компоненте не более чем на e. Её собственный
        // допустимый интервал выдерживаем при выборе s, в том числе на поперечных скоростях.
        for (unsigned k = 0; k < width; ++k) {
            const auto& q = corrections[k];
            weight = ::fmin(weight, mean_weight(q.ds, q.smin, q.smax, shared_scale));
        }
    }
    for (unsigned k = 0; k < width; ++k) {
        const auto& q = corrections[k];
        double smoothness = 0.;
        if (!anchored && width > 1 && q.active == .5 && q.dd != 0.)
            smoothness = curvature_agreement(slopes(3,k),slopes(1,k),slopes(0,k),slopes(2,k),slopes(4,k));
        const MeanLimit limit = face_mean_limit(k, width);
        const LimitedCorrection change = q.limited(limit, weight, smoothness);
        double keep = change.keep;
        if (!anchored && width > 1 && limit == MeanLimit::Shared)
            keep *= 1. - shock_indicator(slopes(3,k), slopes(1,k), slopes(0,k), slopes(2,k), slopes(4,k));
        left[k] += keep * change.left;
        right[k] += keep * change.right;
    }
}
} // namespace mp6
} // namespace aero
#endif
