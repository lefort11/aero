#ifndef AERO_MP6_HYBRID_H
#define AERO_MP6_HYBRID_H
#include "../parallel/fixed_matrix.h"
#include "mpweno5.h"

namespace aero {
namespace mp6 {
enum class MeanLimit { Shared, Transverse };
// Все характеристики Роу получают общий вес. В локальных осях грани
// касательные компоненты импульса (или его потока) ограничиваются отдельно.
template <bool anchored>
AERO_HOST_DEVICE inline MeanLimit face_mean_limit(unsigned component, unsigned width) {
    return anchored && component >= 2 && component + 1 < width ? MeanLimit::Transverse : MeanLimit::Shared;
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

// Первый проход сохраняет допустимые интервалы двух связанных мод.
// Второй проход уже знает общий для ребра коэффициент ограничения среднего наклона.
struct Correction {
    double ds, dd;       // Требуемые поправки к среднему и полуразности приращений.
    double active;       // Доля сторон (0, 1/2 или 1), участвующих в первой поправке.
    double smin, smax;   // Допустимое пересечение для среднего с учётом обеих сторон.
    double min1, max1;   // Границы для s + 2d.
    double min2, max2;   // Границы для s - 2d.

    // Наибольший положительный сдвиг среднего, совместимый с ограничениями
    // на s+2d и s−2d. Для нижней границы меняем знаки всех трёх аргументов.
    AERO_HOST_DEVICE static double upper_mean(double first, double second, double difference) {
        if (difference == 0.)
            return ::fmin(first, second);
        return ::fmin(.5*(first+second), ::fmin(first - 2.*::fmin(0., difference),
                                                second + 2.*::fmax(0., difference)));
    }

    // Обе стороны передают интервалы, уже содержащие принятые приращения.
    AERO_HOST_DEVICE double prepare(double left, double right, double raw_l, double raw_r, bool skip_l,
                                    bool skip_r, double center, double h, mp5::Bounds l, mp5::Bounds r) {
        active = 1 - .5 * (skip_l + skip_r);
        ds = h * (1 + (1 - h) * active) * (center - .5 * (left + right));
        dd = .5 * h * active * ((raw_l - left) - (raw_r - right));
        const double lm = left - l.low, lp = l.high - left, rm = right - r.low, rp = r.high - right;
        min1 = -(1.5 * lm + .5 * rp);
        max1 = 1.5 * lp + .5 * rm;
        min2 = -(1.5 * rm + .5 * lp);
        max2 = 1.5 * rp + .5 * lm;
        // Нулевая поправка допустима. Достаточно проверить границу в направлении ds.
        const bool negative = ds < 0.;
        const double bound = negative ? upper_mean(-min1, -min2, -dd) : upper_mean(max1, max2, dd);
        const double allowed = ::fmin(::fabs(ds), bound);
        smin = negative ? -allowed : 0.;
        smax = negative ? 0. : allowed;
        return mean_weight(ds, smin, smax);
    }

    // Средний сдвиг s уже выбран. Пересекаем ограничения для s+2d и s−2d
    // с отрезком между нулём и целью dd. Ближайшая к dd точка даёт разностную поправку.
    KOKKOS_FORCEINLINE_FUNCTION double limited_difference(double s) const {
        const double dlo = ::fmax(::fmin(0., dd), ::fmax(.5 * (min1 - s), .5 * (s - max2)));
        const double dhi = ::fmin(::fmax(0., dd), ::fmin(.5 * (max1 - s), .5 * (s - min2)));
        return ::fmax(dlo, ::fmin(dhi, dd));
    }

    AERO_HOST_DEVICE LimitedCorrection limited(MeanLimit limit, double weight) const {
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
            keep -= (1 - active) * ::fmin(1., (es * es + ed * ed) * inverse_value(delta));
        }
        return {s + d, s - d, keep};
    }
};

// Одна компонента в локальных осях или в базисе Роу. Вычисляем оба ограничения до выбора общего веса по компонентам.
template <bool weno, bool anchored>
KOKKOS_FORCEINLINE_FUNCTION double prepare_wave(double fl, double l, double c, double r, double fr,
                                                        Mp5Settings settings, double h, Correction &correction,
                                                        double &left, double &right) {
    const double alpha = settings.alpha;
    const mp5::Candidate raw_l(fl, l, c, r, alpha), raw_r(fr, r, c, l, alpha);
    // В центре обе стороны видят одну кривизну с противоположным знаком.
    // На GPU сравниваем модули конечных double по их двоичному представлению.
    const double shared = mp5::curvature<true>(c - l, r - c);
    // У левого и правого полиномов свои боковые кривизны. Их считаем обычной
    // формулой LC, затем на GPU пересекаем готовые интервалы через упорядоченные ключи.
    auto bl = mp5::bounds<true, false>(fl, l, c, alpha, shared);
    auto br = mp5::bounds<true, false>(fr, r, c, alpha, -shared);
    bool skip_l, skip_r;
    if (weno) {
        const WenoIndicators li(c, l), ri(c, r);
        // Нулевой интервал фиксирует значение на грани даже на скачке. Для общего веса
        // сохраняем решение датчика WENO на каждой стороне.
        left = mpweno5::bounded_candidate<anchored>(fl, l, c, r, WenoIndicators(l, fl).outer, li.inner, ri.outer,
                                          settings.correction, bl, skip_l, raw_l.value, anchored ? left : 0., alpha);
        right = mpweno5::bounded_candidate<anchored>(fr, r, c, l, WenoIndicators(r, fr).outer, ri.inner, li.outer,
                                           settings.correction, br, skip_r, raw_r.value, anchored ? right : 0., alpha);
    } else {
        const double limited_l = raw_l.limited(bl), limited_r = raw_r.limited(br);
        skip_l = limited_l != raw_l.value;
        skip_r = limited_r != raw_r.value;
        if (!anchored) {
            left = limited_l;
            right = limited_r;
        }
    }
    // Гибрид включает принятый базовый след каждой стороны в её интервал,
    // в том числе при частичном ограничении и после поворота локального базиса.
    bl.include(left);
    br.include(right);
    return correction.prepare(left, right, raw_l.value, raw_r.value, skip_l, skip_r, c, h, bl, br);
}

// Каждая строка хранит разности всех компонент. Порядок строк — центральная,
// ближняя слева, ближняя справа, дальняя слева, дальняя справа. Сначала собираем
// минимальный MP-вес по всем компонентам, затем применяем его к каждой по её назначению.
// Обычно left и right получают полные приращения. При anchored=true они уже
// содержат исходные приращения в осях грани и на выходе получают только поправки.
template <bool weno, bool anchored = false, unsigned rows, unsigned capacity>
AERO_HOST_DEVICE inline void reconstruct(const FixedMatrix<double,rows,capacity>& slopes, unsigned width, Mp5Settings settings,
                                         double h, double *left, double *right) {
    Correction corrections[capacity];
    double weight = 1;
    double shared_scale = mean_tolerance;
    for (unsigned k = 0; k < width; ++k) {
        const double c = slopes(0, k), l = slopes(1, k), r = slopes(2, k), fl = slopes(3, k), fr = slopes(4, k);
        const double t = prepare_wave<weno, anchored>(fl, l, c, r, fr, settings, h, corrections[k], left[k], right[k]);
        if (width > 1) {
            // Наибольший сдвиг среди получателей общего веса задаёт масштаб.
            if (face_mean_limit<anchored>(k, width) == MeanLimit::Shared)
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
            const Correction& q = corrections[k];
            weight = ::fmin(weight, mean_weight(q.ds, q.smin, q.smax, shared_scale));
        }
    }
    LimitedCorrection changes[capacity];
    double face_keep = 1.;
    for (unsigned k = 0; k < width; ++k) {
        changes[k] = corrections[k].limited(face_mean_limit<anchored>(k, width), weight);
        face_keep = ::fmin(face_keep, changes[k].keep);
    }
    for (unsigned k = 0; k < width; ++k) {
        // В характеристиках обе стороны используют минимум keep по всем волнам.
        const double keep = anchored ? changes[k].keep : face_keep;
        left[k] += keep * changes[k].left;
        right[k] += keep * changes[k].right;
    }
}
} // namespace mp6
} // namespace aero
#endif
