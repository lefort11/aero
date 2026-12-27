#pragma once
#include "../../source/mesh/coordinate.h"
#include "../../source/io/fwh/sources.h"
#include "../../source/parallel/device_api.h"
#include <cmath>

namespace aero {
namespace fwh {
// Однородная среда распространения звука в неподвижных осях микрофонов.
struct Medium {
    Coordinate mach;   // Вектор M в системе координат неподвижного микрофона.
    Coordinate wind;   // Скорость потока c0*M.
    double sound;      // Скорость звука c0.
    double beta2;      // 1-|M|², строго положительно.
};

// Коэффициенты конвективной функции Грина, вычисленные в момент излучения.
struct Ray {
    double delay;    // Время пробега до неподвижного микрофона.
    double inv_s;    // Обратное акустическое расстояние.
    Coordinate g;    // Градиент времени пробега по радиус-вектору, время / длина.
    Coordinate h;    // Безразмерный градиент акустического расстояния.
};

// Строит луч от площадки к микрофону по разности координат r. Выбор ветви
// исключает вычитание близких чисел при попутном потоке и M около единицы.
AERO_HOST_DEVICE inline Ray propagation(const Medium& medium,const Coordinate& r) {
    const double r2=dot3(r,r), projection=dot3(medium.mach,r);
    const double s=::sqrt(medium.beta2*r2+projection*projection);
    const double distance=projection>=0. ? r2/(s+projection) : (s-projection)/medium.beta2;
    return {distance/medium.sound,1./s,(r-medium.mach*distance)*(1./(s*medium.sound)),
            (r*medium.beta2+medium.mach*projection)*(1./s)};
}

// Физические слагаемые FW-H с разным порядком убывания по расстоянию.
enum class Term { Total, Far, Near };

// Разделённым разностям нужны шесть обратных интервалов между четырьмя кадрами.
// Для неподвижного луча они общие для всех точек и микрофонов.
struct Spacing {
    double ab,bc,cd; // Обратные интервалы между соседями, 1 / время.
    double ac,bd,ad; // Обратные интервалы через одну и две точки, 1 / время.
};

// Вычисляет веса для строго возрастающих физических времён a,b,c,d.
AERO_HOST_DEVICE inline Spacing spacing(double a,double b,double c,double d) {
    return {1./(b-a),1./(c-b),1./(d-c),1./(c-a),1./(d-b),1./(d-a)};
}

// Общие для поверхности данные в момент излучения.
struct Knot {
    double time;     // Физическое время кадра.
    Spin turn;       // Переход из осей блока в неподвижные оси.
    Spacing inverse; // Веса для неподвижной квадратуры с началом в данном узле.
};

// Полуоткрытая часть сетки наблюдения, доступная одному пакету.
struct Span {
    size_t first,end; // Первый и следующий за последним индексы во всей таблице.
};

// Невладеющее описание одного пакета. В памяти устройства адреса заменяются при загрузке.
struct Integral {
    const Source* source;      // Q,B в лабораторных осях, раскладка [кадр][площадка].
    const Coordinate* points; // Начальные координаты площадок текущего блока.
    const Coordinate* mics;   // Неподвижные точки наблюдения.
    const Knot* knots;        // Времена пакета с соседями для интерполяции.
    const double* times;      // Общая сетка микрофонов, в единицах времени истории.
    const Span* ranges;       // Рабочий участок для каждого микрофона.
    size_t count;             // Площадок в блоке.
    size_t microphones;       // Микрофонов в таблице.
    size_t frames;            // Кадров вместе с соседями.
    size_t begin,end;         // Индексы первого и последнего узла рабочих интервалов в пакете.
    bool final;               // Только последний пакет включает свою правую границу.
    Medium medium;            // Параметры однородной среды.
    Motion motion;            // Ось и угловая скорость блока.
    Term term;                // Физический вклад, запрошенный для этой таблицы.
};

// Одна точка индивидуальной сетки прихода. Давление равно производной f по времени
// наблюдения плюс g. Здесь f имеет размерность давления × время, g — давления.
struct Sample {
    double time,f,g; // Время прихода (в покое со снятым общим сдвигом), потенциал и остаток.
};

// Геометрия траектории для кадра k и исходной точки x в осях сеточного файла.
AERO_HOST_DEVICE inline Coordinate position(const Motion& motion,const Knot& k,Coordinate x) {
    return motion.center+k.turn.apply(motion.axis,x-motion.center);
}

// Собирает точный коэффициент 1/r² из C=B+VQ. В производной потенциала меняются
// направление луча и расстояние, поэтому одного B·∇s недостаточно. dg — производная
// ∇T по времени излучения, полученная из гессиана конвективного времени пробега.
AERO_HOST_DEVICE inline double near_coefficient(const Medium& m,const Ray& ray,Coordinate v,
                                               Coordinate load,double inv_d) {
    const double vh=dot3(v,ray.h);
    const auto dg=(ray.h*vh-v*m.beta2-m.mach*dot3(m.mach,v))*(ray.inv_s/(m.beta2*m.sound));
    return dot3(load,ray.h)*ray.inv_s+inv_d*(dot3(load,dg)+dot3(load,ray.g)*
           (vh*ray.inv_s+inv_d*dot3(v,dg)));
}

// Состояние прохода вперёд по четырём отсчётам одной пары площадка–микрофон.
// Ветвь Moving выбирается до входа в вычислительный цикл на CPU и GPU.
template<bool Moving>
struct Cursor {
    Ray fixed;         // Постоянный луч в неподвижном случае.
    Coordinate x,mic;  // Исходная площадка и приёмник в единицах длины расчёта.
    size_t point;      // Локальный номер площадки.
    size_t left;       // Первый кадр текущего шаблона.
    double first,last; // Границы интервалов прихода, принадлежащих пакету.
    Sample a,b,c,d;    // Скользящее окно. Соседи используются повторно при сдвиге.

    // Вычисляет данные в узле k. Для ближней истории q=0, b уже содержит C.
    AERO_HOST_DEVICE Sample emit(const Integral& in,size_t k) const {
        const auto& frame=in.knots[k];
        const auto& src=in.source[k*in.count+point];
        const auto y=Moving ? position(in.motion,frame,x) : x;
        const Ray ray=Moving ? propagation(in.medium,mic-y) : fixed;
        const Coordinate v=Moving ? in.motion.velocity(y) : Coordinate{};
        const double inv_d=Moving ? 1./(1.-dot3(v,ray.g)) : 1.;
        const double factor=ray.inv_s*inv_d/12.56637061435917295385;
        const double t=Moving ? frame.time+ray.delay : frame.time;
        const double f=(src.q+dot3(src.b,ray.g))*factor;
        const double g=dot3(src.b,ray.h)*(factor*ray.inv_s);
        if (in.term==Term::Total) return {t,f,g};
        const double near=Moving ? factor*near_coefficient(in.medium,ray,v,src.b+v*src.q,inv_d) : g;
        if (in.term==Term::Near) return {t,0.,near};
        return {t,f,g-near};
    }

    // Готовит окно для площадки i и микрофона m. Последний интервал замыкаем
    // только в конце всей истории, в остальных пакетах он принадлежит продолжению.
    AERO_HOST_DEVICE void start(const Integral& in,size_t i,size_t m) {
        point=i;
        x=in.points[i];
        mic=in.mics[m];
        if (!Moving) fixed=propagation(in.medium,mic-x);
        left=0;
        a=emit(in,0); b=emit(in,1); c=emit(in,2); d=emit(in,3);
        first=(in.begin==0 ? a.time : in.begin==1 ? b.time : c.time);
        const auto& k=in.knots[in.end];
        last=k.time+(Moving ? propagation(in.medium,mic-position(in.motion,k,x)).delay : 0.);
        if (!Moving) { first+=fixed.delay; last+=fixed.delay; }
    }

    // Даёт p′ в очередной момент t. Первый и последний интервалы используют
    // односторонние шаблоны. Никаких допущений о числе отсчётов внутри интервала нет.
    AERO_HOST_DEVICE double value(const Integral& in,double t) {
        if (t<first || t>last || (!in.final && t==last)) return 0.;
        if (!Moving) t-=fixed.delay;
        while (t>=c.time && left+4<in.frames) {
            a=b; b=c; c=d;
            d=emit(in,left+4);
            ++left;
        }
        // При очень большом времени пробега два разных момента могут округлиться
        // к одному double. Такой результат блокируется проверкой перед записью TSV.
        if (Moving && !(a.time<b.time && b.time<c.time && c.time<d.time)) return NAN;
        const auto w=Moving ? spacing(a.time,b.time,c.time,d.time) : in.knots[left].inverse;
        return cubic(a,b,c,d,w,t);
    }

    // Для четырёх значений a..d на сетке w записывает коэффициенты
    // первой, второй и третьей разделённых разностей в p1, p2, p3.
    AERO_HOST_DEVICE static void differences(double a,double b,double c,double d,Spacing w,
                                             double& p1,double& p2,double& p3) {
        p1=(b-a)*w.ab;
        const double p12=(c-b)*w.bc;
        p2=(p12-p1)*w.ac;
        p3=(((d-c)*w.cd-p12)*w.bd-p2)*w.ad;
    }

    // Вычисляет P'F(t)+PG(t) по одним и тем же неравномерным узлам. Производную
    // полинома Ньютона берём аналитически, без второй интерполяции и разностей p′.
    AERO_HOST_DEVICE static double cubic(Sample a,Sample b,Sample c,Sample d,Spacing w,double t) {
        const double x=t-a.time,y=t-b.time,z=t-c.time;
        double f1,f2,f3,g1,g2,g3;
        differences(a.f,b.f,c.f,d.f,w,f1,f2,f3);
        differences(a.g,b.g,c.g,d.g,w,g1,g2,g3);
        return f1+(x+y)*f2+((x+y)*z+x*y)*f3+a.g+x*(g1+y*(g2+z*g3));
    }
};

// Группа потоков одного микрофона оставляет одну частичную сумму на каждый отсчёт.
constexpr size_t group_size=64;
// Число независимых сумм для count площадок, включая неполную последнюю группу.
AERO_HOST_DEVICE inline size_t group_count(size_t count) { return 1+(count-1)/group_size; }

// Единственный владелец отсчёта j микрофона m складывает группы в порядке площадок.
// Шаг width задан в отсчётах локальной полосы, индекс j относится ко всей таблице.
AERO_HOST_DEVICE inline void collect_groups(const Integral& in,size_t width,const double* partial,
                                             double* pressure,size_t m,size_t j) {
    const size_t groups=group_count(in.count),column=j-in.ranges[m].first;
    double sum=0.;
    for (size_t g=0;g<groups;++g) sum+=partial[(m*groups+g)*width+column];
    pressure[j*in.microphones+m]+=sum;
}

// Первый проход формирует частичные суммы, второй единолично добавляет каждую строку.
// width ограничивает временный массив partial. Обе стадии идут в одной очереди device.
extern "C" AERO_DEVICE_ENTRY const char* aero_fwh_integrate(int device,Integral data,size_t width,
                                                         double* partial,double* pressure);
}
}
