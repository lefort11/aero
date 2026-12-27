#ifndef AERO_MPI_PERIODIC_DETAIL_H
#define AERO_MPI_PERIODIC_DETAIL_H
#include "mpi_periodic.h"
#include "../mesh/mdec.h"
#include <array>
#include <cmath>
#include <cstring>
#include <set>

namespace aero {
struct CaseGeometry;
struct RunSettings;
namespace periodic_mpi {
using Id = MeshIndex;
using Key = std::pair<Id, Id>; // Для узла пара (n,n), для ребра — упорядоченные исходные номера концов.
// Глобальный ключ сущности и ранг, отвечающий за её данные.
struct Ref {
    // Идентификатор для сопоставления периодических записей.
    Key key;
    // Ранг процесса, откуда получена запись.
    int rank;
};
// Сравнивает ключи сущностей для упорядочения и поиска.
inline bool operator<(const Ref& a, const Ref& b) {
    return a.key < b.key;
}
// Создаёт глобальную ссылку на узел и его владельца.
inline Ref vertex(const MeshPartition& p, Id i) {
    return {{p.nodes[i], p.nodes[i]}, p.node_owners[i]};
}
// Формирует канонический ключ ребра из упорядоченной пары ссылок.
inline Ref edge(Ref a, Ref b) {
    if (b < a)
        std::swap(a, b);
    return {{a.key.first, b.key.first}, a.rank};
}
// Получает три координаты точки в общем представлении Coordinate.
inline Coordinate point(CvVector a) {
    return {{a.x, a.y, a.z}};
}
// Переводит координатный массив в вектор контрольного объёма.
inline CvVector vector(Coordinate a) {
    return {a[0], a[1], a[2]};
}

// Дописывает поля значения в сообщение периодического обмена.
inline void put(std::string& s, Id n) {
    mdec::append_word(s, n);
}
// Дописывает поля значения в сообщение периодического обмена.
inline void put(std::string& s, Key k) {
    put(s, k.first);
    put(s, k.second);
}
// Дописывает поля значения в сообщение периодического обмена.
inline void put(std::string& s, Ref r) {
    put(s, r.key);
    put(s, static_cast<Id>(r.rank));
}
// Записывает двоичное представление вещественного числа без потери точности.
inline void put_real(std::string& s, double x) {
    Id n;
    std::memcpy(&n, &x, sizeof(n));
    put(s, n);
}
// Дописывает поля значения в сообщение периодического обмена.
inline void put(std::string& s, Coordinate v) {
    for (double x : v)
        put_real(s, x);
}
// Последовательно декодирует поля сообщения с текущей байтовой позиции.
struct Reader {
    // Сериализованное сообщение, доступное на время разбора.
    const std::string& data;
    // Байтовая позиция следующего чтения.
    std::size_t offset;
    // Читает восьмибайтовый идентификатор и сдвигает позицию сообщения.
    Id id() {
        const Id n = mdec::read_word(data, offset);
        offset += 8;
        return n;
    }
    // Читает пару идентификаторов ключа сущности.
    Key key() { return {id(), id()}; }
    // Читает ключ сущности и ранг её владельца.
    Ref ref() { return {key(), static_cast<int>(id())}; }
    // Восстанавливает double из сохранённых в сообщении битов.
    double real() {
        const Id n = id();
        double x;
        std::memcpy(&x, &n, sizeof(x));
        return x;
    }
    // Получает три координаты точки в общем представлении Coordinate.
    Coordinate point() { return {{real(), real(), real()}}; }
};
// При подготовке используем 64-битный формат архива с младшим байтом первым.
// Согласуем ошибки между процессами до начала следующего обмена.
using Messages = Processes::Messages;
// Готовит сообщения, выполняет обмен и согласованно обрабатывает ответы.
template <class Send, class Receive> void exchange(const Processes& w, Send send, Receive receive) {
    Messages out;
    w.local([&] {
        out.resize(w.size);
        send(out);
    });
    const auto in = w.exchange(out);
    w.local([&] {
        for (int p = 0; p < w.size; ++p) {
            Reader r = {in[p], 0};
            while (r.offset < r.data.size())
                receive(r, p);
        }
    });
}
// Отправляет уже подготовленные ответы владельцам и читает их тем же протоколом
// с согласованием ошибок между рангами. swap передаёт буферы без копирования байтов.
template<class Receive>
void exchange_replies(const Processes& world, Messages& replies, const Receive& receive) {
    exchange(world, [&](Messages& out) { out.swap(replies); }, receive);
}
using Labels = std::map<Key, Ref>;
// Возвращает периодического представителя или исходную ссылку.
inline Ref representative(const Labels& labels, Ref ref) {
    const auto it = labels.find(ref.key);
    return it == labels.end() ? ref : it->second;
}
// Сопоставленный узел или ребро среза в глобальной нумерации.
struct SectorLink {
    Ref mate; // Ключ и владелец второго образа.
    int step; // Знак поворота от местного элемента к парному, нуль для оси.
};
using SectorLinks=std::map<Key,SectorLink>;
// Для каждой стороны шва запоминаем только номера граничных площадок.
// После обхода ячеек в том же порядке передаём площади вместе с первой
// порцией геометрии, без нового поиска пар и дополнительного обмена MPI.
struct FaceChecks {
    const MeshPartition& part; // Исходные имена участков для диагностики.
    const std::vector<PeriodicPair>& pairs; // Связи участков в порядке файла граничных условий.
    // Сохраняет ссылки на сетку p и настройки швов seams до окончания проверки.
    FaceChecks(const MeshPartition& p,const std::vector<PeriodicPair>& seams) : part(p),pairs(seams) {}
    // Площадки, которые надо отправить каждому владельцу противоположной грани.
    std::vector<std::vector<Id>> send;
    // Парные площадки в порядке отправки соответствующим процессом.
    std::vector<std::vector<Id>> receive;
    // Перед началом сопоставления создаёт по одному списку на каждый из ranks процессов.
    void resize(int ranks) { send.resize(ranks); receive.resize(ranks); }

    // Передаёт площади из cv, при необходимости поворачивает их в базис второго среза.
    // Данные pack и обработчик unpack относятся к основной части того же сообщения.
    template<class Pack,class Unpack>
    void exchange_geometry(const Processes& world, CvView cv, const rotation::Turn* turn,
                           const Pack& pack, const Unpack& unpack) const {
        exchange(world, [&](Messages& out) {
            for (int p=0; p<world.size; ++p) {
                if (p==world.rank) continue;
                for (Id i:send[p]) put(out[p],area(cv,i,turn));
            }
            // Локальные пары не нуждаются в упаковке и пересылке.
            for (std::size_t j=0; j<send[world.rank].size(); ++j)
                check(cv,receive[world.rank][j],area(cv,send[world.rank][j],turn),turn);
            pack(out);
        }, [&](Reader& r,int p) {
            if (!r.offset && p!=world.rank)
                for (Id i:receive[p]) check(cv,i,r.point(),turn);
            if (r.offset<r.data.size()) unpack(r,p);
        });
    }

private:
    // Возвращает площадь площадки i из cv в осях получателя. Для переноса turn пуст.
    static Coordinate area(CvView cv,Id i,const rotation::Turn* turn) {
        auto a=point(cv.boundary[i].area);
        if (turn) turn->apply(3,a.begin());
        return a;
    }
    // Сверяет входящий вектор a с площадкой i. Тип шва определяет текст ошибки.
    void check(CvView cv,Id i,const Coordinate& a,const rotation::Turn* turn) const {
        if (periodic_detail::compatible_areas(a,point(cv.boundary[i].area))) return;
        const auto& name=part.mesh.data().patch_names[cv.boundary[i].patch];
        std::string label=turn ? "rotational_periodic " : "periodic ";
        for (const auto& pair:pairs)
            if (pair.pair==name) label+=pair.patch+" -> "+name;
        throw MeshError(label+": incompatible face areas");
    }
};

// Объединяет готовые площади, объёмы и расходы ALE в геометрии сектора по найденным связям.
void assemble_sector(const RunSettings&,const MeshPartition&,const Processes&,CaseGeometry&,
                     const SectorLinks&,const FaceChecks&);
// По связности сетки заполняет sector и checks, возвращает связи собственных элементов.
SectorLinks match_sector(const MeshPartition&,SectorMap&,const Processes&,FaceChecks& checks);
// Строит метки узлов и рёбер по исходной сетке, сохраняя пары площадок в checks.
Labels match_periodic(const MeshPartition&,const std::vector<PeriodicPair>&,const Processes&,FaceChecks& checks);
// Связи трансляционной периодики до вычисления площадей и объёмов.
struct PeriodicLinks {
    Labels labels; // Представители узлов и рёбер шва во владении данного процесса.
    std::vector<Ref> nodes; // Представитель каждого местного узла, включая ореол MPI.
};
// Находит пары на сетке part, согласует их между рангами и сохраняет в checks
// порядок проверки граничных площадок после построения геометрии.
PeriodicLinks prepare_periodic(const MeshPartition& part,const std::vector<PeriodicPair>& pairs,
                               const Processes& world,FaceChecks& checks);
// Собирает готовые вклады cv по меткам шва и проверяет парные площадки.
PeriodicPartition partition_periodic(const MeshPartition&,CvView,const std::vector<PeriodicPair>&,
                                     const Processes&,const PeriodicLinks&,const FaceChecks&);
}
}
#endif
