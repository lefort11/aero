#include "subgrid/storage.h"
#include "../aero/mpi_periodic_detail.h"
#include "../io/expression.h"

namespace aero {
namespace turbulence {
namespace {
using Zone=NodeScale::Zone;

// При копировании формулы из разметки перед звёздочкой может остаться обратная черта.
// Остальные символы разбирает тот же интерпретатор, что и в init.txt.
Expression spatial_expression(std::string formula) {
    for (auto i=formula.find("\\*"); i!=std::string::npos; i=formula.find("\\*",i+1))
        formula.erase(i,1);
    Expression result(formula);
    if (result.uses_time()) throw std::invalid_argument("the zone is stationary, t is not allowed");
    return result;
}

// До сборки вязкой геометрии обмен полями ещё не готов. Однократно запрашиваем
// у владельцев признаки удалённых концов. На шве представителя может не быть
// в локальной физической сетке, хотя его расчётный номер входит в граф рёбер.
void exchange_zone(const Processes& world,const std::vector<MeshIndex>& ids,
                   const std::vector<int>& owners,std::vector<Zone>& zone) {
    using namespace periodic_mpi;
    Messages replies;
    exchange(world,[&](Messages& requests) {
        replies.resize(world.size);
        for (MeshIndex n=0;n<ids.size();++n) if (owners[n]!=world.rank) {
            put(requests[owners[n]],n);
            put(requests[owners[n]],ids[n]);
        }
    },[&](Reader& data,int peer) {
        const auto remote=data.id(),id=data.id();
        const auto it=std::lower_bound(ids.begin(),ids.end(),id);
        if (it==ids.end() || *it!=id) throw MeshError("turbulence zone: missing representative");
        // По умолчанию узел снаружи, в ответ достаточно включить внутренние узлы.
        if (zone[it-ids.begin()]==Zone::Inside) put(replies[peer],remote);
    });
    exchange_replies(world,replies,[&](Reader& data,int) { zone.at(data.id())=Zone::Inside; });
}
}

// Зону задаём в исходных координатах сетки. При периодической склейке одно
// значение принадлежит представителю с наименьшим исходным номером узла.
void NodeScaleStorage::prepare_zone(NodeScale& grid,LesSettings& les,const std::string& formula,
        const MeshPartition& part,const PeriodicPartition* seam,const Processes& world,
        residual_detail::Surface* faces) {
    const auto& ids=seam ? seam->ids : part.nodes;
    const auto& owners=seam ? seam->owners : part.node_owners;
    std::vector<Zone> flags;
    MeshIndex inside=0;
    world.local([&] {
        flags.assign(ids.size(),Zone::Outside);
        const auto mesh=part.mesh.view();
        try {
            const auto expr=spatial_expression(formula);
            visit_owned_representatives(part,seam,world.rank,[&](MeshIndex node,MeshIndex slot) {
                const auto p=mesh.coordinate(node);
                if (expr.evaluate(p[0],p[1],p[2])!=0.) {
                    flags[slot]=Zone::Inside;
                    ++inside;
                }
            });
        } catch (const std::exception& e) {
            throw std::invalid_argument(std::string("turbulence.txt (zone): ")+e.what());
        }
    });
    // Все ранги выбирают одинаковый вариант SLA, включая обязательность обмена VTM.
    const bool any=world.maximum_count(inside)!=0;
    if (any && world.size>1) exchange_zone(world,ids,owners,flags);
    const bool vtm=les.scale==Scale::Sla && les.switch_on_vtm;
    for (MeshIndex e=0;e<grid.edges;++e) {
        auto& face=faces[e];
        auto& a=flags[face.begin];
        auto& b=flags[face.end];
        face.outside_zone=a!=Zone::Inside || b!=Zone::Inside;
        // Помечаем ровно первый ряд. Сам признак TiltOnly дальше не распространяется.
        if (vtm && face.outside_zone) {
            if (a==Zone::Inside) b=Zone::TiltOnly;
            if (b==Zone::Inside) a=Zone::TiltOnly;
        }
    }
    // Для статического масштаба достаточно признаков в самих рёбрах.
    if (!les.directional()) return;
    if (!any) { les.scale=Scale::Vol; return; }
    if (std::all_of(flags.begin(),flags.end(),[](Zone z){return z==Zone::Inside;})) return;
    zone_.swap(flags);
    grid.zone=zone_.data();
}
}
}
