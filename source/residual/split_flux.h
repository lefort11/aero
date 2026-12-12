#pragma once
#include "residual_detail.h"

namespace aero {
namespace residual_detail {

// Границы и старт первого порядка используют те же потоки, что в основном операторе.
AERO_HOST_DEVICE inline bool uses_split_flux(const Geometry& g) {
    return g.options.variables == ResidualVariables::CharacteristicFlux &&
           !g.options.background.active() && g.stencil.has_owners();
}

// Для каждой строки один раз суммируем разности U и F_n до проекции в общий базис.
// Скорость LF берём по всем реально использованным опорам обеих сторон.
AERO_HOST_DEVICE inline bool split_row(const Reader& r, StencilRow row, const double* fl, const double* fr,
        double* slope, double& speed) {
    const unsigned width = r.g.components();
    const auto read = [&](Index node, double* values) -> const double* {
        const double* u = r.field + width*node;
        if (node == r.surface.begin || node == r.surface.end) {
            const double* flux = node == r.surface.begin ? fl : fr;
            for (unsigned k=0;k<width;++k) { values[k]=u[k]; values[width+k]=flux[k]; }
            return values;
        }
        EulerState tmp;
        const EulerState* gas = r.g.packed.gas ? r.g.packed.gas+node : &tmp;
        if (!r.g.packed.gas && euler_state(r.g.dim,u,r.g.options.gamma,&tmp)!=EulerStatus::Success) return nullptr;
        double local;
        if (!(gas->density>0.) || euler_detail::project_flux(r.g.dim,u,*gas,r.normal,values+width,&local)!=EulerStatus::Success) return nullptr;
        speed=::fmax(speed,local);
        for (unsigned k=0;k<width;++k) values[k]=u[k];
        return values;
    };
    const auto values = [&](Index j,double* buffer) { return read(row.node(j),buffer); };
    const auto weight = [&](Index j) { return row.weight(j); };
    return reconstruction_detail::sum_slope(2*width,row.count,values,weight,slope);
}

// Ограничителю нужны только плотность и давление. Для экстремальных значений
// полный декодер дополнительно проверяет представимость скорости звука и энтальпии.
KOKKOS_FORCEINLINE_FUNCTION bool limiter_pressure(unsigned width, const double* state,double gamma,double& pressure) {
    if (state[0]>1.e-50 && state[0]<1.e50 && state[width-1]>0. && state[width-1]<1.e50 && gamma<1.e5) {
        const double inv=inverse_value(state[0]);
        double kinetic=0.;
        for (unsigned k=1;k+1<width;++k) kinetic+=.5*state[k]*(state[k]*inv);
        pressure=(gamma-1.)*(state[width-1]-kinetic);
        if (pressure>1.e-100) return true;
    }
    EulerState gas;
    if (euler_state(width-2,state,gamma,&gas)!=EulerStatus::Success) return false;
    pressure=gas.pressure;
    return true;
}

// Консервативное ограничение готового потока. При необходимости приближаем
// его к потоку Русанова до допустимости обоих промежуточных состояний.
AERO_HOST_DEVICE inline bool limit_split_flux(const Geometry& g,const double* l,const double* r,
        const double* fl,const double* fr,double a,double* flux) {
    const unsigned width = g.components();
    double bar[5] = {}, shift[5];
    for (unsigned k=0;k<width;++k) {
        bar[k]=.5*(l[k]+r[k]-(fr[k]-fl[k])/a);
        const double low=.5*(fl[k]+fr[k]-a*(r[k]-l[k]));
        shift[k]=(flux[k]-low)/a;
        if (!euler_detail::finite(shift[k])) return false;
    }
    double base_pressure;
    if (!limiter_pressure(width,bar,g.options.gamma,base_pressure)) return false;
    for (double theta=1.;theta>0.;theta*=.5) {
        bool ok=true;
        for (int sign=-1;sign<=1;sign+=2) {
            double state[5] = {}, pressure;
            for (unsigned k=0;k<width;++k) state[k]=bar[k]+sign*theta*shift[k];
            ok=ok && limiter_pressure(width,state,g.options.gamma,pressure) &&
                limit_ratio(bar[0],state[0],g.options)==1. && limit_ratio(base_pressure,pressure,g.options)==1.;
        }
        if (ok) {
            if (theta<1.)
                for (unsigned k=0;k<width;++k) flux[k]=.5*(fl[k]+fr[k]-a*(r[k]-l[k]))+theta*a*shift[k];
            return true;
        }
    }
    return false;
}

// Сливаем обход двух линейных строк. Общая опора требует одного чтения газа
// и одного физического потока. У каждой строки остаётся её собственная точка отсчёта.
KOKKOS_FORCEINLINE_FUNCTION bool linear_split_slopes(const Geometry& g,Index edge,const Surface& face,
        const double* field,const double* normal,double* du,double* df,double& speed) {
    const unsigned width = g.components();
    if (g.stencil.tiled_linear() && g.packed.gas) {
        const auto& st=g.stencil;
        const Index tile=edge/32;
        const unsigned* header=st.linear_indices32+3*tile;
        const auto* terms=reinterpret_cast<const EbrTerm*>(st.nodes)+header[0]+edge%32;
        const auto* masks=st.linear_indices32+3*((st.edge_count+31)/32)+2*edge;
        const auto* weights=st.weights+header[1];
        unsigned left=(face.use_nodal_traces&2) ? 0u : masks[0];
        unsigned right=(face.use_nodal_traces&4) ? 0u : masks[1];
        const double *ul=nullptr,*ur=nullptr;
        double fl[5]={},fr[5]={};
        for (unsigned j=0;left || right;++j,left>>=1,right>>=1) {
            if (!((left|right)&1u)) continue;
            const auto t=terms[32*j];
            const double* u=field+width*Index(t.node);
            const auto& gas=g.packed.gas[t.node];
            double flux[5],bound;
            if (!(gas.density>0.) || euler_detail::project_flux(g.dim,u,gas,normal,flux,&bound)!=EulerStatus::Success) return false;
            speed=::fmax(speed,bound);
            if (left&1u) {
                if (!ul) { ul=u; for (unsigned k=0;k<width;++k) fl[k]=flux[k]; }
                else for (unsigned k=0;k<width;++k) {
                    du[k]+=weights[t.left]*(u[k]-ul[k]);
                    df[k]+=weights[t.left]*(flux[k]-fl[k]);
                }
            }
            if (right&1u) {
                if (!ur) { ur=u; for (unsigned k=0;k<width;++k) fr[k]=flux[k]; }
                else for (unsigned k=0;k<width;++k) {
                    du[k]+=weights[t.right]*(u[k]-ur[k]);
                    df[k]-=weights[t.right]*(flux[k]-fr[k]);
                }
            }
        }
        return true;
    }
    const auto l=(face.use_nodal_traces&2) ? StencilRow{} : g.stencil.linear_row(2*edge);
    const auto r=(face.use_nodal_traces&4) ? StencilRow{} : g.stencil.linear_row(2*edge+1);
    const auto fetch=[&](Index node,double* flux) {
        const double* u=field+width*node;
        EulerState local;
        const EulerState* gas=g.packed.gas ? g.packed.gas+node : &local;
        if (!g.packed.gas && euler_state(g.dim,u,g.options.gamma,&local)!=EulerStatus::Success) return false;
        double bound;
        if (!(gas->density>0.) || euler_detail::project_flux(g.dim,u,*gas,normal,flux,&bound)!=EulerStatus::Success) return false;
        speed=::fmax(speed,bound);
        return true;
    };
    const Index l0=l.count ? l.node(0) : face.begin, r0=r.count ? r.node(0) : face.end;
    double fl[5]={},fr[5]={};
    if (l.count && !fetch(l0,fl)) return false;
    if (r.count && !fetch(r0,fr)) return false;
    const Index end=~Index(0);
    Index i=1,j=1, left=i<l.count ? l.node(i) : end, right=j<r.count ? r.node(j) : end;
    while (left!=end || right!=end) {
        const auto node=left<right ? left : right;
        double flux[5];
        if (!fetch(node,flux)) return false;
        const double* u=field+width*node;
        if (left==node) {
            const double weight=l.weight(i);
            for (unsigned k=0;k<width;++k) {
                du[k]+=weight*(u[k]-field[width*l0+k]);
                df[k]+=weight*(flux[k]-fl[k]);
            }
            left=++i<l.count ? l.node(i) : end;
        }
        if (right==node) {
            const double weight=r.weight(j);
            for (unsigned k=0;k<width;++k) {
                du[k]+=weight*(u[k]-field[width*r0+k]);
                df[k]-=weight*(flux[k]-fr[k]);
            }
            right=++j<r.count ? r.node(j) : end;
        }
    }
    return true;
}

// Записывает скорость волны, ограничивает поток и интегрирует его по площади грани.
// Все виды реконструкции используют одинаковый порядок этих операций.
KOKKOS_FORCEINLINE_FUNCTION bool integrate_split_flux(const Geometry& g, const Surface& s,
        const double* ul, const double* ur, const double* fl, const double* fr, double speed,
        EulerFluxResult& out) {
    const unsigned width = g.components();
    out.components=width;
    out.max_wave_speed=speed;
    return limit_split_flux(g,ul,ur,fl,fr,speed,out.flux) && integrate_flux(width,s.measure,out);
}

// Добавляет диссипацию LF или Роу к линейной реконструкции нормального потока.
KOKKOS_FORCEINLINE_FUNCTION bool finish_linear_split(const Geometry& g,const Surface& s,const euler_detail::InterfaceGas& gas,
        const double* ul,const double* ur,const double* fl,const double* fr,double speed,
        double* diss,const double* df,EulerFluxResult& out) {
    const unsigned width = g.components();
    for (unsigned k=0;k<width;++k) diss[k]=.25*diss[k]-.5*(ur[k]-ul[k]);
    if (g.options.solver==ResidualSolver::Roe) {
        euler_detail::RoeAverage avg;
        if (euler_detail::average_roe_state(g.dim,gas.left,gas.right,gas.normal,g.options.gamma,avg)!=EulerStatus::Success) return false;
        double momentum[3],waves[5];
        euler_detail::project_normal_waves(g.dim,avg.velocity,gas.normal,g.options.gamma,avg.kinetic,
                                           avg.sound_speed,1./avg.sound_speed,diss,momentum,waves);
        const double transport=::fabs(avg.normal_speed),entropy_width=g.options.entropy_fix*avg.sound_speed;
        const double minus=(euler_detail::acoustic_modulus(avg.normal_speed-avg.sound_speed,entropy_width)-transport)*waves[0];
        const double plus=(euler_detail::acoustic_modulus(avg.normal_speed+avg.sound_speed,entropy_width)-transport)*waves[width-1];
        for (unsigned k=0;k<width;++k) {
            double lm,rp;
            avg.acoustic_row(k,g.dim,gas.normal,lm,rp);
            diss[k]=transport*diss[k]+lm*minus+rp*plus;
        }
    } else {
        for (unsigned k=0;k<width;++k) diss[k]*=speed;
    }
    const double upwind=s.upwind(g.options.upw_coeff);
    for (unsigned k=0;k<width;++k)
        out.flux[k]=.5*(fl[k]+fr[k])+.25*df[k]+upwind*diss[k];
    return integrate_split_flux(g,s,ul,ur,fl,fr,speed,out);
}

// Возвращает восстановленные волны в консервативные компоненты и ограничивает полный поток.
AERO_HOST_DEVICE inline bool finish_characteristic_split(const Geometry& g,const Surface& s,const EulerRoeBasis& basis,
        const double* ul,const double* ur,const double* fl,const double* fr,double speed,
        const double* waves,EulerFluxResult& out) {
    const unsigned width = g.components();
    if (euler_detail::expand_characteristic(width,basis,waves,out.flux)!=EulerStatus::Success) return false;
    for (unsigned k=0;k<width;++k) out.flux[k]+=.5*(fl[k]+fr[k]);
    return integrate_split_flux(g,s,ul,ur,fl,fr,speed,out);
}

// Смешанные и укороченные строки используют собственный порядок с каждой стороны.
template<class Project>
AERO_HOST_DEVICE inline bool general_characteristic_split(const Geometry& g,Index edge,const Surface& s,
        const double* ul,const double* ur,const double* fl,const double* fr,double speed,
        const EulerRoeBasis& basis,const Reader& reader,const Project& project,EulerFluxResult& out) {
    const unsigned width = g.components();
    const auto& st=g.stencil;
    unsigned order[2],rows[2];
    double dw[2][4][5],dg[2][4][5];
    const bool reuse = st.shared_edge_slopes || (st.mp5.weno && st.matching_edge_slopes);
    for (unsigned side=0;side<2;++side) {
        const Index row=2*edge+side;
        order[side]=st.weno_order ? st.weno_order[row] : 0;
        rows[side]=s.use_nodal_traces & (2u<<side) ? 0 : order[side] ? weno_slope_count(order[side]) : 1;
        for (unsigned j=0;j<rows[side];++j) {
            const unsigned shared = j==1 ? 2u : j==2 ? 1u : j;
            if (side && reuse && order[0] && order[1] && j<3 && shared<rows[0]) {
                for (unsigned k=0;k<width;++k) {
                    dw[1][j][k]=dw[0][shared][k];
                    dg[1][j][k]=dg[0][shared][k];
                }
            } else {
                double slope[10];
                if (!split_row(reader,order[side] ? st.slope_row(4*row+j) : st.linear_row(row),fl,fr,slope,speed) ||
                    !project(slope,dw[side][j]) || !project(slope+width,dg[side][j])) return false;
            }
        }
    }
    double jump[5],wjump[5],waves[5],a[5];
    const double upwind=s.upwind(g.options.upw_coeff);
    const double hybrid=s.hybrid(g.options.mp6_hybrid);
    const auto mp=edge_mp5(s,st.mp5);
    for (unsigned k=0;k<width;++k) jump[k]=ur[k]-ul[k];
    if (!project(jump,wjump)) return false;
    for (unsigned k=0;k<width;++k) {
        double lambda=speed;
        if (g.options.solver==ResidualSolver::Roe) {
            const int acoustic=k==0 ? -1 : k==width-1 ? 1 : 0;
            lambda=euler_detail::acoustic_modulus(basis.eigenvalues[k],acoustic ? g.options.entropy_fix*basis.sound_speed : 0.);
        }
        a[k]=lambda*upwind;
        waves[k]=-.5*a[k]*wjump[k];
    }
    for (unsigned side=0;side<2;++side) {
        const double sign=side ? -1. : 1.;
        if (!rows[side]) continue;
        double delta[5];
        for (unsigned k=0;k<width;++k) {
            double v[4]={};
            for (unsigned j=0;j<rows[side];++j) v[j]=.5*(dg[side][j][k]+sign*a[k]*dw[side][j][k]);
            delta[k]=order[side] ? nonlinear_increment(order[side],v,st.epsilon(2*edge+side),mp) : v[0];
        }
        if ((mp.enabled || mp.weno) && hybrid>0. && rows[0]==4 && rows[1]==4) {
            FixedMatrix<double,5,5> v;
            for (unsigned k=0;k<width;++k) {
                for (unsigned j=0;j<4;++j) v(j,k)=.5*(dg[0][j][k]+sign*a[k]*dw[0][j][k]);
                v(4,k)=.5*(dg[1][3][k]+sign*a[k]*dw[1][3][k]);
            }
            double l[5],r[5];
            if (mp.weno) mp6::reconstruct<true>(v,width,mp,hybrid,l,r);
            else mp6::reconstruct<false>(v,width,mp,hybrid,l,r);
            for (unsigned k=0;k<width;++k) delta[k]=side ? r[k] : l[k];
        }
        for (unsigned k=0;k<width;++k) waves[k]+=.5*sign*delta[k];
    }
    return finish_characteristic_split(g,s,basis,ul,ur,fl,fr,speed,waves,out);
}

// Расщеплённые потоки обеих сторон строятся в одном базисе Роу.
// Полученное значение уже включает диссипацию, повторная задача Римана не нужна.
AERO_HOST_DEVICE inline bool characteristic_flux(const Geometry& g,Index edge,const double* field,EulerFluxResult& out) {
    const unsigned width = g.components();
    if (g.dim < 1 || g.dim > 3) return false;
    const auto s=g.surfaces[edge];
    const double* ul=field+width*s.begin;
    const double* ur=field+width*s.end;
    euler_detail::InterfaceGas gas;
    if (!edge_gas(g,edge,s,ul,ur,gas)) return false;
    if (s.use_nodal_traces==1) return solve_edge_flux(g,s,ul,ur,gas,gas,nullptr,out);
    double fl[5],fr[5],sl,sr;
    if (euler_detail::project_flux(g.dim,ul,gas.left,gas.normal,fl,&sl)!=EulerStatus::Success ||
        euler_detail::project_flux(g.dim,ur,gas.right,gas.normal,fr,&sr)!=EulerStatus::Success) return false;
    double speed=::fmax(sl,sr);
    const auto& st=g.stencil;
    // Для линейных строк сложение коммутирует с проекцией. В базисе Роу
    // достаточно обработать единственный вектор диссипации на всё ребро.
    if (!st.weno_order) {
        double diss[5]={},df[5]={};
        if (!linear_split_slopes(g,edge,s,field,gas.normal,diss,df,speed)) return false;
        return finish_linear_split(g,s,gas,ul,ur,fl,fr,speed,diss,df,out);
    }
    EulerRoeBasis basis;
    if (euler_detail::build_roe_basis(g.dim,gas.left,gas.right,s.area,gas.normal,g.options.gamma,&basis)!=EulerStatus::Success) return false;
    Reader reader={g,field,s,basis,gas.normal,ResidualVariables::Characteristic};
    const double inverse_sound=1./basis.sound_speed;
    const auto project = [&](const double* u,double* w) {
        return euler_detail::project_characteristic(basis,gas.normal,g.options.gamma,basis.kinetic_energy(),u,w,inverse_sound)==EulerStatus::Success;
    };
    return general_characteristic_split(g,edge,s,ul,ur,fl,fr,speed,basis,reader,project,out);
}

// Записывает один поток в общий буфер рёбер и граничных площадок.
KOKKOS_INLINE_FUNCTION bool split_face(const FaceBatch& batch, Index face) {
    if (batch.is_boundary(face)) return batch.compute_boundary(face);
    if (!characteristic_flux(batch.geometry, face, batch.state, batch.flux[face])) return false;
    batch.save_speed(face);
    return true;
}
}}
