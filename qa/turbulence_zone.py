"""Проверка неподвижной зоны LES/DDES на периодической 3D-сетке."""

import math
from pathlib import Path

import measurements
from mpi_common import backend_parser, mpi_workspace
from mpi_geometry import run
from turbulence import configure
from viscosity import compare_backends, max_difference, solve

FULL = "X>-0.02&&X<60&&sqrt(Y*Y+Z*Z)<8+8*X/35"
PART = "X<0.5 && sqrt(Y*Y+Z*Z)<0.6+X/4"
ENABLED = ("main:upw_coeff=.3", "scheme:mp6_hybrid=.6", "scheme:mpweno_ad_corr=on")
DISABLED = ("main:upw_coeff=1", "scheme:mp6_hybrid=0", "scheme:mpweno_ad_corr=off")
STEP = ("main:final_time=.001", "main:time_scheme=euler", "scheme:stencil_geometry=ijk")


def compare(left, right, name):
    """Сравниваем все поля одной сборки, включая рабочую вязкость SA при DDES."""
    error = max_difference(left, right)
    assert measurements.error_below(error, 2.e-13), (name, error)


def check_filter(case, args, coords):
    """В начальном поле схема переноса ещё не влияет на сравнение узловых масштабов."""
    init = ("main:final_time=0",)
    volume = solve(case, args, "vol", options=(*init, "turbulence:subgridscale=vol"))
    # На шве 1 и 0 расчётное значение относится к копии с меньшим номером.
    inside = [x % 1 < .5 and math.hypot(y % 1, z % 1) < .6 + (x % 1)/4 for x, y, z in coords]
    for scale in ("Delta_omega", "Delta_omega_tilde", "sla"):
        opts = (*init, f"turbulence:subgridscale={scale}")
        full = solve(case, args, scale, options=opts)
        expected = [a if keep else b for a, b, keep in zip(full["nut"], volume["nut"], inside)]
        mixed = solve(case, args, scale+"-part", options=(*opts, "turbulence:zone="+PART))
        compare({"nut": expected}, {"nut": mixed["nut"]}, scale)
        assert max_difference(full, mixed) > 1.e-9 and max_difference(volume, mixed) > 1.e-9
    for formula in ("sqrt(X", "t>0", "sqrt(-1)"):
        log = run([args.aero.resolve(), f"--input={case}", f"--output={case/'bad'}",
                   "turbulence:zone="+formula], success=False)
        assert "turbulence.txt (zone)" in log, log


def check_edges(case, args, coords):
    """Единственный внутренний узел не образует ни одного целиком внутреннего ребра."""
    isolated = "turbulence:zone=X==.5&&Y==.5&&Z==.5"
    for scheme, variables in (("mpweno5", "characteristic"), ("mpweno5", "characteristic_flux"),
                              ("mp5", "flux"), ("ebr5", "characteristic_flux"), ("ebr3", "flux")):
        name = scheme+"-"+variables
        opts = (*STEP, f"main:reconstruction={scheme}", f"main:reconstruction_variables={variables}",
                "turbulence:subgridscale=max")
        external = solve(case, args, name+"-off", options=(*opts, *DISABLED))
        single = solve(case, args, name+"-single", options=(*opts, *ENABLED, isolated))
        compare(external, single, name)
        normal = solve(case, args, name+"-on", options=(*opts, *ENABLED))
        assert max_difference(normal, single) > 1.e-9, name
        # У внутренних узлов вдали от границы и у всех внешних узлов за один
        # шаг Euler поток совпадает с соответствующим однородным расчётом.
        slab = solve(case, args, name+"-slab", options=(*opts, *ENABLED, "turbulence:zone=x<.5"))
        for i, (x, _, _) in enumerate(coords):
            if .1 < x < .4 or .5 <= x < 1:
                reference = normal if x < .5 else external
                for field in ("rho", "ux", "uy", "uz", "p"):
                    assert abs(slab[field][i]-reference[field][i]) < 2.e-13, (name, field, i)


def check_wall_grid(case, args, coords):
    """Без склейки на CPU и GPU хранятся общие центры только для внутренних строк."""
    (case/"bc.txt").write_text("".join(f"[{axis}{end}]\nbc_type adiabatic_wall\n"
                                      for axis in "xyz" for end in ("min", "max")))
    (case/"turbulence.txt").write_text("model=LES\nles_eq=Sigma\nsubgridscale=sla\n")
    initial = ("main:final_time=0",)
    normal = solve(case, args, "wall-sla", options=initial)
    volume = solve(case, args, "wall-vol", options=(*initial, "turbulence:subgridscale=vol"))
    # Строгое неравенство исключает плоскость x=0.5. Внешний ряд участвует в VTM.
    options = (*initial, "turbulence:zone=abs(x-0.25)<.25")
    mixed = solve(case, args, "wall-mixed", options=options)
    expected = [normal["nut"][i] if 0 < x < .5 else volume["nut"][i] for i, (x, _, _) in enumerate(coords)]
    compare({"nut": expected}, {"nut": mixed["nut"]}, "wall")
    compare_backends(case, args, "wall-mixed", mixed, options)


def check_viscous_ddes(case, args, scheme):
    """При Re=20 контролируем сходимость Ньютона до сравнения полей двух шагов BDF1."""
    opts = (*scheme, *ENABLED, "main:time_scheme=bdf1", "gas:reynolds=20", "main:report_every=1",
            "main:cfl=.05", "main:final_time=2e-5")
    name = "ddes-viscous"
    fields = solve(case, args, name, options=opts)
    compare_backends(case, args, name, fields, opts)
    for path in case.glob(name+"*/aero.log"):
        log = path.read_text(errors="replace")
        assert "ITERATION LIMIT" not in log and "Completed 2 steps" in log, log


def check_models(case, args):
    """Проверяем чтение файла, верхний регистр координат, RANS и оба замыкания."""
    coords = configure(case, args, 3)
    (case/"init.txt").write_text("initial_type=formula\nrho=1+.1*sin(4*pi*z)\np=2+.1*cos(2*pi*x)\n"
                                 "ux=.4+.2*sin(2*pi*y)\nuy=.11*sin(2*pi*x)\nuz=.07*sin(2*pi*z)+.02*sin(2*pi*y)\n")
    model = case/"turbulence.txt"
    (case/"output.txt").write_text("[flow]\nfile=state.fields\nformat=binary\nlayout=global\n"
                                   "every_time=.001\nvariables=primary,turbulence\n")
    model.write_text("model=LES\nles_eq=Sigma\nsubgridscale=sla\n")
    check_filter(case, args, coords)
    check_edges(case, args, coords)
    for kind, settings in (("LES", "les_eq=Sigma"), ("DDES", "rans_eq=SA\nnut_nu_amb=.21\nsa_high_order=on"),
                           ("RANS", "rans_eq=SA\nnut_nu_amb=.21")):
        text = f"model={kind}\n{settings}\n"
        if kind != "RANS":
            text += "subgridscale=sla\n"
        scheme = ("main:reconstruction=mpweno5", "main:riemann_solver=roe", "scheme:stencil_geometry=ijk")
        options = (*scheme, "main:final_time=.002", "gas:reynolds=1000",
                   "main:time_scheme="+("bdf1" if kind=="DDES" else "ssprk3"))
        model.write_text(text)
        plain = solve(case, args, kind+"-plain", options=(*options, *ENABLED))
        if kind == "RANS":
            ignored = solve(case, args, "ignored", options=(*options, *ENABLED, "turbulence:zone=0"))
            compare(plain, ignored, kind)
            continue
        model.write_text(text+"zone = "+FULL+"\n")
        compare(plain, solve(case, args, kind+"-full", options=(*options, *ENABLED)), kind)
        model.write_text(text)
        static = solve(case, args, kind+"-static", options=(*options, *DISABLED, "turbulence:subgridscale=vol"))
        empty = solve(case, args, kind+"-empty", options=(*options, *ENABLED, "turbulence:zone=0"))
        compare(static, empty, kind)
        model.write_text(text+"zone = "+PART+"\n")
        mixed = solve(case, args, kind+"-partial", options=(*options, *ENABLED))
        assert min(max_difference(mixed, ref) for ref in (plain, static)) > 1.e-9
        compare_backends(case, args, kind+"-partial", mixed, (*options, *ENABLED))
        if kind == "DDES":
            check_viscous_ddes(case, args, scheme)
    check_wall_grid(case, args, coords)


if __name__ == "__main__":
    with mpi_workspace("turbulence-zone-") as directory:
        check_models(Path(directory), backend_parser(__doc__).parse_args())
    print("LES/DDES zone checks passed")
