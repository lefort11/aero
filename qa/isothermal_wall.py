"""Контроль температуры в поворотном секторе и на разных стенках скользящих блоков."""
from pathlib import Path
import shutil

from mpi_common import ROOT, backend_modes, backend_parser, mpi_workspace
from mpi_geometry import run
from petrovgalerkin import prepare as prepare_pg
from rotation_sector_sa import verify
from rotation_turbulence import check_case
from viscosity import check_isothermal, solve


def heat_exchange(case, args):
    """Один шаг Эйлера без движения газа. Соседи горячей и холодной стенок меняют энергию в разные стороны."""
    case.mkdir()
    shutil.copyfile(ROOT / "qa/cases/sod_1d/grid.mesh", case / "grid.mesh")
    (case / "main.txt").write_text("mesh=grid.mesh\nbackend=cpu\nviscosity=normal\nreconstruction=first_order\n"
                                   "reconstruction_variables=characteristic\nriemann_solver=lf\nupw_coeff=0\n"
                                   "time_scheme=euler\nfinal_time=1e-6\ncfl=.4\n")
    (case / "gpu.txt").write_text("devices=0\n")
    (case / "bc.txt").write_text("[xmin]\nbc_type isothermal_wall\nT 1.1\n[xmax]\nbc_type isothermal_wall\nT .9\n")
    (case / "gas.txt").write_text("gamma=1.4\nmach=.5\nreynolds=20\nprandtl=.72\nt_amb=300\n")
    (case / "init.txt").write_text("initial_type=formula\nrho=1\np=1/(1.4*.5^2)\nux=0\n")
    (case / "output.txt").write_text("[state]\nfile=state.fields\nformat=binary\nlayout=global\n"
                                     "every_steps=1000\nvariables=primary\n")
    if args.mpi:
        run([args.meshdec.resolve(), case / "grid.mesh", case / "grid.mdec", "--target-ranks=2", "--compress"])
    for gpu, mpi in backend_modes(args, reference=True):
        data = solve(case, args, f"heat-{gpu}-{mpi}", gpu, mpi)
        check_isothermal(data, [0], .5, 1.1)
        check_isothermal(data, [-1], .5, .9)
        assert data["E"][1] > data["E"][2] > data["E"][-2]


def polynomial_wall(case, args):
    """Проверяет восстановление по старшим модам PG на неподвижной и вращающейся стенках DOPRI5."""
    prepare_pg(case, args)
    (case / "bc.txt").write_text("[xmin,xmax,ymin,ymax]\nbc_type isothermal_wall\nT .39\n")
    (case / "init.txt").write_text("initial_type=formula\nrho=1\nux=.22\nuy=-.11\np=1\n")
    (case / "gas.txt").write_text("gamma=1.4\np_inf=1\nmach=.5\nreynolds=80\nprandtl=.72\nt_amb=300\n")
    (case / "rotation.txt").write_text("axis=0 0 1\ncenter=.5 .5 0\nomega=.4\n")
    (case / "output.txt").write_text("[final]\nfile=state.fields\nformat=binary\nlayout=global\n"
                                     "every_steps=1000\nvariables=primary\n")
    nodes = [i for i in range(49) if i % 7 in (0, 6) or i // 7 in (0, 6)]
    for rotation in (("off",) if args.static_only else ("off", "on")):
        options = ["main:Equations=Euler", "main:exact_solution=off", f"main:rotation={rotation}",
                   "main:time_scheme=dopri5", "main:viscosity=normal", "main:final_time=.001", "main:cfl=.05"]
        for gpu, mpi in backend_modes(args, reference=True):
            data = solve(case, args, f"pg-{rotation}-{gpu}-{mpi}", gpu, mpi, options)
            check_isothermal(data, nodes, .5, .39)


def main():
    """Проверяет базовую задачу с SA и все доступные режимы вращения на выбранных исполнителях."""
    parser = backend_parser(__doc__)
    parser.add_argument("--static-only", action="store_true", help="Сборка без rotation")
    parser.add_argument("--pg", action="store_true", help="Проверять DOPRI5 на сетке PG")
    args = parser.parse_args()
    with mpi_workspace("isothermal-") as directory:
        root = Path(directory)
        heat_exchange(root / "heat", args)
        if args.pg:
            polynomial_wall(root / "pg", args)
        # T/T_amb в исходном невозмущённом газе равно 0.126 и 0.35 соответственно.
        verify(args, root / "sector", 3, ratio=.14)
        if not args.static_only:
            for dim in (2, 3):
                folder = root / str(dim)
                folder.mkdir()
                check_case(args, folder, True, dim, {"rotor": .39, "stator": .32})


if __name__ == "__main__":
    main()
