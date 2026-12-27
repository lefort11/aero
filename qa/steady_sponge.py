"""Установление к известному эталону sponge без вращения в 1D, 2D и 3D."""
import math
import shutil
from pathlib import Path

from mpi_common import (ROOT, backend_command, backend_modes, backend_parser, check_backend,
                        mpi_workspace, prepare_backends)
from mpi_fields import binary_snapshot
from mpi_geometry import run
from run import nodes
from viscosity import max_difference


def prepare(case, args, dim):
    """На периодической сетке сохраняет точное постоянное решение, затем меняет начальное поле."""
    mesh = ROOT / "qa/cases" / ("pulse_1d", "momentum_2d", "wave_3d")[dim-1]
    for name in ("grid.mesh", "bc.txt"):
        shutil.copyfile(mesh / name, case / name)
    shutil.copyfile(ROOT / "templates/implicit.txt", case / "implicit.txt")
    prepare_backends(case, args, run)
    (case / "main.txt").write_text(
        "mesh=grid.mesh\nbackend=cpu\nomp_threads=2\nreconstruction=first_order\n"
        "reconstruction_variables=characteristic\nriemann_solver=roe\ncfl=10\ntime_scheme=steady\n")
    (case / "gas.txt").write_text("gamma=1.4\n")
    velocity = ("ux", "uy", "uz")[:dim]
    variables = ",".join(("rho", *velocity, "p", "E"))
    (case / "output.txt").write_text("[state]\nfile=state.fields\nformat=binary\nlayout=global\n"
                                     f"variables={variables}\nevery_steps=1000\n")
    initial = case / "init.txt"
    initial.write_text("initial_type=formula\nrho=1.02\np=1.03\n" +
                       "".join(f"{k}={v}\n" for k, v in zip(velocity, (.021, -.014, .013))))
    run([args.aero.resolve(), f"--input={case}", f"--output={case / 'target'}",
         "main:time_scheme=euler", "main:final_time=0"])
    initial.write_text("initial_type=formula\nrho=1\np=1\n" + "".join(f"{k}=0\n" for k in velocity))
    # Встречные профили совпадают суммарно на периодических концах.
    # Частота меняется вдоль x и положительна во всех узлах. Без источника
    # исходное однородное поле тоже стационарно и останется неизменным.
    profiles = ["reference=fields", "path=target/state.fields", "layers=2"]
    for index, direction in enumerate((1, -1), 1):
        layer = ["shape=flat", f"axis={direction} 0 0", "origin=.5 0 0", "start=-1",
                 "thickness=1.5", "a=100", "epsilon=1e-4", "d=3"]
        profiles.extend(f"{index}.{entry}" for entry in layer)
    (case / "sponge.txt").write_text("\n".join(profiles) + "\n")
    return binary_snapshot(case / "target/state.fields")[1]


def solve(case, args, tag, mode, options):
    """Запускает один режим, проверяет сходимость и возвращает поле и число принятых грубых поправок."""
    gpu, mpi = mode
    ranks = 2 if mpi else 1
    output = case / f"{tag}-{ranks}-{int(gpu)}"
    command = [args.aero.resolve(), f"--input={case}", f"--output={output}",
               "main:sponge=on", "implicit:steady_max_steps=24", "implicit:steady_tol=1e-10", *options]
    log = run(backend_command(args, command, ranks, gpu, ["main:mesh=grid.mdec"]))
    check_backend(log, gpu, ranks=ranks)
    assert "Steady state converged" in log and "Sponge:" in log, log
    metadata, fields = binary_snapshot(output / "state.fields")
    assert metadata[3] > 0, log
    return fields, log.count("Steady multigrid: accepted")


def check_linear(case, args):
    """Проверяет равновесие диссипации ЛФ и источника initial для синусоиды плотности."""
    shutil.copyfile(ROOT / "qa/cases/linear_acoustic_1d/linear.txt", case / "linear.txt")
    (case / "init.txt").write_text("initial_type=formula\nrho=.01*sin(12*pi*x)\np=0\nux=0\n")
    (case / "sponge.txt").write_text("reference=initial\nshape=flat\naxis=0 0 1\nstart=-.5\n"
                                     "thickness=1\na=100\nepsilon=1e-4\nd=3\n")
    # Периодическое кольцо с шагом h. При c=1 и u=0 собственное значение
    # первой разности потоков ЛФ, делённой на объём, равно (1−cos(kh))/h.
    points = nodes(case / "grid.mesh", 1)
    h = points[1][0] - points[0][0]
    rate = -math.log(1.e-4)*4*100*.5**3
    k = 12*math.pi
    amplitude = .01*rate / (rate + (1.-math.cos(k*h))/h)
    expected = [amplitude*math.sin(k*x) for x, _, _ in points]
    options = ["main:Equations=Linear", "main:riemann_solver=lf", "implicit:jacobian_flux=lf",
               "implicit:local_time_step=auto", "implicit:preconditioner=csgs"]
    for mode in backend_modes(args, reference=True):
        fields, _ = solve(case, args, "linear", mode, options)
        error = max(abs(x-y) for x, y in zip(fields["rho"], expected))
        print(f"1D {mode} Linear error={error:.3g}", flush=True)
        assert error < 2.e-11, (mode, error)

    # В тонком слое ровно один узел из 96. Второй ранг участвует в обменах
    # с пустым локальным слоем. Постоянная равна значению initial в x=1/8.
    (case / "sponge.txt").write_text("reference=initial\nshape=flat\naxis=1 0 0\nstart=.12\n"
                                     "thickness=.01\na=1\nepsilon=1e-4\nd=3\n")
    for mode in backend_modes(args, reference=True):
        fields, _ = solve(case, args, "sparse", mode, options + ["main:cfl=10000"])
        error = max(abs(x+.01) for x in fields["rho"])
        print(f"1D {mode} sparse error={error:.3g}", flush=True)
        assert error < 2.e-9, (mode, error)


def check(case, args, dim):
    """Сравнивает все компоненты сошедшихся полей с точным решением, независимо от псевдошагов."""
    expected = prepare(case, args, dim)
    for mode in backend_modes(args, reference=True):
        for solver, stepping in (("bj", "off"), ("csgs", "on")):
            options = [f"implicit:preconditioner={solver}", f"implicit:local_time_step={stepping}",
                       "implicit:jacobian_update_every=3"]
            coarse = args.multigrid and stepping == "on"
            if coarse:
                options.append("implicit:steady_multigrid=on")
            fields, accepted = solve(case, args, solver, mode, options)
            error = max_difference(fields, expected)
            print(f"{dim}D {mode} {solver} error={error:.3g}, coarse={accepted}", flush=True)
            assert error < 2.e-10, (dim, mode, solver, error)
            if coarse:
                assert accepted > 0, (dim, mode, solver)
    if dim == 1:
        check_linear(case, args)


if __name__ == "__main__":
    parser = backend_parser(__doc__)
    parser.add_argument("--multigrid", action="store_true")
    arguments = parser.parse_args()
    for dimension in (1, 2, 3):
        with mpi_workspace("steady-sponge-") as directory:
            check(Path(directory), arguments, dimension)
