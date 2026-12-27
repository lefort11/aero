"""Проверяет шаг из состояния покоя, поля газа, моды PG и поправки multigrid с Turkel."""

import math
from pathlib import Path
import re
import shutil

import measurements
from local_step_neighbors import prepare
from mpi_common import ROOT, backend_parser, mpi_workspace, prepare_backends, report_rows
from mpi_fields import binary_snapshot
from mpi_geometry import run, sparse_line
from viscosity import max_difference


def check_stop(log, converged=False):
    """Проверяет причину остановки в log и достижение допуска Ньютона на каждом принятом шаге."""
    expected = "Steady state converged" if converged else "pseudo-step limit reached before convergence"
    if expected not in log or "[TOLERANCE NOT MET]" in log or "[ITERATION LIMIT]" in log:
        raise AssertionError(log)


def check_multigrid(log, require_decrease):
    """Проверяет все пробы в журнале log и при require_decrease требует принятия хотя бы одной."""
    rows = re.findall(r"Steady multigrid: (accepted|skipped), .*?spatial residual = (\S+) -> ([^,\s]+)", log)
    if not rows or (require_decrease and not any(status == "accepted" for status, *_ in rows)):
        raise AssertionError(log)
    for status, before, after in rows:
        if not measurements.compare(float(after), "<" if status == "accepted" else "==", float(before)):
            raise AssertionError(log)


def solve(case, args, label, flux, method, *, mode="on", scheme="first_order", delta="global",
          backend="cpu", multigrid=False, split=False):
    """Выполняет три шага выбранной схемы и возвращает первый dt_min и поля из каталога label."""
    mpi = backend == "mpi"
    command = [args.mpiexec, "-n", "2"] if mpi else []
    command += [args.aero, f"--input={case}", f"--output={case / label}",
                "main:mesh=grid.mdec" if mpi else "main:mesh=grid.mesh",
                "main:backend=gpu" if backend == "gpu" else "main:backend=cpu",
                "gas:mach_inf=.05", "main:turkel=off" if mode == "off" else "main:turkel=on",
                f"main:riemann_solver={flux}", f"implicit:jacobian_flux={flux}",
                f"main:cfl_method={method}", f"main:reconstruction={scheme}",
                "implicit:local_time_step=auto", "implicit:newton_without_predictor=on",
                "implicit:steady_max_steps=3", "implicit:steady_tol=1e-14"]
    if multigrid:
        command.append("implicit:steady_multigrid=on")
    if mode == "identity":
        command.append("main:turkel_min_mach=1")
    pg = scheme in ("ebrpg3", "ebrpg5")
    if split:
        command.append("main:reconstruction_variables=characteristic_flux")
    if pg:
        command.append(f"scheme:pg_delta_mode={delta}")
    # Останавливаем все варианты на одном слое, чтобы сравнение полей не зависело от сходимости.
    log = run(command, success=False)
    check_stop(log)
    if mode == "on" and ("turkel = on" not in log or "turkel_min_mach = 0.05" not in log):
        raise AssertionError(log)
    rows = list(report_rows(log, r"^dt_min = (\S+)\s+dt_max = (\S+)"))
    if [step for step, *_ in rows] != ["1", "2", "3"]:
        raise AssertionError(log)
    first, largest = map(float, rows[0][1:])
    if pg:
        if "PG Newton:" not in log or "PG LTS:" not in log or (delta == "local" and largest <= first):
            raise AssertionError(log)
    if multigrid:
        check_multigrid(log, pg and delta == "global")
    header, fields = binary_snapshot(case / label / "final.fields")
    if header[3] != 3 or set(fields) != {"rho", "ux", "p"} or any(
            len(values) != 33 or not all(map(math.isfinite, values)) for values in fields.values()):
        raise AssertionError(label)
    return first, fields


def compare(case, args, name, flux, method, **options):
    """Сравнивает поля одного сценария name на доступных исполнителях и возвращает результат CPU."""
    result = solve(case, args, name, flux, method, **options)
    for backend in ("gpu", "mpi"):
        if not getattr(args, backend) or (backend == "mpi" and options.get("multigrid")):
            continue
        _, fields = solve(case, args, name + backend, flux, method, backend=backend, **options)
        error = max_difference(result[1], fields)
        if measurements.error_exceeds(error, 1.e-8):
            raise AssertionError(f"{name} {backend}: расхождение полей {error:g}")
        print(f"PASS {name} {backend}, max difference {error:.3g}")
    return result


def check_prediction(case, args):
    """Проверяет общий шаг с предиктором на смешанной сетке 2D и сверяет поля доступных исполнителей."""
    case.mkdir()
    prepare(case)
    shutil.copyfile(ROOT / "qa/cases/pg_mixed_2d/grid.mesh", case / "grid.mesh")
    shutil.copyfile(ROOT / "qa/cases/linear_acoustic_2d/bc.txt", case / "bc.txt")
    (case / "init.txt").write_text(
        "initial_type=formula\nrho=1+.001*sin(2*pi*(x+y))\np=1+.001*sin(2*pi*(x+y))\nux=.02\nuy=.015\n")
    (case / "output.txt").write_text(
        "[final]\nfile=final.fields\nvariables=rho,ux,uy,p\nevery_steps=3\nformat=binary\nlayout=global\n")
    if args.gpu:
        (case / "gpu.txt").write_text(f"devices={args.device}\n")
    for scheme in (["ebr3", "ebrpg5"] if args.pg else ["ebr3"]):
        for backend in (["cpu", "gpu"] if args.gpu else ["cpu"]):
            folder = case / (scheme + backend)
            command = [args.aero, f"--input={case}", f"--output={folder}", f"main:backend={backend}",
                       "main:turkel=on", "gas:mach_inf=.05", f"main:reconstruction={scheme}",
                       "main:riemann_solver=roe", "implicit:jacobian_flux=roe", "implicit:simplified_jacobian=on",
                       "implicit:local_time_step=off", "implicit:newton_without_predictor=off",
                       "implicit:steady_max_steps=3", "implicit:steady_tol=1e-14"]
            if scheme == "ebrpg5":
                command.append("scheme:pg_delta=.025")
            log = run(command, success=False)
            check_stop(log)
            header, fields = binary_snapshot(folder / "final.fields")
            if header[0] != 2 or header[3] != 3 or not all(math.isfinite(x) for v in fields.values() for x in v):
                raise AssertionError(log)
            if backend == "cpu":
                reference = fields
            elif measurements.error_exceeds(max_difference(reference, fields), 1.e-8):
                raise AssertionError(f"{scheme}: различаются поля CPU и GPU в 2D")


def check_cfl(case, args, flux, method, scheme="first_order"):
    """Сверяет шаг из состояния покоя и предел β=1 для обычного или расщеплённого потока."""
    split = scheme != "first_order"
    label = scheme + "-" + flux
    options = dict(scheme=scheme, split=split)
    dt0, ordinary = solve(case, args, label + "off", flux, method, mode="off", **options)
    dt1, identity = solve(case, args, label + "identity", flux, method, mode="identity", **options)
    dt, fields = compare(case, args, label, flux, method, **options)
    if dt0 != dt1 or max_difference(ordinary, identity) or not max_difference(ordinary, fields):
        raise AssertionError(f"{label}: неверный предел β=1 или переключатель не влияет на поля")
    if not measurements.isclose(dt / dt0, 20., rel_tol=2.e-6):
        raise AssertionError(f"{label}: при u=0 ожидался рост шага в 1/β раз, получено {dt/dt0:g}")


def main():
    """Создаёт линию с постоянным p/ρ, проверяет масштаб CFL, предел β=1 и сходимость LF."""
    parser = backend_parser(__doc__, single_device=True)
    parser.add_argument("--multigrid", action="store_true")
    parser.add_argument("--pg", action="store_true")
    args = parser.parse_args()
    with mpi_workspace("turkel-") as work:
        case = Path(work)
        prepare(case)
        sparse_line(case / "grid.mesh", 33)
        (case / "init.txt").write_text("initial_type=formula\nrho=1+.001*x\np=1+.001*x\nux=0\n")
        prepare_backends(case, args, run)
        for flux, method in (("roe", "spectral"), ("lf", "height")):
            check_cfl(case, args, flux, method)
            for scheme in ("ebr5", "weno3", "weno5", "mp5", "MPWENO5"):
                check_cfl(case, args, flux, "spectral", scheme)
        if args.multigrid:
            compare(case, args, "multigrid", "lf", "height", multigrid=True)
            compare(case, args, "split-multigrid", "roe", "spectral", scheme="ebr5", split=True, multigrid=True)
        if args.pg:
            for scheme in ("ebrpg3", "ebrpg5"):
                for delta in ("global", "local"):
                    compare(case, args, scheme + delta, "lf", "height", scheme=scheme, delta=delta,
                            multigrid=args.multigrid)
        log = run([args.aero, f"--input={case}", f"--output={case / 'convergence'}",
                   "main:turkel=on", "main:turkel_min_mach=.05", "main:cfl=5",
                   "implicit:local_time_step=on", "implicit:newton_without_predictor=on",
                   "implicit:steady_max_steps=100", "implicit:steady_tol=1e-4"])
        check_stop(log, converged=True)
        check_prediction(case / "mixed", args)
        print("PASS Turkel CFL, beta=1, steady convergence and 2D predictor")


if __name__ == "__main__":
    main()
