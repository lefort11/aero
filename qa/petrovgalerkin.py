"""Проверки разреженной PG на периодической смешанной сетке, стенках и при восстановлении BDF2."""
from itertools import chain, product
from unittest.mock import patch
import os
import math
from pathlib import Path
import re
import shutil
import struct

from mpi_common import (ROOT, backend_command, backend_modes, backend_parser, check_backend,
                        mpi_workspace, prepare_backends)
from mpi_fields import binary_snapshot
from run import execute


def prepare(folder, args):
    """Собирает акустическую задачу из проверенных формул и сетки с треугольниками и четырёхугольниками."""
    cases = ROOT / "qa" / "cases"
    folder.mkdir()
    shutil.copyfile(cases / "pg_mixed_2d/grid.mesh", folder / "grid.mesh")
    for name in ("init", "exact", "linear", "gas", "bc"):
        path = cases / "linear_acoustic_2d" / (name + ".txt")
        shutil.copyfile(path, folder / path.name)
    shutil.copyfile(ROOT / "templates/implicit.txt", folder / "implicit.txt")
    (folder / "main.txt").write_text(
        "mesh=grid.mesh\nEquations=Linear\nexact_solution=formula\nreconstruction=ebrpg3\n"
        "reconstruction_variables=characteristic\nriemann_solver=roe\nbackend=cpu\n"
        "omp_threads=1\ntime_scheme=ssprk3\ncfl=.25\nfinal_time=.025\nreport_every=0\n")
    (folder / "scheme.txt").write_text("pg_delta=.025\n")
    (folder / "output.txt").write_text(
        "[final]\nfile=final.fields\nformat=binary\nlayout=global\nevery_time=.025\n"
        "variables=rho,ux,uy,p,E,dp_dt,p_prime\n")
    prepare_backends(folder, args, execute)


def check_report(log, time, local=False):
    """Проверяет единый формат Aero и отсутствие повторов заголовка принятого шага между рангами."""
    numbers = re.findall(r"(?m)^STEP (\d+)  \|  " + time.upper() + r"\s", log)
    if not numbers or len(set(numbers)) != len(numbers) or "PG step =" in log:
        raise AssertionError(log)
    expected = ["Domain integral", "Energy         RMS(", "CFL = "]
    if time in ("bdf1", "bdf2", "steady"):
        expected += ["Newton         ", "BiCGSTAB       "]
    if time == "steady":
        expected += ["Steady         ", "target = "]
    if local:
        expected += ["dt_min = ", "dt_max = ", "RMS(delta E", "LTS edge ratio"]
    for report in re.split(r"(?m)^STEP ", log)[1:]:
        if any(name not in report for name in expected):
            raise AssertionError(report)
        if local:
            probe = re.search(r"LTS probe +node = 8 +dt = (\S+)", report)
            if not probe or not float(probe[1]) > 0.:
                raise AssertionError(report)


def check_gpu_plan(log, mpi, implicit, stages=False):
    """Проверяет сумму плана PG в ГБ и отдельный вклад каждого ранга в байтах."""
    if mpi:
        rows = re.findall(r"MPI GPU fit: rank (\d+).*?required_bytes (\d+) .*?reserved pg_bytes (\d+)", log)
        if {r for r, _, _ in rows} != {"0", "1"} or any(not 0 < int(pg) <= int(total) for _, total, pg in rows):
            raise AssertionError(log)
        return
    plans = [row for row in log.splitlines() if row.startswith("GPU memory plan:")]
    if len(plans) != 1:
        raise AssertionError(log)
    def amount(name):
        """Переводит размер из строки плана в байты с учётом округления до 10⁻⁶ ГБ."""
        match = re.search(r"\b" + name + r" ([0-9.]+) GB", plans[0])
        if not match:
            raise AssertionError(plans[0])
        return round(float(match[1]) * 1.e9)
    parts = ("sparse operator", "interpolation and gather", "modal workspace", "auxiliary")
    if amount("sparse operator") <= 0 or abs(sum(map(amount, parts)) - amount("PG")) > 2500:
        raise AssertionError(plans[0])
    if (amount("modal workspace") > 0) != (implicit or stages):
        raise AssertionError(plans[0])
    native = ("resident arrays", "implicit workspace", "multigrid") if implicit else ()
    if abs(amount("PG") + sum(map(amount, native)) - amount("total")) > 2500:
        raise AssertionError(plans[0])


def check_pg_budget(args, case, out, options):
    """Проверяет отказ до загрузки матрицы PG при бюджете лишь на базовые данные сетки из 49 узлов."""
    out.mkdir()
    (out / "control.txt").write_text("STOP\n")
    command = [args.aero, f"--input={case}", f"--output={out}", *options, "main:mpi_gpu_memory_mib=.25"]
    try:
        execute(backend_command(args, command, 1, True, []))
    except ValueError as error:
        log = str(error)
        check_gpu_plan(log, False, True)
        if ("Insufficient GPU memory" not in log or "PG sparse operator ready" in log
                or "STEP 1 " in log or "budget 0.000262 GB" not in log):
            raise AssertionError(log) from error
        return
    raise AssertionError("PG accepted a GPU budget below the size of its sparse operator")


def solve(args, case, result, scheme, time, gpu=False, mpi=False, options=(), expected_max=None,
          expect_reduction=False):
    """Проверяет фактический выбор модального оператора, лимит адресов и корректность итогового файла."""
    command = [args.aero, f"--input={case}", f"--output={result}", "main:reconstruction=" + scheme,
               "main:time_scheme=" + time, *options]
    ranks = 2 if mpi else 1
    log = execute(backend_command(args, command, ranks, gpu, ["main:mesh=grid.mdec"]))
    check_backend(log, gpu, ranks=ranks)
    if gpu:
        implicit = time in ("bdf1", "bdf2", "steady")
        check_gpu_plan(log, mpi, implicit, stages=not implicit and "main:Equations=Euler" in options)
    if "main:report_every=1" in options:
        check_report(log, time)
    elif re.search(r"(?m)^STEP ", log):
        raise AssertionError("Unexpected report with report_every=0")
    info = re.search(r"PG degree = (\d+).*groups = (\d+).*modes = (\d+).*max addresses = (\d+)", log)
    if not info or int(info[1]) != int(scheme[-1]) or int(info[2]) >= int(info[3]):
        raise AssertionError(log)
    warnings = re.findall(r"WARNING: PG maximum addresses per row = (\d+) exceeds (\d+)", log)
    if warnings != ([(info[4], "12")] if int(info[4]) > 12 else []):
        raise AssertionError(log)
    if expected_max is not None and int(info[4]) != expected_max:
        raise AssertionError(log)
    if "scheme:pg_delta_mode=local" in options:
        span = re.search(r"PG local pg_delta: min = (\S+) +max = (\S+)", log)
        if not span or not 0 < float(span[1]) < float(span[2]) <= .025:
            raise AssertionError(log)
    if expect_reduction:
        shift = re.search(r"PG automatic pg_delta: initial = (\S+) +halvings = (\d+) +selected = (\S+)", log)
        if not shift or int(shift[2]) < 1 or not 0 < float(shift[3]) < float(shift[1]):
            raise AssertionError(log)
    path = next(result.glob("resumed-*/final.fields")) if "--recover" in options else result / "final.fields"
    (dim, _, counts, steps, _), fields = binary_snapshot(path)
    if dim != 2 or counts[0] != 49 or steps < 1:
        raise AssertionError(log)
    if not all(math.isfinite(x) for column in fields.values() for x in column):
        raise AssertionError("Nonfinite PG fields")
    return fields


def compare(actual, expected):
    """Сравнивает все компоненты в исходной нумерации, включая периодические копии."""
    difference = max(abs(a - b) for key in expected for a, b in zip(actual[key], expected[key]))
    if difference > 1.e-10:
        raise AssertionError(f"PG field difference {difference}")


def local_dimensions(args, root):
    """Проверяет локальный перенос в 1D и равновесие у неплоской стенки на смешанной сетке 3D."""
    cases = ROOT / "qa" / "cases"
    # Храним настройки устройств рядом с копиями входов в рабочем каталоге.
    acoustic = shutil.copytree(cases / "linear_acoustic_1d", root / "acoustic1d")
    shutil.copyfile(cases / "pulse_1d/grid.mesh", acoustic / "grid.mesh")
    case = root / "wall3d"
    case.mkdir()
    shutil.copyfile(cases / "mixed_3d/grid.mesh", case / "grid.mesh")
    shutil.copyfile(cases / "linear_acoustic_3d/gas.txt", case / "gas.txt")
    (case / "main.txt").write_text(
        "mesh=grid.mesh\nEquations=Euler\nexact_solution=formula\nreconstruction=ebrpg3\n"
        "reconstruction_variables=characteristic\nriemann_solver=roe\ntime_scheme=ssprk3\n"
        "cfl=.25\nfinal_time=.0002\nbackend=cpu\nomp_threads=1\nreport_every=0\n")
    (case / "bc.txt").write_text("[outer,wall]\nbc_type novisc_wall\n")
    constant = "rho=1\nux=0\nuy=0\nuz=0\np=1\n"
    (case / "init.txt").write_text("initial_type=formula\n" + constant)
    (case / "exact.txt").write_text(constant)
    if args.gpu:
        for folder in (acoustic, case):
            shutil.copyfile(root / "case/gpu.txt", folder / "gpu.txt")
    for scheme, method in (("ebrpg3", "ssprk3"), ("ebrpg5", "dopri5")):
        for dim, source in ((1, acoustic), (3, case)):
            for gpu in ([False, True] if args.gpu else [False]):
                out = root / f"local-{dim}d-{scheme}-gpu{int(gpu)}"
                command = [args.aero, f"--input={source}", f"--output={out}", "main:mesh=grid.mesh",
                           "scheme:pg_delta_mode=local", f"main:reconstruction={scheme}",
                           f"main:time_scheme={method}", "main:final_time=.0002"]
                log = execute(backend_command(args, command, 1, gpu))
                check_backend(log, gpu, ranks=1)
                if gpu and dim == 3:
                    check_gpu_plan(log, False, False, stages=True)
                text = (out / "sol_error.txt").read_text()
                errors = re.findall(r"(?m)^(?:rho|ux|uy|uz|p|E) \S+ (\S+)", text)
                if len(errors) < dim + 3 or not all(abs(float(e)) < 1.e-8 for e in errors):
                    raise AssertionError(text)


def inclined_layer(args, case, root):
    """Проверяет первый шаг PG3 и PG5 с автоматическим сдвигом на наклонной смешанной сетке со стенками."""
    layer = root / "layer"
    shutil.copytree(case, layer, ignore=shutil.ignore_patterns("*.mdec"))
    mesh = layer / "grid.mesh"
    lines = mesh.read_text().splitlines()
    x = [float(v) for v in lines[3].split()[1:]]
    y = [float(v) for v in lines[4].split()[1:]]
    lines[4] = "Y " + " ".join(str(.5*a + b/256) for a, b in zip(x, y))
    mesh.write_text("\n".join(lines) + "\n")
    (layer / "scheme.txt").write_text("pg_max_addresses=0\n")
    for scheme in ("ebrpg3", "ebrpg5"):
        options = ("main:final_time=1e-6",)
        reference = solve(args, layer, root / (scheme + "-layer"), scheme, "ssprk3",
                          options=options, expect_reduction=True)
        if args.gpu:
            compare(solve(args, layer, root / (scheme + "-layer-gpu"), scheme, "ssprk3",
                          gpu=True, options=options, expect_reduction=True), reference)


def implicit_trial(args, case, out, gpu, mpi, options):
    """Возвращает журнал реальных итераций и итоговые поля с проверкой исполнителя Ньютона."""
    ranks = 2 if mpi else 1
    command = [args.aero, f"--input={case}", f"--output={out}", "main:report_every=1", *options]
    log = execute(backend_command(args, command, ranks, gpu, ["main:mesh=grid.mdec"]))
    check_backend(log, gpu, ranks=ranks)
    if "PG Newton: backend = " + ("GPU" if gpu else "CPU") not in log:
        raise AssertionError(log)
    if ("PG wall groups = separate" in log) != ("scheme:pg_separate_wall_groups=on" in options):
        raise AssertionError(log)
    if ("PG viscosity: SIPG" in log) != ("scheme:pg_viscosity=sipg" in options):
        raise AssertionError(log)
    path = next(out.glob("resumed-*/final.fields")) if "--recover" in options else out / "final.fields"
    fields = binary_snapshot(path)[1]
    if not all(math.isfinite(x) for column in fields.values() for x in column):
        raise AssertionError(log)
    return log, fields


def adaptive_jv(args, case, root):
    """Проверяет выбор адаптивной разности и её использование в BiCGSTAB на смешанной сетке."""
    for scheme, method, jv in (("ebrpg3", "bdf1", "adaptive_central"),
                               ("ebrpg5", "bdf2", "adaptive_forward")):
        options = [f"main:reconstruction={scheme}", f"main:time_scheme={method}",
                   f"implicit:pg_jv={jv}", "implicit:newton_without_predictor=on",
                   "implicit:solver_tol=1e-2", "scheme:pg_delta_mode=local"]
        for gpu, mpi in backend_modes(args, reference=True):
            folder = root / f"{jv}-{scheme}-{int(gpu)}-{int(mpi)}"
            log, _ = implicit_trial(args, case, folder, gpu, mpi, options)
            if f"Jv = {jv}" not in log or not re.search(r"BiCGSTAB = [1-9]", log):
                raise AssertionError(log)


def mode_preconditioner(args, case, root):
    """Сравнивает все исполнители при независимой настройке средних и мод на сетке с периодикой."""
    for scheme, method, mode in (("ebrpg3", "bdf1", "global"), ("ebrpg5", "bdf2", "local")):
        options = [f"main:reconstruction={scheme}", f"main:time_scheme={method}",
                   f"scheme:pg_delta_mode={mode}", "implicit:jacobian_flux=LF",
                   "implicit:preconditioner=CSGS", "implicit:pg_mode_preconditioner=lf_diagonal",
                   "implicit:newton_without_predictor=on"]
        reference = None
        for gpu, mpi in backend_modes(args, reference=True):
            folder = root / f"mode-diagonal-{scheme}-{int(gpu)}-{int(mpi)}"
            log, fields = implicit_trial(args, case, folder, gpu, mpi, options)
            if ("mean preconditioner = CSGS, mode preconditioner = lf_diagonal" not in log
                    or not re.search(r"BiCGSTAB = [1-9]", log)):
                raise AssertionError(log)
            if reference is None:
                reference = fields
            else:
                compare(fields, reference)


def recover_limited_modes(args, layer, out, gpu, options):
    """Проверяет восстановление out со штатным ограничителем low на исполнителе gpu."""
    (out / "control.txt").write_text("STOP\n")
    trial = [*options, "main:stabilization=low", "--recover"]
    log, fields = implicit_trial(args, layer, out, gpu, False, trial)
    if not re.search(r"PG limited groups at recovery = [1-9]", log) or "STEP 2 " not in log:
        raise AssertionError(log)
    if min(fields["rho"]) <= 0. or min(fields["p"]) <= 0.:
        raise AssertionError(log)
    return fields


def check_contact_modes(scheme, trial, accepted):
    """Сравнивает коэффициенты пробного и принятого газа на периодическом контакте.

    Пары trial и accepted содержат число средних и строки контрольной точки одного
    шага схемы scheme в режимах cfl и low. При ошибке баланса, сжатия или возврате
    к делению пополам прерывает QA. Дополнительный запуск Aero не требуется.
    """
    n, before = trial
    m, after = accepted
    # В двух измерениях у группы (p+1)(p+2)/2 моментов за вычетом константы.
    degree = int(scheme[-1])
    width = (degree + 1) * (degree + 2) // 2 - 1
    if n != m or len(before) != len(after) or (len(before) - n) % width:
        raise AssertionError(f"Несовместимые группы {scheme} для проверки ограничителя")
    if any(abs(a[j] - b[j]) > 1.e-10 for a, b in zip(before[:n], after[:n]) for j in range(2, 6)):
        raise AssertionError(f"Ограничитель {scheme} изменил средние на контакте")
    continuous = False
    for start in range(n, len(before), width):
        x = tuple(chain.from_iterable(r[2:6] for r in before[start:start+width]))
        y = tuple(chain.from_iterable(r[2:6] for r in after[start:start+width]))
        # Восстанавливаем множитель по наибольшему ненулевому коэффициенту.
        # По всем остальным независимо проверяем общее направление сжатия.
        k = max(range(len(x)), key=lambda j: abs(x[j]))
        theta = y[k] / x[k] if x[k] else 1.
        if (not 0. <= theta <= 1. + 1.e-10
                or any(abs(b - theta * a) > 1.e-10 for a, b in zip(x, y))
                or math.fsum(b*b for b in y) > math.fsum(a*a for a in x) + 1.e-10):
            raise AssertionError(f"Ошибка сжатия мод {scheme} начиная с коэффициента {start}")
        # В этой задаче хотя бы одна из активных границ лежит строго между
        # соседними степенями двойки. Конкретное значение зависит от группы.
        if 0. < theta < 1.:
            exponent = math.log2(theta)
            continuous |= abs(exponent - round(exponent)) > 1.e-10
    if not continuous:
        raise AssertionError(f"На контакте {scheme} не обнаружено непрерывного ограничения мод")


def limited_modes(args, case, root):
    """Проверяет ограничение принятых мод и запуск с неограниченного слоя для обоих порядков PG."""
    layer = root / "contact"
    shutil.copytree(case, layer, ignore=shutil.ignore_patterns("*.mdec"))
    (layer / "init.txt").write_text(
        "initial_type=formula\nrho=1+.82*sin(2*pi*(x+y))\nux=.25\nuy=.15\np=1\n")
    (layer / "scheme.txt").write_text("pg_delta_mode=local\n")
    (layer / "cfl.txt").write_text(
        "cfl_init=.25\ncfl_coeff=1.5\ncfl_num_steps=20\ncfl_max=.5\ncfl_min=.001\n")
    (layer / "output.txt").write_text(
        "[final]\nfile=final.fields\nformat=binary\nlayout=global\nevery_steps=1\nvariables=primary\n")
    for scheme in ("ebrpg3", "ebrpg5"):
        options = ["main:time_scheme=steady", "main:Equations=Euler", "main:exact_solution=off",
                   "main:reconstruction=" + scheme, "main:control_every=1"]
        for gpu in ([False, True] if args.gpu else [False]):
            accepted = None
            # Старт первого порядка воспроизводит ветку проверки повтора low
            # с фиксированными модами без зависимости от численного отказа.
            for mode, first in (("low", 0), ("low", 1), ("cfl", 0)):
                out = root / f"contact-{scheme}-{mode}-{first}-{int(gpu)}"
                out.mkdir()
                (out / "control.txt").write_text("STOP\n")
                trial = [*options, "main:stabilization=" + mode, f"main:steps_fo={first}"]
                log, fields = implicit_trial(args, layer, out, gpu, False, trial)
                # Без вязкости и повтора первый шаг одинаков до финального
                # сжатия. Сверяем коэффициенты до перезаписи при восстановлении.
                if not first:
                    if "PG retry" in log:
                        raise AssertionError(log)
                    point = pg_checkpoint_rows(out, log, 1, False)
                    if mode == "low":
                        accepted = point
                    else:
                        check_contact_modes(scheme, point, accepted)
                if mode == "cfl":
                    # При cfl слой записывается без коррекции. После перехода
                    # на low она должна произойти ещё до первой невязки.
                    if "PG limited groups" in log:
                        raise AssertionError(log)
                    fields = recover_limited_modes(args, layer, out, gpu, options)
                    if gpu:
                        compare(fields, reference)
                    else:
                        reference = fields
                    continue
                if first:
                    if not re.search(r"PG limited groups: accepted = 0 +retry = [1-9]", log):
                        raise AssertionError(log)
                elif not re.search(r"PG limited groups: accepted = [1-9]\d* +retry = 0", log):
                    raise AssertionError(log)
                if min(fields["rho"]) <= 0. or min(fields["p"]) <= 0.:
                    raise AssertionError(log)


def shared_mass(args, case, root):
    """Проверяет расход PG для SA в канале с периодическим швом и переменной плотностью."""
    layer = root / "mass-channel"
    shutil.copytree(case, layer, ignore=shutil.ignore_patterns("*.mdec"))
    (layer / "init.txt").write_text("initial_type=formula\nrho=1+.4*y\nux=.25\nuy=.15\np=1\n")
    (layer / "bc.txt").write_text(
        "[xmin]\nbc_type periodic\npair xmax\ntranslation 1 0 0\n[ymin,ymax]\nbc_type adiabatic_wall\n")
    (layer / "gas.txt").write_text("gamma=1.4\np_inf=1\nmach=.5\nreynolds=80\nprandtl=.72\nt_amb=300\n")
    (layer / "turbulence.txt").write_text("model=RANS\nrans_eq=SA\nnut_nu_amb=.21\nsa_high_order=off\n")
    (layer / "output.txt").write_text(
        "[final]\nfile=final.fields\nformat=binary\nlayout=global\nevery_steps=1\nvariables=primary,nu_tilde\n")
    prepare_backends(layer, args, execute)
    # При неизменном внутреннем LF смена вспомогательного потока средних
    # не должна менять SA. При включении волн Роу расход самого PG меняется.
    # Проверяем это за один шаг с фиксированным dt и непроницаемыми стенками.
    for scheme, mode in (("ebrpg3", "local"), ("ebrpg5", "global")):
        reference = {}
        for gpu, mpi in backend_modes(args, reference=True):
            for variables, flux in product(("flux", "characteristic", "characteristic_flux"), ("roe", "lf")):
                out = root / f"mass-{scheme}-{variables}-{flux}-{int(gpu)}-{int(mpi)}"
                ranks = 2 if mpi else 1
                command = [args.aero, f"--input={layer}", f"--output={out}", "main:time_scheme=euler",
                           "main:cfl=.2", "main:final_time=.0001", "main:exact_solution=off", "main:Equations=Euler",
                           "main:viscosity=normal", "main:Turbulence=on", "main:reconstruction=" + scheme,
                           "scheme:pg_delta_mode=" + mode, "main:riemann_solver=" + flux,
                           "main:reconstruction_variables=" + variables]
                log = execute(backend_command(args, command, ranks, gpu, ["main:mesh=grid.mdec"]))
                check_backend(log, gpu, ranks=ranks)
                header, fields = binary_snapshot(out / "final.fields")
                w = fields["nu_tilde"]
                if header[3] != 1 or not all(map(math.isfinite, w)) or not min(w) == 0. < max(w):
                    raise AssertionError(log)
                roe = variables == "characteristic" and flux == "roe"
                name = "directional characteristic Roe" if roe else "directional global LF"
                if "PG interior splitting = " + name not in log:
                    raise AssertionError(log)
                if roe in reference:
                    compare(fields, reference[roe])
                else:
                    reference[roe] = fields
        # Изменение расхода видно по балансу массы. У однородной рабочей
        # вязкости одношаговое изменение скаляра может совпасть.
        if reference[True]["rho"] == reference[False]["rho"]:
            raise AssertionError(f"PG {scheme} Roe and LF give identical density")


def wall_variants(args):
    """Выдаёт для steady_wall порядок, Туркеля, предобусловливатель и настройки PG.

    Ключ args.turkel расширяет проверку предобусловливателей. Для этих расчётов
    настройки групп оставляем по умолчанию. При фиксированном lf_diagonal
    проверяем разделение групп и согласование шагов соседних мод.
    Нулевой ratio означает отсутствие ключа.
    Последний признак включает согласованную рёберную массу.
    """
    for scheme in ("ebrpg3", "ebrpg5"):
        variants = (False, True) if args.turkel else (False,)
        modes = (None, "lf_lines", "lf_coupled", "roe_diagonal", "roe_coupled")
        for turkel, mode in product(variants, modes):
            yield scheme, turkel, mode, None, 0, False
        # Отдельная проверка согласования без прогонки и без выделенной стенки.
        yield scheme, False, "lf_diagonal", None, 0, False
        # Сравниваем с тем же вариантом без рёберной массы. Первый режим
        # использует общий шаг, второй — Туркеля, LTS и диагональ LF.
        yield scheme, False, None, None, 0, True
        if args.turkel:
            yield scheme, True, "lf_diagonal", None, 0, True
        for separate in ("off", "on"):
            yield scheme, False, "lf_diagonal", separate, 0, False
        # На этой сетке исходное отношение ниже двух, при единице ограничение активно.
        yield scheme, False, "lf_diagonal", "on", 1, False


def wall_lts_range(log, ratio):
    """Проверяет предел ratio и возвращает диапазон шагов из log.

    Диагностика нужна ровно один раз при включении согласования.
    Подмена согласования мод глобальным шагом проявилась бы равенством min и max.
    При расхождении прерывает тест и показывает журнал.
    """
    records = [line for line in log.splitlines() if line.startswith("PG wall LTS:")]
    expected = f"PG wall LTS: ratio = {ratio}"
    if records != ([expected] if ratio else []):
        raise AssertionError(log)
    if "PG implicit: LTS = on," not in log:
        raise AssertionError(log)
    ranges = re.findall(r"(?m)^PG LTS: min = (\S+) +max = (\S+) +ratio = (\S+)", log)
    if len(ranges) != 1:
        raise AssertionError(log)
    low, high, spread = map(float, ranges[0])
    if not 0. < low < high or not math.isfinite(high) or not math.isclose(high / low, spread):
        raise AssertionError(log)
    return low, high


def wall_cycle_trial(args, case, root, label, options, gpu=False, mpi=False):
    """Запускает один шаг из case с options на исполнителе args, gpu, mpi.

    Создаёт каталог root/label с командой остановки, проверяет сохранение
    А+R1 и возвращает журнал и все поля шага до их сравнения с контролем.
    """
    out = root / label
    out.mkdir()
    (out / "control.txt").write_text("STOP\n")
    log, fields = implicit_trial(args, case, out, gpu, mpi, options)
    wall_lts_range(log, 1)
    return log, fields


def cycle_scales(log, mode, scale, split):
    """Проверяет в log пару split для режима mode и общий множитель scale.

    Возвращает фактические масштабы двух частей поправки, включая откат.
    """
    records = [line for line in log.splitlines() if line.startswith("PG cycle scales:")]
    if len(records) != int(mode == "split") or (split is not None) != (mode == "split"):
        raise AssertionError(log)
    if mode != "split":
        return scale, scale if mode == "common" else 0.
    match = re.fullmatch(r"PG cycle scales: mean = (\S+), modes = (\S+)", records[0])
    if not match:
        raise AssertionError(log)
    values = tuple(map(float, match.groups()))
    if values != split or values[0] != scale or not 0. <= values[1] <= scale:
        raise AssertionError(f"PG cycle scales {values} differ from {split} or scale {scale}\n{log}")
    return values


def cycle_energies(log, mode, expected_rejections):
    """Читает из log пары энергий до и после шага отдельно для каждого блока.

    mode задаёт поправку, expected_rejections — число отказов по энергии.
    В варианте means запись должна отсутствовать, возвращается пустой словарь.
    """
    records = [line for line in log.splitlines() if line.startswith("PG cycle energy:")]
    if len(records) != int(mode != "means"):
        raise AssertionError(log)
    if mode == "means":
        return {}
    # В первой паре энергий веса 1/h по фактическим шагам, во второй
    # используются непосредственно коэффициенты ортонормированного базиса.
    keys = ("mean", "modes", "mean_raw", "modes_raw")
    pattern = r"PG cycle energy: rejected = (\d+)" + "".join(fr", {key} = (\S+) -> (\S+)" for key in keys)
    match = re.fullmatch(pattern, records[0])
    if not match or int(match[1]) != expected_rejections:
        raise AssertionError(log)
    return {key: (float(match[2*i+2]), float(match[2*i+3])) for i, key in enumerate(keys)}


def check_cycle_energy(log, scales, mode, expected_rejections):
    """Сверяет энергии средних и мод из log при принятых масштабах scales.

    mode и expected_rejections описаны в cycle_energies. При заблокированной
    части её энергия должна сохраниться. При расхождении прерывает QA.
    """
    # Убывание энергии одного блока не должно скрывать рост другого блока.
    for key, (before, after) in cycle_energies(log, mode, expected_rejections).items():
        if not all(math.isfinite(x) and x >= 0. for x in (before, after)):
            raise AssertionError(log)
        mean = key.startswith("mean")
        scale = scales[0] if mean else scales[1]
        # В выбранном примере при приёме контролируемые блоки строго
        # теряют энергию. При проверке одних старших мод средние могут расти.
        if not scale:
            if before != after:
                raise AssertionError(log)
        elif not mean and after >= before:
            raise AssertionError(log)


def cycle_mode_probe(log, mode, accepted, energy_rejections=0, split=None):
    """Проверяет режим mode и единственную пробу V-цикла в log, возвращает нормы до и после.

    accepted задаёт ожидание приёма, energy_rejections — число отказов по энергии.
    В варианте split сверяет фактическую пару с ожидаемой парой split.
    """
    if re.findall(r"(?m)^PG multigrid correction = (\S+)$", log) != [mode]:
        raise AssertionError(log)
    if "PG implicit: LTS = on, multigrid = v_cycle," not in log or "PG retry" in log:
        raise AssertionError(log)
    lines = [line for line in log.splitlines() if line.startswith("Steady multigrid:")]
    suffix = ", modes = compensated" if mode != "means" else ""
    pattern = (r"Steady multigrid: (accepted|skipped), scale = (\S+), "
               r"spatial residual = (\S+) -> (\S+), direction = v-cycle" + suffix)
    match = re.fullmatch(pattern, lines[0]) if len(lines) == 1 else None
    if not match or (match[1] == "accepted") != accepted:
        raise AssertionError(log)
    scale, before, after = map(float, match.groups()[1:])
    if not (math.isfinite(before) and before > 0. and after >= 0.):
        raise AssertionError(log)
    if match[1] == "accepted":
        if not (0. < scale <= 1. and after < before):
            raise AssertionError(log)
    elif scale != 0. or before != after:
        raise AssertionError(log)
    scales = cycle_scales(log, mode, scale, split)
    check_cycle_energy(log, scales, mode, energy_rejections)
    return before, after


def check_cycle_restore(log, restored, ordinary_log, ordinary):
    """При отказе сверяет log и поля restored с обычным шагом ordinary_log, ordinary.

    Проверяет сохранение и текущего поля, и поля начала шага. При расхождении
    прерывает QA, иначе ничего не возвращает.
    """
    compare(restored, ordinary)
    # Поле начала шага нужно для отчёта после пробы. Его повреждение
    # незаметно при сравнении одних лишь принятых газовых полей.
    energy = r"Energy\s+RMS\(delta E\)\s*=\s*(\S+)"
    expected = re.findall(energy, ordinary_log)
    if not expected or re.findall(energy, log) != expected:
        raise AssertionError(f"PG V-cycle changed energy report after rejection, expected {expected}\n{log}")


def check_cycle_rejections(args, layer, root, scheme, options):
    """На входе layer для схемы scheme проверяет отказ по энергии мод.

    В root запускает через args четыре расчёта с общими параметрами options.
    При расхождении полей с соответствующим контролем прерывает QA.
    """
    name = f"wall-energy-{scheme}"
    case = root / name
    shutil.copytree(layer, case)
    (case / "init.txt").write_text("initial_type=formula\nrho=1+0.6*x\nux=0.005\nuy=0\np=1+0.1*x*(1-x)\n")
    ordinary = wall_cycle_trial(args, case, root, name + "-ordinary", options)
    cycle = [*options, "implicit:steady_multigrid=v_cycle"]
    # Без ключа работает вариант means. Проверяем его как образец для split.
    log, means = wall_cycle_trial(args, case, root, name + "-means", cycle)
    before, after = cycle_mode_probe(log, "means", True)
    rejected = wall_cycle_trial(args, case, root, name + "-common", [*cycle, "implicit:pg_multigrid_correction=common"])
    initial, _ = cycle_mode_probe(rejected[0], "common", False, 4)
    check_cycle_restore(*rejected, *ordinary)
    log, fields = wall_cycle_trial(args, case, root, name + "-split", [*cycle, "implicit:pg_multigrid_correction=split"])
    start, end = cycle_mode_probe(log, "split", True, split=(1., 0.))
    if not (math.isclose(initial, before) and math.isclose(start, before) and math.isclose(end, after)):
        raise AssertionError(log)
    compare(fields, means)


def wall_cycle_modes(args, layer, root, scheme, options, wall, ordinary, ordinary_log):
    """Сравнивает первый V-цикл схемы scheme с компенсацией мод и без неё.

    Берёт вход layer и параметры options из проверки согласованных шагов.
    В root пишет контроль CPU и расчёты на выбранных в args исполнителях.
    Сверяет откат с полем ordinary и отчётом ordinary_log без V-цикла. Проверяет
    изменение плотности после приёма, проекцию на узлах wall и совпадение полей.
    При расхождении прерывает тест, при успехе ничего не возвращает.
    """
    # На исходном потоке к стенкам обе степени отклоняют направление.
    # Сравниваем все поля с уже выполненным обычным шагом на CPU.
    cycle = [*options, "implicit:steady_multigrid=v_cycle"]
    for mode in ("common", "split"):
        params = [*cycle, f"implicit:pg_multigrid_correction={mode}"]
        skipped = wall_cycle_trial(args, layer, root, f"wall-cycle-{scheme}-skipped-{mode}", params)
        # Общий множитель запрещён по энергии, отдельная проба средних
        # проходит фильтр, но не снижает пространственную невязку.
        cycle_mode_probe(skipped[0], mode, False, 4 if mode == "common" else 0,
                         split=(0., 0.) if mode == "split" else None)
        check_cycle_restore(*skipped, ordinary_log, ordinary)

    # При нулевой начальной скорости и плавном градиенте давления
    # оба направления уменьшают норму. Копируем вход с готовой разбивкой
    # MPI, чтобы следующие проверки по-прежнему читали исходный поток.
    pressure = root / f"wall-pressure-{scheme}"
    shutil.copytree(layer, pressure)
    (pressure / "init.txt").write_text("initial_type=formula\nrho=1\nux=0\nuy=0\np=1+0.5*x*y\n")
    references = {}
    for gpu, mpi in backend_modes(args, reference=True):
        # Маска стенки нужна уже в пробе средних. Проверяем оба варианта
        # до окончательной проекции стенки, способной скрыть ошибку в полях.
        for switch in ("means", "common", "split"):
            label = f"wall-cycle-{scheme}-{switch}-{int(gpu)}-{int(mpi)}"
            trial = [*cycle, f"implicit:pg_multigrid_correction={switch}"]
            log, fields = wall_cycle_trial(args, pressure, root, label, trial, gpu, mpi)
            pair = (1., 1.) if switch == "split" else None
            before, after = cycle_mode_probe(log, switch, True, split=pair)
            if switch == "common":
                compensated, norm = fields, after
            elif switch == "split":
                compare(fields, compensated)
                if not math.isclose(norm, after):
                    raise AssertionError(log)
            if max(abs(fields[k][j]) for k in ("ux", "uy") for j in wall) > 1.e-10:
                raise AssertionError(f"PG V-cycle changed no-slip velocity in {label}")
            if switch in references:
                reference, expected = references[switch]
                compare(fields, reference)
                if not math.isclose(after, expected):
                    raise AssertionError(f"PG V-cycle wall projection differs in {label}, {after} vs {expected}")
            else:
                references[switch] = fields, after
            if switch == "means":
                initial = before
                density = fields["rho"]
            else:
                # До первой поправки решается одна и та же задача Ньютона.
                # Проверяем действие нового направления по полю после пробы.
                difference = max(abs(a - b) for a, b in zip(fields["rho"], density))
                if not math.isclose(before, initial) or difference <= 1.e-10:
                    raise AssertionError(f"PG modal compensation failed in {label}\n{log}")
    check_cycle_rejections(args, layer, root, scheme, options)


def pg_checkpoint_rows(folder, log, step, sa):
    """Возвращает число средних и строки PG на шаге step из каталога folder.

    Сверяет заголовок с журналом log и наличием скаляра sa. Поддерживает
    двумерные явные шаги и steady без истории BDF и статистики.
    Для step=2 нужен снимок после каждого шага.
    """
    info = re.search(r"median volumes = (\d+).*modes = (\d+)", log)
    if not info:
        raise AssertionError(log)
    n, count = map(int, info.groups())
    raw = (folder / f"recovery-{step-1}.bin").read_bytes()
    # В записи первых двух номеров PG стоят индексы коэффициента. За ними идут
    # принятый и исходный газ, при наличии SA ещё одно число, затем контрольная сумма.
    row = struct.Struct("<QQ4d4d" + ("d" if sa else "") + "Q")
    if (raw[:7] != (b"AEROSAV" if sa else b"AERORCV") or (raw[7] - ord("1")) & 5
            or struct.unpack_from("<QQdQ", raw, 8) != (2, count, 1.4, step) or not 0 < n < count):
        raise AssertionError(f"Неожиданный формат или номер шага PG в {folder}")
    rows = [row.unpack_from(raw, 120 + i * row.size) for i in range(count)]
    if any(r[:2] != (i, i) or not all(map(math.isfinite, r[2:10])) for i, r in enumerate(rows)):
        raise AssertionError(f"Ошибка нумерации или коэффициентов PG в {folder}")
    return n, rows


def wall_gas(folder, log, fields, step=1, frozen=False):
    """Читает из folder средние и моды газа текущего шага, сверяя сетку с log и наличие SA с fields.

    Возвращает интегралы, строки восстановленных средних и столбцы остальных коэффициентов.
    Для step=2 нужен снимок после каждого шага. При frozen сверяет старшие моды
    с исходными. Поддерживает явные шаги и steady без истории BDF и статистики.
    """
    if "PG retry" in log or "PG SIPG trial limits" in log:
        raise AssertionError(log)
    if (not all(math.isfinite(x) for column in fields.values() for x in column)
            or min(fields["rho"]) <= 0. or min(fields["p"]) <= 0.):
        raise AssertionError(f"Недопустимый газ в {folder}")
    sa = "nu_tilde" in fields
    n, rows = pg_checkpoint_rows(folder, log, step, sa)
    if frozen and any(abs(r[j] - r[j+4]) > 1.e-10 for r in rows[n:] for j in range(2, 6)):
        raise AssertionError(f"При первом порядке изменены старшие моды газа в {folder}")
    # При начальной единичной плотности её коэффициент на объёме i равен sqrt(V_i).
    # Старшие моды имеют нулевое среднее. Узловые значения из final.fields
    # для интегральных балансов непригодны, особенно на периодическом шве.
    weights = [r[6] for r in rows[:n]]
    if min(weights) <= 0. or abs(math.fsum(w*w for w in weights) - 1.) > 1.e-10:
        raise AssertionError(f"Ошибка объёма области в {folder}")
    means = [tuple(q / w for q in r[2:6]) for r, w in zip(rows, weights)]
    if any(rho <= 0. or 2*rho*e <= mx*mx + my*my for rho, mx, my, e in means):
        raise AssertionError(f"Недопустимое среднее газа в {folder}")
    totals = [math.fsum(r[j] * w for r, w in zip(rows, weights)) for j in range(2, 6)]
    modes = {k: tuple(r[j] for r in rows[n:]) for j, k in enumerate(("rho", "mx", "my", "E"), 2)}
    if sa and "pg_sa = modal" in log:
        # У модальной SA после газовых компонент хранятся коэффициенты
        # рабочей вязкости всех строк, включая общие моды после n средних.
        if not all(math.isfinite(r[10]) for r in rows):
            raise AssertionError(f"Неконечный коэффициент SA в {folder}")
        modes["nu_tilde"] = tuple(r[10] for r in rows[n:])
    return totals, means, modes


def check_wall_channel(folder, fields, gas, test, temperature, variant, steady, frozen=False):
    """Сверяет тест test в folder по полям fields и коэффициентам gas с учётом метода variant.

    Температура temperature задана в единицах T_amb. Для steady не требуем точного
    баланса явного шага. При frozen ожидаем замороженные моды. При нарушении
    условия прерывает тест, ничего не возвращает.
    """
    (mass, impulse, _, energy), means, modes = gas
    # Вершины обеих стенок включают копии шва. На них SA по-прежнему закреплена.
    wall = [*range(7), *range(42, 49)]
    if "nu_tilde" in fields:
        sa = fields["nu_tilde"]
        if any(sa[i] != 0. for i in wall) or min(sa[7:42]) <= 0.:
            raise AssertionError(f"Некорректная SA в {folder}")
    if variant == "aes":
        from viscosity import check_isothermal
        check_isothermal(fields, wall, .5, temperature)
        return
    if not steady:
        # Непроницаемость задаёт поток массы, а не нормальную скорость полинома в вершине.
        if abs(mass - 1.) > 1.e-10:
            raise AssertionError(f"Масса {mass} в {folder}")
        if test in ("shear", "sa", "normal"):
            # Для uy=.1*(y-.5) интеграл кинетической энергии равен .1²/24.
            expected = 2.5 + (.1**2 / 24 if test == "normal" else .25**2 / 2)
            if abs(energy - expected) > 1.e-10:
                raise AssertionError(f"Энергия {energy}, ожидалось {expected} в {folder}")
    if test == "normal":
        return
    if test in ("shear", "sa"):
        # За короткий шаг стенка должна тормозить поток. Мгновенное зануление
        # среднего импульса у стенки ошибочно. На полной Д2 должны реагировать и моды.
        if (not 0. < impulse < .25 - 1.e-10 or min(q[1] for q in means) <= 0.
                or (frozen and min(fields["ux"]) <= 0.)
                or (not frozen and max(map(abs, modes["mx"])) <= 1.e-10)):
            raise AssertionError(f"Ошибка торможения потока, импульс {impulse} в {folder}")
        return
    if test == "equilibrium":
        if max(abs(x - value) for k, value in (("rho", 1.), ("p", 1.), ("ux", 0.), ("uy", 0.))
               for x in fields[k]) > 1.e-9:
            raise AssertionError(f"Нарушено равновесие в {folder}")
        return
    # При gamma=1.4 и M=.5 имеем T/T_amb=.35*p/rho. Проверяем знак теплопередачи,
    # вклад старших мод и отсутствие подмены температуры в узловом выводе.
    wall_t = [.35 * fields["p"][i] / fields["rho"][i] for i in wall]
    mean_t = [.14 * (e - .5*(mx*mx + my*my)/rho) / rho for rho, mx, my, e in means]
    if (not 1.e-10 < (energy - 2.5) / (temperature - .35) < 1./.14
            or (not frozen and max(map(abs, modes["E"])) <= 1.e-10)
            or min(abs(t - temperature) for t in wall_t) <= 1.e-10
            or min(abs(t - temperature) for t in mean_t) <= 1.e-10):
        raise AssertionError(f"Теплообмен при T={temperature}, энергия {energy} в {folder}")


def channel_step(args, layer, folder, flags, steady, gpu, mpi, method="euler", steps=1):
    """Запускает один шаг steady или steps явных шагов задачи layer с опциями flags в folder.

    Флаги steady, gpu и mpi выбирают интегратор и исполнитель из args. Возвращает
    журнал и поля. Для явной схемы method задаём единый малый шаг, не зависящий от CFL.
    """
    if steady:
        folder.mkdir()
        (folder / "control.txt").write_text("STOP\n")
        opts = ["main:time_scheme=steady", "main:control_every=1", "main:stabilization=low",
                "implicit:newton_without_predictor=on", "implicit:steady_criterion=absolute"]
        return implicit_trial(args, layer, folder, gpu, mpi, flags + opts)
    command = [args.aero, f"--input={layer}", f"--output={folder}", *flags,
               "main:time_scheme=" + method, "main:cfl=.2", f"main:final_time={steps*2.e-6}"]
    ranks = 2 if mpi else 1
    log = execute(backend_command(args, command, ranks, gpu, ["main:mesh=grid.mdec"]))
    check_backend(log, gpu, ranks=ranks)
    header, fields = binary_snapshot(folder / "final.fields")
    if header[3:] != (steps, steps*2.e-6) or ("PG viscosity: SIPG" in log) != ("scheme:pg_viscosity=sipg" in flags):
        raise AssertionError(log)
    return log, fields


def first_order_channel(args, layer, root, scheme, test, flags):
    """Проверяет старт первым порядком и возврат к scheme в задаче test с опциями flags.

    Копирует входы layer в root. Сверяет два шага Эйлера и силы между исполнителями
    args, при нарушениях выбрасывает исключение. Возвращаемого значения нет.
    """
    case = root / f"startup-{scheme}-{test}"
    shutil.copytree(layer, case)
    # Срок вывода фиксирует два одинаковых шага. Суммарная сила на обе стенки
    # в начале шага даёт независимую проверку изменения импульса по x.
    (case / "history.txt").write_text(
        "[walls]\nfile=walls.csv\nwall_label=ymin,ymax\nvariables=Fx,Fy\nevery_time=2e-6\n")
    names = "primary,nu_tilde" if test == "sa" else "primary"
    with (case / "output.txt").open("a") as out:
        out.write("[low]\nfile=low.fields\nformat=binary\nlayout=global\nevery_time=2e-6\n"
                  f"tmax=2e-6\nvariables={names}\n")
    # Для однородного поля конвекция в канале не меняет средние. На первом
    # шаге Эйлера та же Д2 должна дать те же средние при замороженных модах.
    high = root / f"startup-high-{scheme}-{test}"
    log, fields = channel_step(args, case, high, flags, False, False, False)
    reference = wall_gas(high, log, fields)
    temperature = .385 if test == "hot" else None
    check_wall_channel(high, fields, reference, test, temperature, "sipg", False)
    baseline = None
    for gpu, mpi in backend_modes(args, reference=True):
        folder = root / f"startup-run-{scheme}-{test}-{int(gpu)}-{int(mpi)}"
        opts = [*flags, "main:steps_fo=1", "main:recovery_every_steps=1", "main:report_every=1"]
        log, final = channel_step(args, case, folder, opts, False, gpu, mpi, steps=2)
        header, low = binary_snapshot(folder / "low.fields")
        # В канале 49 вершин, но 7 из них являются копиями шва.
        if header[3:] != (1, 2.e-6) or re.findall(r"first-order now = (\d+)", log) != ["42", "0"]:
            raise AssertionError(log)
        first = wall_gas(folder, log, low, frozen=True)
        finish = wall_gas(folder, log, final, step=2)
        check_wall_channel(folder, low, first, test, temperature, "sipg", False, frozen=True)
        check_wall_channel(folder, final, finish, test, temperature, "sipg", False)
        # Привязка средних к стенке изменит баланс уже на первом шаге.
        compare({"means": tuple(chain.from_iterable(first[1]))}, {"means": tuple(chain.from_iterable(reference[1]))})
        if max(abs(x) for column in first[2].values() for x in column) > 1.e-10:
            raise AssertionError(f"Ненулевые моды из однородного газа на первом порядке в {folder}")
        history = (folder / "walls.csv").read_text().splitlines()[1:]
        loads = [tuple(map(float, line.split(","))) for line in history]
        if ([(n, t) for n, t, _, _ in loads] != [(0, 0.), (1, 2.e-6), (2, 4.e-6)]
                or not all(math.isfinite(x) for row in loads for x in row)):
            raise AssertionError(f"Нет истории сил на обоих шагах в {folder}")
        impulse = [0. if test == "hot" else .25, first[0][1], finish[0][1]]
        for i in range(2):
            fx = loads[i][2]
            if ((test != "hot" and fx <= 0.) or abs(impulse[i+1] - impulse[i] + 2.e-6*fx) > 1.e-10):
                raise AssertionError(f"Нагрузка и баланс импульса расходятся на шаге {i+1} в {folder}")
        result = {**final, **{"low_" + k: v for k, v in low.items()},
                  "forces": tuple(chain.from_iterable(loads)), "means": tuple(chain.from_iterable(finish[1])),
                  **{"mode_" + k: v for k, v in finish[2].items()}}
        if baseline is None:
            baseline = result
        else:
            compare(result, baseline)


def first_order_steady_wall(args, layer, root, scheme, flags):
    """Из входов layer готовит в root неравномерный сдвиг у изотермы для схемы scheme.

    Проверяет сохранение ненулевых старших мод, теплообмен и силы в steady с опциями
    flags на исполнителях args. При успехе ничего не возвращает.
    """
    case = root / f"startup-implicit-{scheme}"
    shutil.copytree(layer, case)
    (case / "init.txt").write_text("initial_type=formula\nrho=1\nux=.25+.015*y\nuy=0\np=1\n")
    opts = [*flags, "main:steps_fo=1"]
    if args.sa:
        (case / "output.txt").write_text(
            "[final]\nfile=final.fields\nformat=binary\nlayout=global\nevery_steps=1\nvariables=primary,nu_tilde\n")
        opts += ["main:Turbulence=on", "scheme:pg_sa=modal", "scheme:pg_delta_directional=on",
                 "scheme:pg_separate_wall_groups=on", "implicit:local_time_step=on",
                 "implicit:pg_mode_preconditioner=lf_diagonal", "implicit:jacobian_flux=LF",
                 "implicit:preconditioner=CSGS"]
    baseline = None
    for gpu, mpi in backend_modes(args, reference=True):
        if args.sa and mpi:
            continue
        folder = root / f"startup-implicit-{scheme}-{int(gpu)}-{int(mpi)}"
        log, fields = channel_step(args, case, folder, opts, True, gpu, mpi)
        if re.findall(r"first-order now = (\d+)", log) != ["42"]:
            raise AssertionError(log)
        (_, impulse, _, energy), means, modes = wall_gas(folder, log, fields, frozen=True)
        # Начальная энергия включает точный интеграл кинетической энергии
        # линейного профиля u=.25+.015*y при rho=1.
        initial = 2.5 + .5*(.25**2 + .25*.015 + .015**2/3.)
        if (not 0. < impulse < .2575 or min(q[1] for q in means) <= 0. or energy <= initial
                or max(map(abs, modes["mx"])) <= 1.e-10):
            raise AssertionError(f"Нарушено торможение, нагрев или сохранение мод на первом порядке в {folder}")
        if args.sa:
            w = fields["nu_tilde"]
            if (min(w[7:42]) <= 0. or any(w[:7]) or any(w[42:])
                    or max(map(abs, modes["nu_tilde"])) > 1.e-10):
                raise AssertionError(f"Первый порядок изменил стенку или моды SA в {folder}")
        values = (folder / "history/body.csv").read_text().splitlines()[-1]
        step, _, cx, cy = map(float, values.split(","))
        if step != 1 or not 0. < cx or not math.isfinite(cx+cy):
            raise AssertionError(f"Нет трения на первом порядке в {folder}")
        result = {**fields, "load": (cx, cy), "means": tuple(chain.from_iterable(means))}
        if baseline is None:
            baseline = result
        else:
            compare(result, baseline)


def wall_channel(args, case, root, variant="sipg"):
    """Проверяет шаги схемы variant в канале для исполнителей args и двух порядков PG.

    Копирует входы case и пишет результаты в root. Возвращает интегралы для диагностики.
    """
    layer = root / ("channel-" + variant)
    shutil.copytree(case, layer)
    (layer / "gas.txt").write_text("gamma=1.4\np_inf=1\nmach=.5\nreynolds=80\nprandtl=.72\nt_amb=300\n")
    (layer / "scheme.txt").write_text("pg_delta_mode=local\n")
    (layer / "cfl.txt").write_text(
        "cfl_init=.005\ncfl_coeff=1.5\ncfl_num_steps=20\ncfl_max=.5\ncfl_min=.001\n")
    (layer / "turbulence.txt").write_text("model=RANS\nrans_eq=SA\nnut_nu_amb=.21\nsa_high_order=off\n")
    tests = [("hot", .385)]
    if variant == "sipg":
        (layer / "history.txt").write_text(
            "[body]\nfile=history/body.csv\nwall_label=ymin\nS_ref=1\nvariables=Cx, Cy\nevery_steps=1\n")
        tests += [("cold", .315), ("equilibrium", .35), ("shear", None), ("normal", None)]
        if args.sa:
            tests.append(("sa", None))
    report = {}
    for test, temperature in tests:
        ux = ".25" if test in ("shear", "sa") else "0"
        # У обеих стенок скорость направлена наружу. При ошибке в потоке массы
        # утечки складываются и не могут компенсировать друг друга.
        uy = ".1*(y-.5)" if test == "normal" else "0"
        (layer / "init.txt").write_text(f"initial_type=formula\nrho=1\nux={ux}\nuy={uy}\np=1\n")
        bc = "adiabatic_wall" if temperature is None else f"isothermal_wall\nT {temperature}"
        (layer / "bc.txt").write_text(
            "[xmin]\nbc_type periodic\npair xmax\ntranslation 1 0 0\n[ymin,ymax]\nbc_type " + bc + "\n")
        names = "primary,nu_tilde" if test == "sa" else "primary"
        (layer / "output.txt").write_text(
            "[final]\nfile=final.fields\nformat=binary\nlayout=global\nevery_steps=1\nvariables=" + names + "\n")
        for scheme in ("ebrpg3", "ebrpg5"):
            for steady in ((False, True) if test == "hot" else (False,)):
                ref = None
                flags = ["main:Equations=Euler", "main:exact_solution=off", "main:viscosity=normal",
                         "main:reconstruction=" + scheme, "scheme:pg_viscosity=" + variant]
                if test == "sa":
                    flags += ["main:Turbulence=on"]
                if variant == "sipg" and not steady and test in ("hot", "shear", "sa"):
                    first_order_channel(args, layer, root, scheme, test, flags)
                    if test == "hot":
                        first_order_steady_wall(args, layer, root, scheme, flags)
                for gpu, mpi in backend_modes(args, reference=True):
                    folder = root / f"{variant}-{test}-{scheme}-{int(steady)}-{int(gpu)}-{int(mpi)}"
                    # Отдельно проверяем первую производную, комбинацию трёх
                    # стадий и более длинную таблицу с узловым скаляром SA.
                    method = {"shear": "ssprk3", "sa": "dopri5"}.get(test, "euler")
                    log, fields = channel_step(args, layer, folder, flags, steady, gpu, mpi, method)
                    gas = wall_gas(folder, log, fields)
                    check_wall_channel(folder, fields, gas, test, temperature, variant, steady)
                    report[folder.name] = gas[0]
                    # Отдельно сверяем средние и моды, чтобы ошибка не маскировалась
                    # взаимной компенсацией при восстановлении значений в вершине.
                    coefficients = {**gas[2], "means": tuple(x for q in gas[1] for x in q)}
                    if variant == "sipg":
                        history = (folder / "history/body.csv").read_text().splitlines()
                        step, _, cx, cy = map(float, history[-1].split(","))
                        if (step != 1 or not math.isfinite(cx) or not math.isfinite(cy)
                                or (test in ("shear", "sa") and cx <= 0.)):
                            raise AssertionError(f"Ошибка силы на нижней стенке в {folder}")
                        coefficients["force"] = (cx, cy)
                    if ref is None:
                        ref = fields, coefficients
                    else:
                        compare(fields, ref[0])
                        compare(coefficients, ref[1])
    return report


def sipg_wall(args, layer, root, wall):
    """Сравнивает на одном шаге Д2 и AES и сверяет поля CPU, CUDA и MPI.

    Параметры слоя layer и номера пристеночных вершин wall заданы steady_wall.
    Для обоих порядков сохраняет в root отдельный расчёт каждого исполнителя args.
    """
    for scheme in ("ebrpg3", "ebrpg5"):
        options = ["main:time_scheme=steady", "main:Equations=Euler", "main:exact_solution=off",
                   "main:reconstruction=" + scheme, "main:control_every=1", "main:viscosity=normal",
                   "main:stabilization=low", "implicit:newton_without_predictor=on",
                   "implicit:steady_criterion=absolute", "cfl:cfl_init=.005"]
        reference = None
        for gpu, mpi in backend_modes(args, reference=True):
            for variant in (("aes", "sipg") if reference is None else ("sipg",)):
                folder = root / f"viscosity-{variant}-{scheme}-{int(gpu)}-{int(mpi)}"
                folder.mkdir()
                (folder / "control.txt").write_text("STOP\n")
                log, fields = implicit_trial(args, layer, folder, gpu, mpi, options + ["scheme:pg_viscosity=" + variant])
                _, means, modes = wall_gas(folder, log, fields)
                if variant == "aes":
                    if max(abs(fields[k][i]) for k in ("ux", "uy") for i in wall) > 1.e-10:
                        raise AssertionError(log)
                    baseline = fields
                    continue
                # На непериодической сетке номера средних совпадают с номерами вершин.
                # После первого малого шага слабая стенка сохраняет ненулевой импульс.
                if (min(math.hypot(*means[i][1:3]) for i in wall) <= 1.e-10
                        or max(map(abs, modes["mx"])) <= 1.e-10):
                    raise AssertionError(f"Закрепление газа в Д2 в {folder}")
                if reference is None:
                    if baseline["ux"] == fields["ux"]:
                        raise AssertionError("PG SIPG did not change viscous momentum")
                    reference = fields
                else:
                    compare(fields, reference)

        # Отдельный эталон CPU нужен для каждой линейной модели.
        # Окончательная вязкая форма остаётся полной в обоих вариантах.
        for cutoff in ("0", "0.003" if scheme=="ebrpg3" else "0.01"):
            reference = None
            for gpu, mpi in backend_modes(args, reference=True):
                folder = root / f"viscous-modes-{scheme}-{cutoff}-{int(gpu)}-{int(mpi)}"
                folder.mkdir()
                (folder / "control.txt").write_text("STOP\n")
                flags = options + ["scheme:pg_viscosity=sipg", "implicit:pg_mode_preconditioner=lf_diagonal",
                                   "implicit:pg_sipg_jv_cutoff=" + cutoff]
                log, fields = implicit_trial(args, layer, folder, gpu, mpi, flags)
                # На малом CFL проба уже допустима. Порог Jv не должен
                # сам по себе вызывать проекцию поправки или повтор шага.
                if ("PG SIPG modal Cholesky, Jv cutoff = " + cutoff not in log
                        or "PG retry" in log or "PG SIPG trial limits" in log):
                    raise AssertionError(log)
                if reference is None:
                    reference = fields
                else:
                    compare(fields, reference)


def check_sa_defects(log):
    """По строкам PG Newton в log сверяет оба относительных дефекта с итоговым максимумом."""
    rows = [line for line in log.splitlines() if "PG Newton:" in line]
    if not rows:
        raise AssertionError(log)
    for row in rows:
        match = re.search(r"relative = ([^,]+), .*gas defect = ([^,]+), SA defect = (\S+)", row)
        if not match:
            raise AssertionError(row)
        total, gas, sa = map(float, match.groups())
        if not all(math.isfinite(x) and x >= 0. for x in (gas, sa)) or total != max(gas, sa):
            raise AssertionError(row)


def check_sa_split(log):
    """Проверяет сумму подписанных слагаемых в максимальной строке последней коррекции SA."""
    split = [line.partition("PG SA split: ")[2] for line in log.splitlines() if "PG SA split: " in line]
    if not split:
        raise AssertionError(log)
    for line in split:
        values = {k: float(v) for k, v in (pair.split(" = ") for pair in line.split(", "))}
        if not all(math.isfinite(x) for x in values.values()):
            raise AssertionError(line)
        scale = max(abs(values[k]) for k in ("T", "S", "L", "D"))
        if abs(values["T"] + values["S"] + values["L"] - values["D"]) > 1.e-11 * scale:
            raise AssertionError(line)
    total = float(re.findall(r"SA defect = (\S+)", log)[-1])
    if not math.isclose(abs(values["D"]), total, rel_tol=1.e-11):
        raise AssertionError((total, values))


def modal_sa_wall(args, layer, root, wall):
    """Проверяет один шаг модальной SA на двух порядках с настройками исполнителей args.

    Из задачи layer со стенками wall создаёт отдельную копию в root. Сравнивает
    поля и коэффициенты SA CPU и GPU. MPI для модального переноса не запускает.
    """
    case = root / "modal-sa-input"
    shutil.copytree(layer, case, ignore=shutil.ignore_patterns("*.mdec"))
    (case / "turbulence.txt").write_text("model=RANS\nrans_eq=SA\nnut_nu_amb=.21\nsa_high_order=off\n")
    (case / "output.txt").write_text(
        "[final]\nfile=final.fields\nformat=binary\nlayout=global\nevery_steps=1\nvariables=primary,nu_tilde\n")
    for scheme in ("ebrpg3", "ebrpg5"):
        flags = ["main:Equations=Euler", "main:exact_solution=off", "main:viscosity=normal",
                 "main:reconstruction=" + scheme, "main:Turbulence=on", "cfl:cfl_init=.005",
                 "scheme:pg_viscosity=sipg", "scheme:pg_sa=modal", "scheme:pg_delta_mode=local",
                 "scheme:pg_delta_directional=on", "scheme:pg_separate_wall_groups=on",
                 "implicit:local_time_step=on", "implicit:pg_mode_preconditioner=lf_diagonal",
                 "implicit:jacobian_flux=LF", "implicit:preconditioner=CSGS"]
        reference = None
        for gpu, mpi in backend_modes(args, reference=True):
            if mpi:
                continue
            folder = root / f"modal-sa-{scheme}-{int(gpu)}"
            log, fields = channel_step(args, case, folder, flags, True, gpu, mpi)
            if "pg_sa = modal" not in log or "PG SIPG modal Cholesky" not in log:
                raise AssertionError(log)
            check_sa_defects(log)
            # Дополнительные сборки не должны менять ни одно поле. Запрос
            # действует только на повторный запуск в отдельном каталоге.
            audit = root / f"split-sa-{scheme}-{int(gpu)}"
            with patch.dict(os.environ, {"AERO_PG_SA_DEFECTS": "1"}):
                split_log, split_fields = channel_step(args, case, audit, flags, True, gpu, mpi)
            check_sa_split(split_log)
            if fields != split_fields:
                raise AssertionError(f"Влияние диагностики SA на поля в {audit}")
            # wall_gas проверяет шаг, отсутствие повторов, плотность и давление
            # в вершинах и средних. На стенке выводится нулевое значение SA,
            # а внутри области при заданном nut_nu_amb есть ненулевая вязкость.
            _, _, modes = wall_gas(folder, log, fields)
            w = fields["nu_tilde"]
            if len(w) != 49 or min(w) < 0. or max(w) <= 0. or any(w[i] != 0. for i in wall):
                raise AssertionError(f"Недопустимая рабочая вязкость SA в {folder}")
            if not any(modes["nu_tilde"]):
                raise AssertionError(f"Нет отклика старших мод SA в {folder}")
            # Состав записи тот же, что у узловой модели. Несовместимое
            # значение pg_sa должно отсеиваться до интерпретации коэффициентов.
            steady = ["main:time_scheme=steady", "main:control_every=1", "main:stabilization=low",
                      "implicit:newton_without_predictor=on", "implicit:steady_criterion=absolute"]
            if not gpu:
                legacy = ["scheme:pg_sa=nodal" if x == "scheme:pg_sa=modal" else x for x in flags]
                check_incompatible_recovery(args, case, folder, legacy + steady)
            (folder / "control.txt").write_text("STOP\n")
            text, resumed = implicit_trial(args, case, folder, gpu, False, flags + steady + ["--recover"])
            if "STEP 2 " not in text or min(resumed["nu_tilde"]) < 0.:
                raise AssertionError(text)
            if reference is None:
                continued = resumed
            else:
                compare(resumed, continued)
            if reference is None:
                reference = fields, modes
            else:
                compare(fields, reference[0])
                compare(modes, reference[1])


def steady_wall(args, case, root):
    """По входам case создаёт в root задачу со стенками и сверяет первый шаг на исполнителях args.

    Проверяет проекцию импульса, нормы невязки и выбранное предобусловливание мод.
    При расхождении прерывает тест, при успехе ничего не возвращает.
    """
    layer = root / "no-slip"
    shutil.copytree(case, layer, ignore=shutil.ignore_patterns("*.mdec"))
    (layer / "init.txt").write_text("initial_type=formula\nrho=1\nux=.25\nuy=.15\np=1\n")
    (layer / "bc.txt").write_text("[xmin,xmax,ymin,ymax]\nbc_type adiabatic_wall\n")
    (layer / "gas.txt").write_text("gamma=1.4\np_inf=1\nmach=.5\nreynolds=80\nprandtl=.72\nt_amb=300\n")
    (layer / "scheme.txt").write_text("pg_delta_mode=local\n")
    (layer / "cfl.txt").write_text(
        "cfl_init=.25\ncfl_coeff=1.5\ncfl_num_steps=20\ncfl_max=.5\ncfl_min=.001\n")
    (layer / "output.txt").write_text(
        "[final]\nfile=final.fields\nformat=binary\nlayout=global\nevery_steps=1\nvariables=primary\n")
    prepare_backends(layer, args, execute)
    # В смешанной сетке 7 на 7 учитываем все 24 граничные вершины, включая углы.
    wall = [j for j in range(49) if j % 7 in (0, 6) or j // 7 in (0, 6)]
    sipg_wall(args, layer, root, wall)
    modal_sa_wall(args, layer, root, wall)
    shared = {}
    separated = {}
    before_edge = {}
    for scheme, turkel, mode, separate, ratio, edge_time in wall_variants(args):
        options = ["main:time_scheme=steady", "main:Equations=Euler", "main:exact_solution=off",
                   "main:reconstruction=" + scheme, "main:control_every=1", "main:viscosity=normal",
                   "main:stabilization=low", "implicit:newton_without_predictor=on",
                   "implicit:steady_criterion=absolute"]
        # У стенки и во внутренней вершине группы разные скорости.
        # Непроецированный временной блок возвращает импульс в запрещённые моды.
        if turkel:
            options += ["main:turkel=on", "main:turkel_min_mach=.3"]
        if turkel or mode:
            options += ["implicit:local_time_step=on", "implicit:jacobian_flux=LF",
                        "implicit:preconditioner=CSGS"]
        if mode:
            options += ["scheme:pg_delta_directional=on", f"implicit:pg_mode_preconditioner={mode}"]
        elif turkel and scheme == "ebrpg5":
            options.append("implicit:pg_mode_preconditioner=lf_diagonal")
        # Для lf_lines проверяем отдельно режим прогонки и сочетание
        # с ограничением шагов на том же графе сильных связей.
        stiff = (mode == "lf_lines" and turkel) or (mode == "lf_diagonal" and separate is None)
        if stiff:
            options.append("implicit:pg_stiff_lts_ratio=1.5")
        label = f"no-slip-{scheme}-{turkel}-{mode}"
        if edge_time:
            options.append("implicit:pg_edge_time=on")
            label += "-edge-time"
        if separate is not None:
            label += f"-{separate}"
            options.append(f"scheme:pg_separate_wall_groups={separate}")
        if ratio:
            label += f"-lts-{ratio}"
            options.append(f"implicit:pg_wall_lts_ratio={ratio}")
        reference = None
        reference_norms = None
        for gpu, mpi in backend_modes(args, reference=True):
            if separate is not None and mpi:
                # Дополнительные опыты с группами выполняем на одном процессе.
                continue
            # В MPI сравнение с одним процессом проверяет оба обмена
            # поправок, включая разбиение старших строк между рангами.
            out = root / f"{label}-{int(gpu)}-{int(mpi)}"
            out.mkdir()
            (out / "control.txt").write_text("STOP\n")
            log, fields = implicit_trial(args, layer, out, gpu, mpi, options)
            if separate == "on":
                limits = wall_lts_range(log, ratio)
                if not ratio:
                    separated[scheme, gpu] = fields["rho"], limits
                else:
                    density, original_limits = separated[scheme, gpu]
                    if density == fields["rho"]:
                        raise AssertionError(f"PG wall LTS did not change density in {label}")
                    # Отдельный ratio уменьшает только шаги мод. В начале
                    # первого слоя газ совпадает с контролем, поэтому минимум
                    # и максимум узловых шагов должны остаться прежними.
                    if limits != original_limits:
                        raise AssertionError((label, limits, original_limits))
            if ("PG edge time:" in log) != edge_time:
                raise AssertionError(log)
            if not turkel and not mode:
                edge_key = scheme, gpu, mpi
                if edge_time:
                    if before_edge[edge_key] == fields["rho"]:
                        raise AssertionError(f"PG edge time inactive in {label}")
                else:
                    before_edge[edge_key] = fields["rho"]
            if ("PG stiff LTS:" in log) != stiff or ("PG modal lines:" in log) != (mode == "lf_lines"):
                raise AssertionError(log)
            if stiff and not re.search(r"PG stiff LTS: links = [1-9]\d*, ratio = 1\.5", log):
                raise AssertionError(log)
            if mode == "lf_lines" and not re.search(r"PG modal lines: links = [1-9]", log):
                raise AssertionError(log)
            if mode:
                expected = ("PG interior splitting = directional characteristic Roe", "directional = 1",
                            "PG LTS:", f"mean preconditioner = CSGS, mode preconditioner = {mode},")
                if any(tag not in log for tag in expected) or ("turkel = on" in log) != turkel:
                    raise AssertionError(log)
            if gpu:
                check_gpu_plan(log, mpi, True)
                if not mpi and not turkel and not mode and not edge_time and scheme == "ebrpg3":
                    check_pg_budget(args, layer, root / "pg-budget", options)
            if not re.search(r"BiCGSTAB = [1-9]", log) or "PG retry" in log:
                raise AssertionError(log)
            if max(abs(fields[k][j]) for k in ("ux", "uy") for j in wall) > 1.e-10 or fields["ux"][24] <= 0.:
                raise AssertionError("PG failed no-slip condition or removed interior momentum")
            # На одной карте старшие моды остаются на устройстве. Сопоставляем
            # обе нормы с полным вектором на CPU, в том числе при разбиении MPI.
            report = re.search(r"Steady +absolute residual = (\S+).*?\n +relative residual = (\S+)", log)
            if not report:
                raise AssertionError(log)
            norms = tuple(map(float, report.groups()))
            if not all(math.isfinite(x) and x > 0. for x in norms):
                raise AssertionError(norms)
            if reference is None:
                reference = fields
                reference_norms = norms
                reference_log = log
                # Сравниваем с расчётом с тем же ограничителем. На этой сетке
                # общие группы захватывают внутренние вершины у стенки.
                if separate == "off":
                    shared[scheme] = fields["rho"], out
                elif separate == "on":
                    density, checkpoint = shared[scheme]
                    if density == fields["rho"]:
                        raise AssertionError(f"PG wall groups did not change density in {label}")
                    if not ratio:
                        # Имеющиеся моды нельзя читать с другим составом групп.
                        check_incompatible_recovery(args, layer, checkpoint, options)
            else:
                compare(fields, reference)
                if not all(math.isclose(x, y, rel_tol=2.e-6) for x, y in zip(norms, reference_norms)):
                    raise AssertionError((label, gpu, mpi, norms, reference_norms))
        if args.multigrid and ratio == 1:
            wall_cycle_modes(args, layer, root, scheme, options, wall, reference, reference_log)


def predictor(args, case, root):
    """На последнем укороченном шаге BDF2 штатная оценка весов допускает все шесть слоёв."""
    options = ["main:time_scheme=bdf2", "main:final_time=.022", "implicit:newton_tol=.01",
               "implicit:predictor_history_order=6", "implicit:solver_damp_correction=on"]
    reference = None
    for gpu, mpi in backend_modes(args, reference=True):
        folder = root / f"prediction-{int(gpu)}-{int(mpi)}"
        log, fields = implicit_trial(args, case, folder, gpu, mpi, options)
        used = {int(n) for n in re.findall(r"history = (\d+)", log)}
        if used != set(range(7)) or not re.search(r"probes = [1-9]", log):
            raise AssertionError(log)
        if reference is None:
            reference = fields
        else:
            compare(fields, reference)


def corrections(args, case, root):
    """Сравнивает независимые лимиты SA и проверяет фильтр и восстановление BDF2 с вязкостью."""
    (case / "output.txt").write_text(
        "[final]\nfile=final.fields\nformat=binary\nlayout=global\nevery_time=.025\n"
        "variables=rho,ux,uy,p,E,nu_tilde,nut\n")
    physics = ["main:Equations=Euler", "main:viscosity=normal", "main:Turbulence=on", "main:exact_solution=off"]
    steady_options = [*physics, "main:time_scheme=steady", "main:reconstruction=ebrpg5", "implicit:steady_tol=.95",
                      "implicit:newton_without_predictor=on", "implicit:preconditioner=CSGS",
                      "implicit:local_time_step=auto", "implicit:local_time_step_residual_limit=work",
                      "implicit:local_time_step_neighbor_ratio=1.1", "implicit:steady_max_steps=2"]
    reference = {}
    for gpu, mpi in backend_modes(args, reference=True):
        # При local устройство получает средние Jv напрямую, при global
        # продолжение потока требует копии на хосте. Сверяем каждый режим
        # с его собственным эталоном при одной и нескольких коррекциях SA.
        for mode, limit in product(("global", "local"), (1, 3)):
            folder = root / f"corrections-{mode}-{limit}-{int(gpu)}-{int(mpi)}"
            log, fields = implicit_trial(args, case, folder, gpu, mpi,
                                         [*steady_options, f"implicit:sa_max_corrections={limit}",
                                          f"scheme:pg_delta_mode={mode}"])
            counts = [int(x) for x in re.findall(r"SA corrections = (\d+)", log)]
            check_sa_defects(log)
            if not counts or not (min(limit, 2) <= max(counts) <= limit):
                raise AssertionError(log)
            if not re.search(r"BiCGSTAB = [1-9]\d*, probes = 0, history = 0", log):
                raise AssertionError(log)
            compare(fields, reference.setdefault((mode, limit), fields))
    for mode in ("global", "local"):
        if reference[mode, 1]["nu_tilde"] == reference[mode, 3]["nu_tilde"]:
            raise AssertionError("Increasing the SA limit did not change the working viscosity")
    for gpu, mode in product(([False, True] if args.gpu else [False]), ("global", "local")):
        base = [*physics, "main:time_scheme=bdf2", "implicit:newton_max_iter=3",
                "implicit:solver_damp_correction=on", "implicit:sa_max_corrections=2"]
        end = [*base, "main:final_time=.001", f"scheme:pg_delta_mode={mode}"]
        if mode == "local":
            end.append("implicit:pg_jv=adaptive_forward")
        full = root / f"bdf-sa-{mode}-{int(gpu)}"
        log, expected = implicit_trial(args, case, full, gpu, False, end)
        if not re.search(r"filtered = [1-9]", log):
            raise AssertionError(log)
        partial = root / f"bdf-sa-restart-{mode}-{int(gpu)}"
        partial.mkdir()
        (partial / "control.txt").write_text("STOP\n")
        implicit_trial(args, case, partial, gpu, False, [*end, "main:control_every=1"])
        _, actual = implicit_trial(args, case, partial, gpu, False, [*end, "--recover"])
        compare(actual, expected)


def sliding_corrections(args, root, mode="global"):
    """Проверяет расходы SA на трёх блоках с переменным графом BDF2 и невязку сопряжения."""
    from sliding_flow import sliding_archives

    case = root / f"rotating-{mode}"
    shutil.copytree(ROOT / "templates/rotation/bodies2d", case)
    bc = case / "bc.txt"
    bc.write_text(bc.read_text(encoding="utf-8").replace("novisc_wall", "adiabatic_wall"), encoding="utf-8")
    (case / "gas.txt").write_text("gamma=1.4\np_inf=1\nmach=.5\nreynolds=80\nprandtl=.72\nt_amb=300\n")
    (case / "output.txt").write_text(
        "[flow]\nfile=flow.fields\nvariables=primary,nu_tilde,nut\n"
        "every_steps=100\nmulti=1\nlayout=global\nformat=binary\n")
    shutil.copyfile(ROOT / "templates/implicit.txt", case / "implicit.txt")
    blocks = ("rotor", "ring", "stator")
    archives = sliding_archives(args, case, case, blocks)
    reference = {}
    for gpu, mpi in backend_modes(args, reference=True):
        ranks = 2 if mpi else 1
        out = root / f"rotating-{mode}-{int(gpu)}-{ranks}"
        command = [args.aero, f"--input={case}", f"--output={out}", "main:reconstruction=ebrpg3",
                   "main:time_scheme=bdf2", "scheme:pg_delta=.01", f"scheme:pg_delta_mode={mode}", "main:report_every=1",
                   "main:viscosity=normal", "main:Turbulence=on", "main:final_time=.002",
                   "implicit:newton_max_iter=3", "implicit:newton_without_predictor=on",
                   "implicit:sa_max_corrections=2"]
        if mode == "local":
            # У каждого блока свой диапазон средних перед компактной таблицей мод.
            command.append("implicit:pg_mode_preconditioner=lf_diagonal")
        log = execute(backend_command(args, command, ranks, gpu, archives))
        check_backend(log, gpu, ranks=ranks)
        check_report(log, "bdf2")
        error = re.search(r"flux imbalance = (\S+)", log)
        if not error or not 0. <= float(error[1]) < 1.e-10 or not re.search(r"SA corrections = [1-9]", log):
            raise AssertionError(log)
        for block in blocks:
            fields = binary_snapshot(next((out / block).glob("flow_*.fields")))[1]
            if not all(math.isfinite(x) for column in fields.values() for x in column):
                raise AssertionError(log)
            compare(fields, reference.setdefault(block, fields))


def steady(args, case, root, sa, mode="global", cycle=False, forward=False):
    """Проверяет принятую коррекцию на акустике и разброс узловых шагов в вязкой задаче SA."""
    scheme = "ebrpg5" if sa else "ebrpg3"
    multigrid = "v_cycle" if cycle else ("on" if args.multigrid else "off")
    options = ["main:time_scheme=steady", "main:report_every=1", "main:exact_solution=off",
               f"scheme:pg_delta_mode={mode}",
               "main:reconstruction=" + scheme, "implicit:local_time_step=auto",
               "implicit:local_time_step_probe_node=8",
               "implicit:local_time_step_neighbor_ratio=1.1", "implicit:steady_multigrid=" + multigrid,
               "implicit:preconditioner=CSGS", "implicit:steady_max_steps=10"]
    if mode == "local":
        options += ["implicit:pg_mode_preconditioner=lf_diagonal", "implicit:jacobian_flux=LF"]
    if cycle:
        options += ["scheme:pg_delta_directional=on"]
    if forward:
        # Порог линейного решения как в NACA0012. Односторонняя
        # разность чувствительна к округлению при малых шагах.
        options += ["implicit:pg_jv=yildirim", "implicit:solver_tol=1e-2"]
    jv = "yildirim" if forward else "central"
    if sa:
        (case / "bc.txt").write_text("[xmin,xmax,ymin,ymax]\nbc_type adiabatic_wall\n")
        (case / "gas.txt").write_text("gamma=1.4\np_inf=1\nmach=.5\nreynolds=2\nprandtl=.72\nt_amb=300\n")
        (case / "turbulence.txt").write_text("model=RANS\nrans_eq=SA\nnut_nu_amb=.21\npr_t=.9\nsa_high_order=off\n")
        (case / "cfl.txt").write_text("cfl_init=.25\ncfl_coeff=1.5\ncfl_num_steps=2\ncfl_max=.5\ncfl_min=.001\n")
        options += ["main:Equations=Euler", "main:viscosity=normal", "main:Turbulence=on",
                    "main:stabilization=low", "implicit:steady_tol=.75"]
    else:
        options += ["implicit:steady_tol=.999", "implicit:local_time_step_residual_limit=work"]
    for gpu, mpi in backend_modes(args, reference=True):
        ranks = 2 if mpi else 1
        out = root / f"steady-{multigrid}-{mode}-{scheme}-{jv}-{int(gpu)}-{ranks}"
        command = [args.aero, f"--input={case}", f"--output={out}", *options]
        log = execute(backend_command(args, command, ranks, gpu, ["main:mesh=grid.mdec"]))
        check_backend(log, gpu, ranks=ranks)
        if f"PG implicit: LTS = auto, multigrid = {multigrid}, mean preconditioner = CSGS" not in log:
            raise AssertionError(log)
        if cycle and any(tag not in log for tag in ("directional = 1", f"Jv = {jv}", "direction = v-cycle")):
            raise AssertionError(log)
        check_report(log, "steady", local=True)
        ratios = [float(x) for x in re.findall(r"PG LTS: .*?ratio = (\S+)", log)]
        if not ratios or "Steady state converged" not in log:
            raise AssertionError(log)
        if sa and (max(ratios) <= 1. or "PG CFL = 0.375" not in log):
            raise AssertionError(log)
        if args.multigrid:
            probes = re.findall(r"Steady multigrid: (\w+), .*?spatial residual = (\S+) -> ([^,]+),", log)
            if not probes or (not sa and not cycle and not any(s == "accepted" and float(b) < float(a) for s, a, b in probes)):
                raise AssertionError(log)
            if any(s == "accepted" and not float(b) < float(a) for s, a, b in probes):
                raise AssertionError(log)
            if any(s == "skipped" and a != b for s, a, b in probes):
                raise AssertionError(log)
        (_, _, _, steps, _), fields = binary_snapshot(out / "final.fields")
        if steps < 1 or not all(math.isfinite(x) for column in fields.values() for x in column):
            raise AssertionError(log)


def check_incompatible_recovery(args, case, result, options):
    """Запускает args.aero с входом case и несовместимыми с точкой result ключами options.

    При смене сдвигов или состава групп чтение должно закончиться ошибкой
    идентификатора сетки. Другой отказ или успешный запуск прерывают QA.
    """
    command = [args.aero, f"--input={case}", f"--output={result}", "--recover", *options]
    try:
        execute(command)
    except ValueError as error:
        if "incompatible mesh or gas" not in str(error):
            raise
        return
    raise AssertionError(f"PG accepted an incompatible checkpoint with {options}")


def steady_recovery(args, case, root):
    """Останавливает вязкий расчёт после смены LTS и проверяет восстановление CFL и предела шагов."""
    result = root / "controlled"
    result.mkdir()
    (result / "control.txt").write_text("local_time_step=auto\nlocal_time_step_max_ratio=1.2\ncfl=.25\nSTOP\n")
    command = [args.aero, f"--input={case}", f"--output={result}", "main:time_scheme=steady",
               "main:report_every=1", "main:control_every=1", "main:exact_solution=off",
               "main:Equations=Euler", "main:viscosity=normal", "main:stabilization=low", "main:Turbulence=on",
               "implicit:local_time_step=off", "implicit:jacobian_update_every=3", "implicit:steady_tol=.75",
               "implicit:steady_max_steps=10", "implicit:steady_multigrid=" + ("on" if args.multigrid else "off")]
    log = execute(command)
    if "STOP: final fields and recovery saved at step 1" not in log:
        raise AssertionError(log)
    # Смена расщепления сохраняет моды, но меняет M₀. Проверяем на копии,
    # чтобы продолжение с прежним оператором читало тот же исходный шаг.
    switched = root / "controlled-lf"
    shutil.copytree(result, switched)
    other = [f"--output={switched}" if arg == f"--output={result}" else arg for arg in command]
    changed = execute([*other, "--recover", "main:reconstruction_variables=flux"])
    if "PG steady reference recomputed" not in changed or "directional global LF" not in changed:
        raise AssertionError(changed)
    log = execute([*command, "--recover"])
    if "PG steady reference recomputed" in log:
        raise AssertionError("New PG checkpoint lost the physical reference")
    ratios = [float(x) for x in re.findall(r"PG LTS: .*?ratio = (\S+)", log)]
    if "LTS = auto" not in log or not ratios or not 1. < max(ratios) <= 1.2 or "PG CFL = 0.375" not in log:
        raise AssertionError(log)


def steady_convergence(args, case, root):
    """Требует снижения полной относительной невязки до 10⁻⁶ при одновременной работе LTS, MG и SA."""
    log = execute([args.aero, f"--input={case}", f"--output={root / 'converged'}", "main:time_scheme=steady",
                   "main:exact_solution=off", "main:Equations=Euler", "main:viscosity=normal",
                   "main:stabilization=low", "main:Turbulence=on", "cfl:cfl_coeff=2", "cfl:cfl_num_steps=10",
                   "cfl:cfl_max=2", "implicit:local_time_step=auto", "implicit:local_time_step_neighbor_ratio=1.1",
                   "implicit:local_time_step_residual_limit=work", "implicit:preconditioner=CSGS",
                   "implicit:steady_multigrid=on", "implicit:steady_tol=1e-6", "implicit:steady_max_steps=500"])
    final = re.search(r"Steady state converged, relative spatial residual = (\S+)", log)
    if not final or not 0. <= float(final[1]) <= 1.e-6:
        raise AssertionError(log)


def main():
    """Проверяет разные исполнители и сохранение истории на неполном последнем шаге."""
    parser = backend_parser(__doc__)
    parser.add_argument("--multigrid", action="store_true")
    parser.add_argument("--sa", action="store_true")
    parser.add_argument("--turkel", action="store_true")
    parser.add_argument("--rotation", action="store_true")
    args = parser.parse_args()
    with mpi_workspace("pg-mixed-") as work:
        root = Path(work)
        case = root / "case"
        prepare(case, args)
        local_dimensions(args, root)
        limited_modes(args, case, root)
        wall_channel(args, case, root, "aes")
        wall_channel(args, case, root)
        if args.sa:
            shared_mass(args, case, root)
            steady_wall(args, case, root)
        errors = []
        for scheme, method in (("ebrpg3", "ssprk3"), ("ebrpg5", "dopri5")):
            target = root / scheme
            reference = solve(args, case, target, scheme, method, options=("main:report_every=1",))
            text = (target / "sol_error.txt").read_text()
            errors.append(float(re.findall(r"(?m)^rho (\S+)", text)[-1]))
            for gpu, mpi in backend_modes(args):
                result = root / f"{scheme}-gpu{int(gpu)}-mpi{int(mpi)}"
                compare(solve(args, case, result, scheme, method, gpu, mpi, options=("main:report_every=1",)), reference)
            # Проверяем рёберные сдвиги отдельно, включая перенос столбцовых сумм через MPI.
            local_options = ("scheme:pg_delta_mode=local",)
            local_result = root / f"{scheme}-local"
            local_fields = solve(args, case, local_result, scheme, method, options=local_options)
            local_error = float(re.findall(r"(?m)^rho (\S+)", (local_result / "sol_error.txt").read_text())[-1])
            if not 0 < local_error < .001 or local_fields["rho"] == reference["rho"]:
                raise AssertionError(f"PG local {scheme} acoustic error {local_error}")
            for gpu, mpi in backend_modes(args):
                result = root / f"{scheme}-local-{int(gpu)}-{int(mpi)}"
                compare(solve(args, case, result, scheme, method, gpu, mpi, options=local_options), local_fields)
            # Убеждаемся, что оператор с разными осевыми длинами действительно
            # отличается от исходного и одинаков на всех исполнителях.
            directed = (*local_options, "scheme:pg_delta_directional=on")
            check_incompatible_recovery(args, case, local_result,
                                        [f"main:reconstruction={scheme}", f"main:time_scheme={method}", *directed])
            baseline_axis = solve(args, case, root / f"{scheme}-axis", scheme, method, options=directed)
            if baseline_axis["rho"] == local_fields["rho"]:
                raise AssertionError("Не включился направленный сдвиг " + scheme)
            for gpu, mpi in backend_modes(args):
                result = root / f"{scheme}-axis-{int(gpu)}-{int(mpi)}"
                compare(solve(args, case, result, scheme, method, gpu, mpi, options=directed), baseline_axis)
        if not (0 < errors[1] < errors[0] < .001):
            raise AssertionError(f"PG acoustic L2 errors {errors}")
        # Ограничение меняет только объединение вершин. Снятие лимита через
        # командную строку должно полностью вернуть исходное поле PG5.
        config = case / "scheme.txt"
        config.write_text("pg_delta=.025\npg_max_addresses=12\n")
        solve(args, case, root / "limited", "ebrpg3", "ssprk3", expected_max=12)
        compare(solve(args, case, root / "unlimited", "ebrpg5", "dopri5",
                      options=("scheme:pg_max_addresses=0",)), reference)
        config.write_text("pg_delta=.025\npg_max_addresses=0\n")
        predictor(args, case, root)
        adaptive_jv(args, case, root)
        mode_preconditioner(args, case, root)
        baseline = solve(args, case, root / "full", "ebrpg3", "bdf2")
        resumed = root / "resumed"
        solve(args, case, resumed, "ebrpg3", "bdf2", options=("main:final_time=.0125",))
        compare(solve(args, case, resumed, "ebrpg3", "bdf2", options=("--recover",)), baseline)
        if args.mpi:
            # Владельцы средних и строки модальной контрольной точки распределены
            # по-разному. При продолжении нужны и BDF2, и средние для p_prime.
            parallel = root / "resumed-mpi"
            solve(args, case, parallel, "ebrpg3", "bdf2", mpi=True, options=("main:final_time=.0125",))
            compare(solve(args, case, parallel, "ebrpg3", "bdf2", mpi=True, options=("--recover",)), baseline)
        steady(args, case, root, False)
        if args.multigrid:
            steady(args, case, root, False, "local", cycle=True, forward=True)
        (case / "bc.txt").write_text("[xmin,xmax,ymin,ymax]\nbc_type novisc_wall\n")
        constant = "rho=1\nux=0\nuy=0\np=1\n"
        (case / "init.txt").write_text("initial_type=formula\n" + constant)
        (case / "exact.txt").write_text(constant)
        gas = solve(args, case, root / "wall", "ebrpg3", "ssprk3", options=("main:Equations=Euler",))
        compare(solve(args, case, root / "wall-local", "ebrpg3", "ssprk3",
                      options=("main:Equations=Euler", "scheme:pg_delta_mode=local")), gas)
        for name, value in (("rho", 1.), ("ux", 0.), ("uy", 0.), ("p", 1.), ("dp_dt", 0.), ("p_prime", 0.)):
            if max(abs(x - value) for x in gas[name]) > 1.e-10:
                raise AssertionError("PG failed wall equilibrium")
        # Проверяем перенос принятого слоя между шагами, план памяти и вывод
        # dp_dt после завершения всех стадий, когда поле снова лежит на CPU.
        if args.gpu:
            for method in ("euler", "ssprk3", "dopri5"):
                options = ("main:Equations=Euler", "scheme:pg_delta_mode=local")
                compare(solve(args, case, root / ("wall-gpu-" + method), "ebrpg3", method,
                              gpu=True, options=options), gas)
        inclined_layer(args, case, root)
        if args.sa:
            steady(args, case, root, True)
            steady(args, case, root, True, "local")
            if args.multigrid:
                steady(args, case, root, True, "local", cycle=True)
                steady(args, case, root, True, "local", cycle=True, forward=True)
            steady_recovery(args, case, root)
            if args.multigrid:
                steady_convergence(args, case, root)
            corrections(args, case, root)
            if args.rotation:
                sliding_corrections(args, root)
                sliding_corrections(args, root, "local")
        print("PASS mixed PG3/PG5, BDF2 recovery, wall equilibrium, steady LTS, Newton predictors")


if __name__ == "__main__":
    main()
