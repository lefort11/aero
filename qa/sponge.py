"""Проверка релаксации из §5.2 на полях, полученных настоящими шагами решателя."""

import math
from pathlib import Path

import measurements
from mpi_common import backend_modes, backend_parser, mpi_workspace
from mpi_fields import binary_snapshot
from mpi_geometry import run
from viscosity import max_difference, setup, solve


DT = .001
GAS = "initial_type=formula\nrho=1+.1*x\np=1+.2*y\nux=.06*y\nuy=.04*x\n"
FLAT = "shape=flat\naxis=0 2 0\nstart=.25\n"
PROFILE = "thickness=.5\nepsilon=1e-4\na=1.2\nv=.3\nd=3\n"


def conserved(fields, i):
    """Восстанавливает консервативную строку по скалярным колонкам вывода."""
    rho = fields["rho"][i]
    momentum = [rho * fields[v][i] for v in ("ux", "uy", "uz") if v in fields]
    return rho, *momentum, fields["E"][i]


def check_formula(coords, raw, target, result, depth, width=.5, speed=1.5, dt=DT):
    """Сравнивает все компоненты с прямой взвешенной суммой, включая узлы вне слоя."""
    maximum = 0.
    active = 0
    for i, point in enumerate(coords):
        s = depth(*point) / width
        keep = 1.
        if 0 < s <= 1:
            active += 1
            keep = math.exp(math.log(1.e-4) * 4 * speed * dt * s**3 / width)
        for q, ref, actual in zip(conserved(raw, i), conserved(target, i), conserved(result, i)):
            error = abs(actual - (keep * q + (1 - keep) * ref))
            if not math.isfinite(error):
                raise AssertionError(f"nonfinite solution at {i}")
            maximum = max(maximum, error)
    assert 0 < active < len(coords)
    assert measurements.error_below(maximum, 3.e-13), maximum


def check(case, args):
    """Прогоняет все геометрии, укороченный шаг, внешний эталон и продолжение BDF2."""
    coords = setup(case, args.meshdec.resolve() if args.mpi else None)
    (case / "bc.txt").write_text("".join(f"[{side}]\nbc_type novisc_wall\n" for side in
                                        ("xmin", "xmax", "ymin", "ymax")))
    init = case / "init.txt"
    init.write_text(GAS)
    sponge = case / "sponge.txt"

    def calculate(name, scheme="ssprk3", end=DT, enabled=True, gpu=False, mpi=False, extra=()):
        """Использует тот же запуск и формат полного поля, что и проверки вязкости."""
        options = ("main:viscosity=off", "main:omp_threads=2", f"main:time_scheme={scheme}",
                   f"main:final_time={end}", "main:sponge=" + ("on" if enabled else "off"), *extra)
        return solve(case, args, name, gpu, mpi, options)

    # Эталон initial должен оставаться исходным даже после нескольких стадий SSPRK.
    initial = calculate("initial", end=0., enabled=False)
    raw = calculate("raw", enabled=False)
    assert binary_snapshot(case / "raw/state.fields")[0][3] == 1
    angle = math.radians(23)
    cone = "shape=axicone\naxis=1 0 0\nstart=.15\nangle_deg=23\n"
    shapes = (
        ("flat", FLAT, lambda x, y, z: y - .25),
        ("reverse", "shape=flat\naxis=0 1 0\nstart=.75\nreverse=on\n", lambda x, y, z: .75 - y),
        ("cylinder", "shape=cylinder\naxis=0 0 3\norigin=.5 .5 0\nstart=.1\n",
         lambda x, y, z: math.hypot(x - .5, y - .5) - .1),
        ("radial", cone + "thickness_mode=radial\n", lambda x, y, z: y - .15 - x * math.tan(angle)),
        ("normal", cone + "thickness_mode=normal\n",
         lambda x, y, z: (y - .15 - x * math.tan(angle)) * math.cos(angle)),
    )
    for name, geometry, distance in shapes:
        sponge.write_text(geometry + PROFILE)
        fields = calculate(name)
        check_formula(coords, raw, initial, fields, distance)
        if args.gpu:
            assert measurements.error_below(max_difference(fields, calculate(name + "-gpu", gpu=True)), 2.e-11)

    if args.pg:
        # Кольцо выбирает несмежные узлы. Покрытия хватает для маски,
        # но в PG после шага выполняется отдельный проход по номерам узлов.
        # PG гасит средние, а в поле выдаёт значения полинома в вершинах.
        # При однородном старте они совпадают. Внешнее поле задаёт разный
        # эталон в каждом узле, поэтому видна и перестановка активных строк.
        init.write_text("initial_type=formula\nrho=1.4\np=1.2\nux=0\nuy=0\n")
        sponge.write_text("reference=fields\npath=initial/state.fields\n"
                          "shape=cylinder\naxis=0 0 1\norigin=.5 .5 0\nstart=.1\n" + PROFILE)
        pg = ("main:reconstruction=ebrpg3", "scheme:pg_delta_mode=local", "scheme:pg_max_addresses=0")
        dt = 1.e-6
        for gpu in ((False, True) if args.gpu else (False,)):
            before = calculate(f"pg-raw-{gpu}", end=dt, enabled=False, gpu=gpu, extra=pg)
            after = calculate(f"pg-damped-{gpu}", end=dt, gpu=gpu, extra=pg)
            check_formula(coords, before, initial, after,
                          lambda x, y, z: math.hypot(x - .5, y - .5) - .1, dt=dt)
        init.write_text(GAS)

    # Две одинаковые экспоненты дают то же затухание, что и одна с квадратом epsilon.
    layer = FLAT + PROFILE
    sponge.write_text("layers=2\n" + "".join(f"{n}.{line}\n" for n in (1, 2) for line in layer.splitlines()))
    pair = calculate("pair")
    sponge.write_text(layer)
    single = calculate("single", extra=("sponge:epsilon=1e-8",))
    assert measurements.error_below(max_difference(pair, single), 2.e-14)

    # Отключённый модуль не должен пытаться читать даже испорченный файл.
    sponge.write_text("invalid")
    assert max_difference(raw, calculate("off", enabled=False)) == 0.
    sponge.write_text(FLAT + PROFILE)
    for bad in ("epsilon=1", "thickness=0", "a=0", "v=-1.2", "d=-1", "axis=0 0 0"):
        log = run([args.aero.resolve(), f"--input={case}", f"--output={case / 'bad'}",
                   "main:sponge=on", "sponge:" + bad], success=False)
        assert "sponge.txt" in log or "sponge:" in log, log

    # Эталон отличается от старта по всем четырём компонентам.
    init.write_text("initial_type=formula\nrho=1.4\np=1.2\nux=0\nuy=0\n")
    target = calculate("target", end=0., enabled=False)
    init.write_text(GAS)
    sponge.write_text("reference=fields\npath=target/state.fields\n" + FLAT + PROFILE)
    # Десятичные границы 0.7 и 1 включают последнюю строку при толщине 0.3.
    edge = calculate("edge", extra=("sponge:start=.7", "sponge:thickness=.3"))
    check_formula(coords, raw, target, edge, lambda x, y, z: .3 if y == 1 else y - .7, .3)
    # При достаточно высокой скорости на выходе вес эталона превышает 1/2.
    # Так проверяем вторую ветвь вычисления весов в общем ядре.
    for gpu in ((False, True) if args.gpu else (False,)):
        strong = calculate(f"strong-{gpu}", gpu=gpu, extra=("sponge:a=149.7",))
        check_formula(coords, raw, target, strong, shapes[0][2], speed=150.)
    for scheme in ("euler", "ssprk3", "bdf1", "bdf2"):
        free = raw if scheme == "ssprk3" else calculate(scheme + "-free", scheme, enabled=False)
        fields = calculate(scheme, scheme)
        check_formula(coords, free, target, fields, shapes[0][2])
        if args.gpu:
            other = calculate(scheme + "-gpu", scheme, gpu=True)
            assert measurements.error_below(max_difference(fields, other), 2.e-11)

    # Второй физический слой требует обновлённых потоков, соседей MPI и истории BDF.
    for scheme in ("ssprk3", "bdf2"):
        end = .016
        full = calculate(scheme + "-full", scheme, end)
        assert binary_snapshot(case / (scheme + "-full/state.fields"))[0][3] >= 2
        for gpu, mpi in backend_modes(args):
            other = calculate(f"{scheme}-{gpu}-{mpi}", scheme, end, gpu=gpu, mpi=mpi)
            assert measurements.error_below(max_difference(full, other), 2.e-10)

    # Для точного сравнения после recovery принудительно делим обе траектории в одно время.
    with (case / "output.txt").open("a") as output:
        output.write("[cut]\nfile=cut.fields\nvariables=p\nevery_time=.008\n")
    full = calculate("continuous", "bdf2", .016)
    calculate("split", "bdf2", .008)
    out = case / "split"
    run([args.aero.resolve(), f"--input={case}", f"--output={out}", "--recover", "main:sponge=on",
         "main:time_scheme=bdf2", "main:final_time=.016", "main:viscosity=off", "main:omp_threads=2"])
    resumed = binary_snapshot(next(out.glob("resumed-*/state.fields")))[1]
    assert measurements.error_below(max_difference(full, resumed), 2.e-11)


def check_volume(case, args):
    """Проверяет все пять компонент и склейку трёх периодических пар на цилиндре."""
    coords = setup(case, args.meshdec.resolve() if args.mpi else None, dim=3)
    (case / "init.txt").write_text("initial_type=formula\nrho=1\np=1+.1*sin(2*pi*z)\n"
                                   "ux=.1*sin(2*pi*x)\nuy=.1*sin(2*pi*y)\nuz=.2*sin(2*pi*z)\n")
    (case / "sponge.txt").write_text("shape=cylinder\norigin=0 .5 .5\naxis=1 0 0\nstart=.1\n" + PROFILE)
    common = ("main:viscosity=off", "main:omp_threads=2", f"main:final_time={DT}")
    initial = solve(case, args, "initial", options=(*common, "main:final_time=0"))
    raw = solve(case, args, "raw", options=common)
    options = (*common, "main:sponge=on")
    result = solve(case, args, "active", options=options)
    check_formula(coords, raw, initial, result, lambda x, y, z: math.hypot(y - .5, z - .5) - .1)
    if args.gpu or args.mpi:
        other = solve(case, args, "parallel", args.gpu, args.mpi and (not args.gpu or "," in args.devices), options)
        assert measurements.error_below(max_difference(result, other), 2.e-11)

    # При включённом откате гашение ждёт подтверждения шага. На том же dt
    # результат отдельного прохода должен совпадать с совмещённой стадией.
    (case / "cfl.txt").write_text("cfl_num_steps=10\ncfl_coeff=2\ncfl_max=1\ncfl_init=.45\ncfl_min=.001\n")
    # Четыре из 14² узлов каждого сечения попадают в узкий цилиндр.
    # Здесь хранить список дешевле, чем маску всей сетки.
    sparse = (*options, "sponge:start=0", "sponge:thickness=.08")
    for gpu in ((False, True) if args.gpu else (False,)):
        fused = solve(case, args, "combined-gpu", gpu, options=options) if gpu else result
        separate = solve(case, args, f"separate-{gpu}", gpu, options=(*options, "main:stabilization=cfl"))
        assert max_difference(fused, separate) == 0.
        narrow = solve(case, args, f"sparse-{gpu}", gpu, options=sparse)
        check_formula(coords, raw, initial, narrow, lambda x, y, z: math.hypot(y - .5, z - .5), width=.08)


if __name__ == "__main__":
    parser = backend_parser(__doc__)
    parser.add_argument("--pg", action="store_true", help="Проверять отдельный проход гашения после явной стадии PG")
    arguments = parser.parse_args()
    with mpi_workspace("sponge-") as directory:
        check(Path(directory), arguments)
    with mpi_workspace("sponge-3d-") as directory:
        check_volume(Path(directory), arguments)
    print("Sponge layer checks passed")
