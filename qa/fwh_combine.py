"""Проверяет язык меток FW-H, сопоставление микрофонов и выборочную запись .dat."""
import argparse
import math
import shutil
from pathlib import Path

from mpi_common import ROOT, mpi_workspace
from mpi_geometry import run


def table(path, names, rows):
    """Пишет тестовый сигнал в формате таблицы микрофонов FW-H."""
    with path.open("w", encoding="utf-8") as file:
        print("t", *("p_prime_" + name for name in names), sep="\t", file=file)
        for row in rows:
            print(*row, sep="\t", file=file)


def read(path):
    """Читает все строки небольшого контрольного результата без округления значений."""
    with path.open(encoding="utf-8") as file:
        line = file.readline()
        assert line.startswith("#"), line
        header = line[1:].split()
        return header, [tuple(map(float, line.split())) for line in file]


def template_case(executable, work):
    """Исполняет поставляемый образец с разным числом кусков и порядком микрофонов."""
    config = work / "combine.txt"
    shutil.copyfile(ROOT / "templates/combine.txt", config)
    signals = work / "signals"
    signals.mkdir()
    pieces = {"inner_side": (8, -5), "inner_cap": (-6, 1),
              "outer_left": (-3, 5), "outer_right": (5, -2), "outer_cap": (-10, 3)}
    times = (0., .1, 1.2345678901234567)
    for i, (name, pair) in enumerate(pieces.items()):
        names, values = (("up", "side"), pair) if i % 2 == 0 else (("side", "up"), pair[::-1])
        table(signals / (name + ".tsv"), names, [(t, *(v*(j+1) for v in values)) for j, t in enumerate(times)])
    run([executable, config])
    results = work / "results"
    assert sorted(p.name for p in results.iterdir()) == ["average.dat", "inner.dat"]
    for file, values in (("average.dat", (-3, 1)), ("inner.dat", (2, -4))):
        assert read(results / file) == (["t", "p_prime_up", "p_prime_side"],
                                       [(t, *(v*(j+1) for v in values)) for j, t in enumerate(times)])
    print("OK template: two selected outputs, signed sums and equal surface weights")


def threaded(executable, work, no_openmp):
    """Сверяет исходные и промежуточные сигналы через несколько пакетов и неполный хвост."""
    config = work / "threads.txt"
    table(work / "left.tsv", ["a", "b"], [(i, i, 2*i) for i in range(531)])
    table(work / "right.tsv", ["b", "a"], [(i, 4*i, 3*i) for i in range(531)])
    config.write_text("[signals]\nl=left.tsv\nr=right.tsv\nshort=results/inner.dat\n"
                      "[operations]\nx=sum(l,r)\ny=mean(l,x)\n"
                      "[write]\nx=x.dat\ny=y.dat\nshort=short.dat\n", encoding="utf-8")
    paths = [work / name for name in ("x.dat", "y.dat", "short.dat")]
    run([executable, config])
    reference = [p.read_bytes() for p in paths]
    if no_openmp:
        assert "requires an OpenMP build" in run([executable, "--threads", "4", config], success=False)
    run([executable, "--threads", "1" if no_openmp else "4", config])
    assert [p.read_bytes() for p in paths] == reference
    assert read(paths[1])[1] == [(i, 2.5*i, 4*i) for i in range(531)]
    assert read(paths[2]) == read(work / "results/inner.dat")
    table(work / "right.tsv", ["b", "a"], [(i, i, i) for i in range(256)] + [(255, 0, 0)])
    assert "increase strictly" in run([executable, config, "-j", "1" if no_openmp else "2"], success=False)
    for bad in ("0", "-1", "1.5", "999999999999999999"):
        assert "threads" in run([executable, "--threads", bad, config], success=False)
    assert [p.read_bytes() for p in paths] == reference
    print("OK threaded batches, commented headers, CLI and output preservation")


def operations(executable, work):
    """Проверяет повторное использование, разные сетки независимых меток и чтение .dat."""
    config = work / "operations.txt"
    common = '[signals]\nx = "x #1.tsv"\ny = y.tsv\nz = z.tsv\nshort = results/inner.dat\n'
    values = (1.e20, 1., -1.e20)
    for name, value in zip(("x #1.tsv", "y.tsv", "z.tsv"), values):
        table(work / name, ["m"], [(t, value) for t in (2., 4., 7., 8.)])
    config.write_text(common + "[operations]\ns = sum(x, y, z)\nm = mean(s, s, y)\n"
                      "[write]\nm = m.dat\nshort = copied.dat\n", encoding="utf-8-sig")
    run([executable, config])
    assert read(work / "copied.dat") == read(work / "results/inner.dat")
    assert read(work / "m.dat")[1] == [(t, math.fsum(values)) for t in (2., 4., 7., 8.)]
    assert not (work / "s.dat").exists()
    config.write_text(common + "[operations]\ns = sum(x, y)\n[write]\n", encoding="utf-8")
    before = sorted(work.rglob("*"))
    run([executable, config])
    assert sorted(work.rglob("*")) == before
    print("OK intermediates, direct write, independent grids and empty [write]")


def errors(executable, work):
    """Ошибки строки, конфигурации и путей сохраняют старые результаты и исходные сигналы."""
    a, b = work / "a.dat", work / "b.tsv"
    table(a, ["m"], [(0, 7), (1, -8)])
    original = a.read_bytes()
    config = work / "errors.txt"
    prefix = "[signals]\na=a.dat\nb=b.tsv\n[operations]\n"
    outputs = "[write]\na=copy.dat\ns=old.dat\n"
    (work / "old.dat").write_text("previous\n", encoding="utf-8")

    def reject(settings, message):
        """Проверяет диагностику и отсутствие частичных выходных файлов."""
        config.write_text(settings, encoding="utf-8")
        log = run([executable, config], success=False)
        assert message in log, log
        assert a.read_bytes() == original and (work / "old.dat").read_text() == "previous\n"
        assert not (work / "copy.dat").exists()

    for data, message in [
        ("t p_prime_q\n0 0\n1 1\n", "missing microphone m"),
        ("t p_prime_m p_prime_m\n0 0 0\n", "duplicate microphone m"),
        ("t p_prime_m\n0 0\n1.25 1\n", "a=1, b=1.25"),
        ("t p_prime_m\n0 0\n", "a=1, b=EOF"),
        ("t p_prime_m\n0 0\n0 1\n", "increase strictly"),
        ("t p_prime_m\n0 0\n1 nan\n", "invalid number"),
        ("t p_prime_m\n0 0\n1 2 3\n", "extra column"),
        ("t p_prime_m\n0 0\n1\n", "missing column")]:
        b.write_text(data, encoding="utf-8")
        reject(prefix + "s=sum(a,b)\n" + outputs, message)
    table(b, ["m"], [(0, -1), (1, 2)])
    for expr, message in [("s=sum(s,b)", "undefined label 's'"), ("s=rms(a,b)", "unknown operation"),
                          ("a=sum(a,b)", "duplicate label"), ("s=sum(a,)", "expected label"),
                          ("s=mean()", "expected label"), ("s=mean(a)tail", "expected sum"),
                          ("s=mean(a)(b)", "unexpected text")]:
        reject(prefix + expr + "\n" + outputs, message)
    reject(prefix + "s=sum(a,b)\n[write]\ns=./a.dat\n", "refers to input")
    reject(prefix + "s=sum(a,b)\n[write]\na=copy.dat\ns=results/../copy.dat\n", "Duplicate output path")
    reject(prefix + "s=sum(a,b)\n[write]\nu=absent.dat\n", "undefined label 'u'")
    print("OK configuration errors, incompatible signals and preservation of previous results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combine", type=Path, required=True)
    parser.add_argument("--no-openmp", action="store_true")
    args = parser.parse_args()
    executable = args.combine.resolve()
    with mpi_workspace("fwh-combine-") as directory:
        work = Path(directory)
        template_case(executable, work)
        threaded(executable, work, args.no_openmp)
        operations(executable, work)
        errors(executable, work)
