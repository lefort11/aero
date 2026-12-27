"""Проверяет движение источников FW-H от записи в Aero до давления на CPU и GPU."""
import math
from pathlib import Path
import shutil
import struct

from fwh import COMMIT, plane
from fwh_terms import table
from mpi_common import fwh_parser, ROOT, mpi_workspace
from mpi_geometry import run


def difference(lhs, rhs):
    """Возвращает максимальное отклонение столбцов при строго общей сетке наблюдения."""
    assert len(lhs) == len(rhs)
    assert all(a[0] == b[0] for a, b in zip(lhs, rhs))
    return max(abs(x-y) for a, b in zip(lhs, rhs) for x, y in zip(a[1:], b[1:]))


def wall_and_flux(work, args, launch, backend):
    """Проверяет обе квадратуры, знак нормали, давление стенки и компактную нагрузку C при ветре."""
    case = work/"case"
    shutil.copytree(ROOT/"qa/cases/wave_3d", case)
    thrust = ROOT/"templates/rotation/thrust"
    for name in ("main", "rotation", "bc", "init"):
        shutil.copyfile(thrust/(name+".txt"), case/(name+".txt"))
    (case/"gas.txt").write_text("gamma=1.4\nmach=1\nmach_inf=.15\nphi=90\n")
    plane(case/"side.mesh", 0, 9)
    plane(case/"point.mesh", 0, 1)
    zones = ("[blade]\nwall_label=xmax\nvariables=fwh_wall\nfile=blade.fields\nevery_time=.001\nmulti=2\n"
             "[packed]\nwall_label=xmax\nvariables=fwh_wall\nfile=packed.fields\nevery_time=.001\nmulti=2\nzip=zstd\n"
             "[point]\nsurface=point.mesh\nlocation=cell\nvariables=fwh_1r\nfile=point.fields\nevery_time=.001\nmulti=2\n")
    for loc in ("cell", "node"):
        for name, fields, codec in (("prim", "rho,ux,uy,uz,p", "0"), ("flux", "fwh_1r", "zstd"),
                                    ("near", "fwh_1r2", "lzma")):
            zones += (f"[{name}_{loc}]\nsurface=side.mesh\nlocation={loc}\nvariables={fields}\n"
                      f"file={name}_{loc}.fields\nevery_time=.001\nmulti=2\nzip={codec}\n")
    (case/"output.txt").write_text(zones)
    mesh = "grid.mesh"
    if launch:
        mesh = "grid.mdec"
        run([args.meshdec, case/"grid.mesh", case/mesh, "--target-ranks=2"])
    options = [f"main:mesh={mesh}", "main:omp_threads=1", "rotation:omega=-0.7"]
    if args.gpu:
        (case/"gpu.txt").write_text("devices="+args.devices+"\n")
        options.append("main:backend=gpu")
    out = work/"output"
    run([*launch, args.aero, f"--input={case}", f"--output={out}", *options])
    assert (out/"blade.mesh").is_file()
    assert (out/"packed.mesh").read_bytes() == (out/"blade.mesh").read_bytes()
    assert (out/"packed.fields").read_bytes()[:8] == b"AEROFH04"
    data = (out/"blade.fields").read_bytes()
    assert struct.unpack_from("<Q", data, 24)[0] == 48
    assert struct.unpack_from("<d", data, 80)[0] == -.7
    assert b"fwh_dp" in data
    # В первой строке давления на стенке уже вычтено p_inf.
    assert abs(struct.unpack_from("<d", data, data.index(b"fwh_dp")+6+16)[0]-(2-1/1.4)) < 1.e-14
    config = work/"fwh.txt"

    def signal(name):
        """Читает все строки таблицы по имени без расширения."""
        return table(work/(name+".tsv"))

    common = "[fwh]\nc0=1000\nmach=.00015\ndirection=0 1 0\ndt=.00043\nomp_ntr=1\n"
    for terms in ("total,1/r,1/r2", "1/r2"):
        controls = common+backend+f"terms={terms}\n"
        for loc in ("cell", "node"):
            for name in (("prim", "flux", "near") if terms == "1/r2" else ("prim", "flux")):
                label = name+"_"+loc
                controls += (f"[surface {label}]\nmesh=case/side.mesh\nnormals=flip\n"
                             f"history=output/{label}.fields\n")
        controls += ("[surface blade]\nmesh=output/blade.mesh\nhistory=output/blade.fields\n"
                     "sources=loading,thickness,total\n[surface packed]\nmesh=output/packed.mesh\n"
                     "history=output/packed.fields\nnormals=mesh\n[microphones]\na=1.5 .8 .6\nb=.6 1.8 .5\n")
        config.write_text(controls)
        run([*launch, args.fwh, config])
        for loc in ("cell", "node"):
            for suffix in (("_1r2",) if terms == "1/r2" else ("", "_1r", "_1r2")):
                ref = signal("prim_"+loc+suffix)
                assert difference(ref, signal("flux_"+loc+suffix)) < 2.e-11
                if terms == "1/r2":
                    assert difference(ref, signal("near_"+loc+suffix)) < 2.e-11
        for suffix in (("_1r2",) if terms == "1/r2" else ("", "_1r", "_1r2")):
            total, pressure, volume = (signal("blade_"+name+suffix) for name in ("total", "loading", "thickness"))
            assert difference(total, signal("packed"+suffix)) == 0.
            combined = [[a[0], a[1]+b[1], a[2]+b[2]] for a, b in zip(pressure, volume)]
            assert difference(total, combined) < 2.e-11
        # Внешняя грань газа xmax смотрит в +x, нормаль стенки FW-H направлена в -x.
        assert signal("blade_loading_1r2")[0][1] < 0
    print("OK FW-H rotating wall, thickness + loading, J,F and C, CELL and NODE", flush=True)

    # У неподвижной стенки в покоящейся среде кинематический источник равен нулю.
    # Отдельный запуск также проверяет отсутствие расширения движения в заголовке.
    still = work/"fixed-wall"
    (case/"output.txt").write_text("[blade]\nwall_label=xmax\nvariables=fwh_wall\nfile=blade.fields\n"
                                   "every_time=.001\nmulti=2\nprecision=float32\n")
    run([*launch, args.aero, f"--input={case}", f"--output={still}", f"main:mesh={mesh}",
         "main:rotation=off", "main:omp_threads=1"])
    assert struct.unpack_from("<Q", (still/"blade.fields").read_bytes(), 24)[0] == 32+8
    config.write_text("[fwh]\nc0=1000\ndt=.00043\nomp_ntr=1\n"+backend+
                      "[surface still]\nmesh=fixed-wall/blade.mesh\nhistory=fixed-wall/blade.fields\n"
                      "sources=loading,thickness,total\n[microphones]\na=1.5 .8 .6\nb=.6 1.8 .5\n")
    run([*launch, args.fwh, config])
    assert all(x == 0. for row in signal("still_thickness") for x in row[1:])
    assert difference(signal("still_loading"), signal("still_total")) == 0.
    assert signal("still_total")[0][1] < 0.


def reference(t, mic):
    """Независимо решает задачу запаздывания для вращающегося монополя при c0=1."""
    u = t-math.dist(mic, (.5, .5, .5))
    for _ in range(25):
        a = .17+1.7*(u-.23)
        x, y = -.22*math.cos(a), -.22*math.sin(a)
        r = (mic[0]-.5-x, mic[1]-.5-y, mic[2]-.5)
        length = math.hypot(*r)
        vr = 1.7*(-y*r[0]+x*r[1])/length
        doppler = 1-vr
        step = (u+length-t)/doppler
        if abs(step) < 2.e-15:
            break
        u -= step
    assert abs(step) < 1.e-13
    ar = -1.7**2*(x*r[0]+y*r[1])/length
    q = math.sin(5.2*u)
    far = (5.2*math.cos(5.2*u)+q*ar/doppler)/(4*math.pi*length*doppler**2)
    near = q*(vr-(.22*1.7)**2)/(4*math.pi*length**2*doppler**3)
    return far+near, far, near


def monopole(work, args, backend):
    """Подменяет кадры одного элемента аналитическим источником и проверяет неравномерный шаг, стык и члены."""
    blob = (work/"output/point.fields").read_bytes()
    header = bytearray(blob[:blob.index(b"fwh_Fz")+6])
    assert struct.unpack_from("<Q", header, 24)[0] == 18
    struct.pack_into("<9d", header, 32, .5, .5, .5, 0., 0., 1., 1.7, .17, .23)
    # Скорость перпендикулярна площади единственной панели, поэтому J=Q.
    for name, start, stop in (("first", 0, 523), ("next", 511, 1026)):
        with (work/(name+".fields")).open("wb") as file:
            file.write(header)
            for i in range(start, stop):
                u = .012*(i+.025*(i % 2))
                file.write(struct.pack("<Q5dQ", i, u, math.sin(5.2*u), 0., 0., 0., COMMIT ^ i))
    # Те же значения в старом заголовке без вектора движения должны дать
    # неподвижный монополь даже в одном запуске с вращающимся.
    fixed = header[:32]+header[104:]
    struct.pack_into("<Q", fixed, 24, 2)
    for name in ("first", "next"):
        frames = (work/(name+".fields")).read_bytes()[len(header):]
        (work/(name+"_fixed.fields")).write_bytes(fixed+frames)
    config = work/"monopole.txt"
    config.write_text("[fwh]\nc0=1\ndt=.0025\nomp_ntr=1\nterms=total,1/r,1/r2\n"
                      "[surface mono]\nmesh=case/point.mesh\nnormals=mesh\nhistory=first.fields\n"
                      "history=next.fields\n[surface fixed]\nmesh=case/point.mesh\nnormals=mesh\n"
                      "history=first_fixed.fields\nhistory=next_fixed.fields\n"
                      "[microphones]\na=3.1 .7 .8\nb=.3 2.8 1.3\n")
    targets = ((3.1, .7, .8), (.3, 2.8, 1.3))
    run([args.fwh, config])
    cpu = [table(work/(key+".tsv")) for key in ("mono", "mono_1r", "mono_1r2")]
    stationary = table(work/"fixed.tsv")
    assert [row[0] for row in stationary] == [row[0] for row in cpu[0]]
    for col, mic in enumerate(targets, 1):
        distance = math.dist(mic, (.28, .5, .5))
        assert max(abs(4*math.pi*distance*row[col]/5.2-math.cos(5.2*(row[0]-distance)))
                   for row in stationary) < 1.e-4
        exact = [reference(row[0], mic) for row in cpu[0]]
        for k, values in enumerate(cpu):
            error = math.sqrt(sum((row[col]-expected[k])**2 for row, expected in zip(values, exact)) /
                              sum(expected[k]**2 for expected in exact))
            print(f"Rotating monopole mic {col}, term {k}, L2 = {error:.6g}", flush=True)
            assert error < (1.e-5 if k == 2 else 1.e-4)
    if args.gpu:
        config.write_text(config.read_text().replace("[fwh]\n", "[fwh]\n"+backend.replace(args.devices, args.devices.split(",")[0])))
        run([args.fwh, config])
        for key, values in zip(("mono", "mono_1r", "mono_1r2"), cpu):
            assert difference(values, table(work/(key+".tsv"))) < 2.e-11
        assert difference(stationary, table(work/"fixed.tsv")) < 2.e-11
    # Нельзя склеивать разные законы вращения даже при совпадающем отпечатке сетки.
    path = work/"next.fields"
    data = bytearray(path.read_bytes())
    struct.pack_into("<d", data, 80, -1.7)
    path.write_bytes(data)
    assert "incompatible FW-H motion" in run([args.fwh, config], success=False)
    # За пределом дозвукового движения соответствие времён может стать многозначным.
    for name in ("first", "next"):
        path = work/(name+".fields")
        data = bytearray(path.read_bytes())
        struct.pack_into("<d", data, 80, 5.)
        path.write_bytes(data)
    assert "subsonic panel motion" in run([args.fwh, config], success=False)


if __name__ == "__main__":
    parser = fwh_parser(__doc__)
    args = parser.parse_args()
    with mpi_workspace("fwh-rotation-") as directory:
        launch = [args.mpiexec, "-n", "2"] if args.mpi else []
        backend = "backend=gpu\ndevices="+args.devices+"\n" if args.gpu else ""
        wall_and_flux(Path(directory), args, launch, backend)
        monopole(Path(directory), args, backend)
