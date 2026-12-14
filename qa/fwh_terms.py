"""Сравнивает компактные источники с записью примитивов в штатном расчёте."""
import argparse
import math
import shutil
import struct
from pathlib import Path

from fwh import plane
from mpi_common import ROOT, mpi_workspace
from mpi_geometry import run


def schema(path):
    """Читает реальный заголовок, включая скорость и число записанных столбцов."""
    with path.open("rb") as f:
        assert f.read(8) in (b"AEROFH02", b"AEROFH03", b"AEROFH04")
        _, _, mode = struct.unpack("<ddQ", f.read(24))
        wind = struct.unpack("<3d", f.read(24)) if (mode & 7) in (5,6,7) else None
        f.read(8+64+32+8)
        columns, = struct.unpack("<Q", f.read(8))
        names = [f.read(struct.unpack("<Q", f.read(8))[0]).decode() for _ in range(columns)]
        return mode, wind, names


def table(path):
    """Читает времена и давления в двух микрофонах."""
    with path.open() as f:
        assert f.readline().split() == ["t", "p_prime_a", "p_prime_b"]
        rows = [list(map(float, line.split())) for line in f]
    assert len(rows) >= 3
    return rows


def equal(actual, expected, sign=1):
    """Проверяет все отсчёты с учётом округления редукции и конвективных источников."""
    assert len(actual) == len(expected)
    for (t, *p), (u, *q) in zip(actual, expected):
        assert t == u
        for a,b in zip(p,q):
            assert math.isclose(a,sign*b,rel_tol=3e-10,abs_tol=2e-13), (a,b)


def check(work,args,linear):
    """Проверяет обе квадратуры, направления нормали, части интеграла и ограничения ветра."""
    case = work/"case"
    shutil.copytree(ROOT/"qa/cases/wave_3d", case)
    plane(case/"side.mesh",0,5)
    slicer=args.aero.with_name("mesh_slice"+args.aero.suffix)
    run([slicer,case/"grid.mesh",case/"cut.submesh","cut",1,0,0,".35"])
    (case/"gas.txt").write_text("gamma=1.4\nmach=1\nmach_inf=.15\nphi=90\n")
    (case/"linear.txt").write_text("rho0=1\np0=1\nux0=0\nuy0=.15\nuz0=0\n")
    if linear:
        (case/"init.txt").write_text("initial_type=formula\nrho=.01*sin(2*pi*x)\nux=.01*cos(2*pi*y)\n"
                                    "uy=.03*cos(2*pi*x)\nuz=.02*cos(2*pi*z)\np=.04*cos(2*pi*x)\n")
    groups = {"prim":"primary", "far":"fwh_1r", "both":"fwh_1r2, fwh_1r", "near":"fwh_1r2"}
    geometries={key:"side.mesh" for key in groups}
    geometries.update(cut_prim="cut.submesh",cut_both="cut.submesh")
    all_groups=dict(groups,cut_prim="primary",cut_both="fwh_1r, fwh_1r2")
    codecs = {"both": "lzma", "near": "zstd"}
    zones = "".join(f"[{key}_{loc}]\nsurface={geometries[key]}\nlocation={loc}\nvariables={variables}\n"
                    f"file={key}_{loc}.fields\nevery_time=.002\nmulti=2\nzip={codecs.get(key, '0')}\n"
                    for loc in ("cell","node") for key,variables in all_groups.items())
    (case/"output.txt").write_text(zones)
    history = work/"out"
    threads = 1 if args.no_openmp else 2
    mpi = [args.mpiexec,"-n","2"] if args.mpi else []
    opts = ["main:reconstruction=first_order", "main:Equations="+("Linear" if linear else "Euler"),
            f"main:omp_threads={threads}"]
    if args.mpi:
        run([args.meshdec,case/"grid.mesh",case/"grid.mdec","--target-ranks=2"])
        opts.append("main:mesh=grid.mdec")
    if args.gpu:
        (case/"gpu.txt").write_text("devices="+args.devices+"\n")
        opts.append("main:backend=gpu")
    cmd=[*mpi,args.aero,f"--input={case}",*opts]
    run([*cmd,f"--output={history}","main:final_time=.012"])
    fixed_names = ["fwh_Bx","fwh_By","fwh_Bz"]
    for loc in ("node","cell"):
        expected = ["fwh_Q",*fixed_names] if linear else ["fwh_J","fwh_Fx","fwh_Fy","fwh_Fz"]
        for key in ("far","both","near"):
            mode,wind,names = schema(history/f"{key}_{loc}.fields")
            assert mode == ((7 if linear else 6) if key=="near" else (5 if linear else 2))
            assert names == (fixed_names if key=="near" else expected)
            if wind:
                assert math.dist(wind,(0,.15,0)) < 1e-14

    def calculate(terms, keys, orientation, speed=.15, success=True, segments=None):
        """Пересчитывает все выбранные серии на одной временной сетке."""
        controls = work/"fwh.txt"
        settings = (f"[fwh]\nc0=1000\nmach={speed/1000}\ndirection=0 1 0\ndt=.0005\nterms={terms}\n"
                    + ("backend=cuda\ndevices="+args.devices+"\n" if args.gpu else "backend=cpu\n")
                    + f"omp_ntr={threads}\n")
        for loc in ("cell","node"):
            for key in keys:
                label=f"{key}_{loc}"
                files=segments[label] if segments else [history/f"{label}.fields"]
                settings+=f"[surface {label}]\nmesh=case/{geometries[key]}\n{orientation}\n"
                settings+="".join(f"history={f.relative_to(work).as_posix()}\n" for f in files)
        controls.write_text(settings+"[microphones]\na=1.2 .3 .7\nb=.1 1.2 .3\n")
        return run([*mpi,args.fwh,controls],success=success)

    def signal(key,loc,suffix=""):
        """Открывает таблицу одного вклада."""
        return table(work/f"{key}_{loc}{suffix}.tsv")

    calculate("total,1/r,1/r2",["cut_prim","cut_both"],"normals=mesh")
    for loc in ("cell","node"):
        for suffix in ("","_1r","_1r2"):
            equal(signal("cut_both",loc,suffix),signal("cut_prim",loc,suffix))
    calculate("total,1/r,1/r2",["prim","both","far"],"normals=mesh")
    original = {}
    for loc in ("node","cell"):
        p,f,n = (signal("prim",loc,s) for s in ("","_1r","_1r2"))
        original[loc] = n
        assert max(abs(value) for row in f for value in row[1:])>1e-10
        assert max(abs(value) for row in n for value in row[1:])>1e-10
        equal(p,[[a[0],a[1]+b[1],a[2]+b[2]] for a,b in zip(f,n)])
        for key in ("both","far"):
            for suffix in ("","_1r","_1r2"):
                equal(signal(key,loc,suffix),signal("prim",loc,suffix))
    for orientation in ("normals=flip","inside=.5 .5 .5"):
        calculate("1/r2",groups,orientation)
        for loc in ("node","cell"):
            for key in groups:
                equal(signal(key,loc,"_1r2"),original[loc],-1)
    assert "only terms" in calculate("total",["near"],"normals=mesh",success=False)
    assert "source wind" in calculate("1/r2",["near"],"normals=mesh",.25,False)
    if linear:
        assert "source wind" in calculate("1/r",["both"],"normals=mesh",.25,False)
    else:
        calculate("1/r, 1/r2",["both","prim"],"normals=flip",.25)
        for loc in ("node","cell"):
            for suffix in ("_1r","_1r2"):
                equal(signal("both",loc,suffix),signal("prim",loc,suffix))
    # При неизменной схеме продолжение дописывается в прежний файл. Для перехода
    # с физических полей на компактные солвер создаёт следующий сегмент истории.
    split=work/"split"
    run([*cmd,f"--output={split}","main:final_time=.006"])
    (case/"output.txt").write_text(zones.replace("variables=primary","variables=fwh_1r"))
    run([*cmd,f"--output={split}","main:final_time=.012","--recover"])
    mixed={}
    for loc in ("node","cell"):
        label=f"prim_{loc}"
        next_segment,=split.glob(f"resumed-*/{label}.fields")
        mixed[label]=[split/f"{label}.fields",next_segment]
        for key in ("far","both","near"):
            file=f"{key}_{loc}.fields"
            assert (split/file).read_bytes()==(history/file).read_bytes()
    calculate("total,1/r,1/r2",["both"],"normals=mesh")
    calculate("total,1/r,1/r2",["prim"],"normals=mesh",segments=mixed)
    for loc in ("node","cell"):
        for suffix in ("","_1r","_1r2"):
            equal(signal("prim",loc,suffix),signal("both",loc,suffix))
    print("OK FW-H source groups, normals and terms", "Linear" if linear else "Euler", flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("aero","fwh","meshdec"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--gpu",action="store_true")
    parser.add_argument("--no-openmp",action="store_true")
    parser.add_argument("--mpi",action="store_true")
    parser.add_argument("--mpiexec",default="mpiexec")
    parser.add_argument("--devices")
    args=parser.parse_args()
    if args.devices is None:
        args.devices="0,1" if args.mpi else "0"
    elif not args.mpi:
        args.devices=args.devices.split(",")[0]
    with mpi_workspace("fwh-terms-") as directory:
        for linear in (False,True):
            check(Path(directory)/str(linear),args,linear)
