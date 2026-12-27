"""Модульные проверки точного решения и обработки полей скользящих блоков."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from sliding_study import PERIOD, VELOCITY, X0, errors, exact, mesh, observed_orders


class SlidingStudyTest(unittest.TestCase):
    """Проверяет метрики независимо от расчёта потоков и выбранного исполнителя."""

    def test_translation(self):
        """Сравнивает центр и внешнюю точку пятна в обеих размерностях."""
        for dim in (2, 3):
            center = tuple(a + PERIOD*b for a, b in zip(X0[:dim], VELOCITY))
            self.assertEqual(exact(center, PERIOD), 1.01)
            self.assertEqual(exact((center[0]+1, *center[1:]), PERIOD), 1.)

    def test_orders(self):
        """Использует действительное сгущение и не смешивает разные фазы и серии."""
        rows = [dict(n=n, scheme="ebr5", solver="roe", omega=3, cfl=.4, turns=1,
                     rotor_sectors=4*n, status="ok", l2=n**-2, linf=n**-1,
                     side=n**-1, cap=0., axis=0., first=0., rim=0.) for n in (16, 10, 12)]
        results = list(observed_orders(rows + [dict(rows[0], omega=0), dict(rows[1], turns=3)]))
        self.assertEqual([(r["n1"], r["n2"]) for r in results], [(10, 12), (12, 16)])
        for r in results:
            self.assertAlmostEqual(r["p_l2"], 2.)
            self.assertAlmostEqual(r["p_linf"], 1.)
            self.assertIsNone(r["p_axis"])
        rows[2]["status"] = "failed"
        self.assertEqual(list(observed_orders(rows)), [])

    def test_volume_and_rings(self):
        """Различает взвешенную и узловую нормы, ось, первый ряд и обод."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"field.tsv"
            data = ["time\tx\ty\tz\tV\trho\tmx\tmy\tmz\tp"]
            for x, v, err in [(0., 2., .01), (.25, 1., .02), (1., 1., .04)]:
                rho = exact((x, 0., -.5), 0.)+err
                data.append("\t".join(map(str, (0., x, 0., -.5, v, rho, *(rho*u for u in VELOCITY), 1.))))
            path.write_text("\n".join(data))
            result = errors(path, 3, 4, 0.)
            self.assertAlmostEqual(result["l2"], math.sqrt((2*.01**2+.02**2+.04**2)/4))
            for key, expected in zip(("axis", "first", "rim", "cap", "side", "linf"), (.01, .02, .04, .04, .04, .04)):
                self.assertAlmostEqual(result[key], expected)
            self.assertAlmostEqual(result["du"], 0.)
            self.assertEqual(result["dp"], 0.)
            with self.assertRaises(ValueError):
                errors(path, 3, 4, PERIOD)
            path.write_text("\n".join(data)+"\nnan\t0\t0\t0\t1\t1\t0\t0\t0\t1")
            with self.assertRaises(ValueError):
                errors(path, 3, 4, 0.)

    def test_multiturn_boundaries(self):
        """Проверяет удаление внешней границы от всего пятна после трёх оборотов."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"stator.mesh"
            mesh(path, 3, 2, False, 3)
            lines = path.read_text().splitlines()
            for axis, target in (("X", math.hypot(*(X0[k]+3*PERIOD*VELOCITY[k] for k in range(2)))),
                                 ("Z", X0[2]+3*PERIOD*VELOCITY[2])):
                self.assertGreaterEqual(max(map(float, lines[lines.index(axis)+1].split())), target+.8)


if __name__ == "__main__":
    unittest.main()
