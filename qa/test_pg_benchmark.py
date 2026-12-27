"""Проверки измерителя шага PG без запуска решателя и опроса платы."""
import unittest

from pg_benchmark import compute_time, options


class StepBenchmarkTest(unittest.TestCase):
    """Проверяет границы интервала и одинаковые настройки каждой пары запусков."""

    def test_compute_time(self):
        """Отбрасывает только прогрев и переводит среднее из наносекунд в миллисекунды."""
        text = ("PG_STEP_NS 1 80000000\nSTEP 1\nPG_STEP_NS 2 3000000\n"
                "PG_STEP_NS 3 4000000\nPG_STEP_NS 4 8000000\n")
        self.assertEqual(compute_time(text, 4, True), 5.)

    def test_missing_clock(self):
        """Разрешает журнал обычной сборки только при необязательном таймере."""
        self.assertIsNone(compute_time("STEP 1", 1, False))
        with self.assertRaises(RuntimeError):
            compute_time("STEP 1", 1, True)

    def test_broken_series(self):
        """Отклоняет пропуски, дубликаты, перестановки и пустой измеренный интервал."""
        for numbers in ((1, 3), (1, 2, 2), (1, 3, 2)):
            with self.subTest(numbers=numbers), self.assertRaises(RuntimeError):
                compute_time("".join(f"PG_STEP_NS {i} 1000\n" for i in numbers), 3, False)
        with self.assertRaises(RuntimeError):
            compute_time("PG_STEP_NS 1 1000\nPG_STEP_NS 2 0\n", 2, True)

    def test_steady(self):
        """Для длинного прогона оставляет исходную частоту отчёта и настройки интегратора."""
        self.assertEqual(options("steady", True), ["implicit:steady_max_steps=50"])
        self.assertIn("main:report_every=1", options("steady", False))


if __name__ == "__main__":
    unittest.main()
