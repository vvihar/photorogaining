import math
import subprocess
import sys
import unittest
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SMALL_FIXTURE_CSV = ROOT_DIR / "tests" / "fixtures" / "small_case.csv"
MIDDLE_FIXTURE_CSV = ROOT_DIR / "tests" / "fixtures" / "middle_case.csv"


def run_cli(script_name: str, fixture_csv: Path, time_limit: float) -> str:
    completed = subprocess.run(
        [sys.executable, str(ROOT_DIR / script_name), str(fixture_csv), "-t", str(time_limit)],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout


def parse_result(stdout: str) -> tuple[list[str], float, float]:
    parsed: dict[str, str] = {}
    for line in stdout.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        parsed[key.strip()] = value.strip()

    route = parsed["最良経路"].split(" -> ")
    total_time = float(parsed["所要時間（分）"])
    score = float(parsed["評価値"])
    return route, total_time, score


class TestCliEquivalence(unittest.TestCase):
    def test_photo1_reference_output_is_expected(self) -> None:
        route, total_time, score = parse_result(
            run_cli("photo_1.py", SMALL_FIXTURE_CSV, 25)
        )

        self.assertEqual(route, ["A", "B", "C", "D", "E"])
        self.assertTrue(math.isclose(total_time, 20.0, abs_tol=1e-6))
        self.assertTrue(math.isclose(score, 65.0, abs_tol=1e-6))

    def test_photo1_middle_reference_output_is_expected(self) -> None:
        route, total_time, score = parse_result(
            run_cli("photo_1.py", MIDDLE_FIXTURE_CSV, 22)
        )

        self.assertEqual(route, ["A", "B", "C", "D", "E", "F", "G"])
        self.assertTrue(math.isclose(total_time, 22.0, abs_tol=1e-6))
        self.assertTrue(math.isclose(score, 91.0, abs_tol=1e-6))

    def test_photo3_output_matches_photo1(self) -> None:
        cases = [
            (SMALL_FIXTURE_CSV, 25),
            (MIDDLE_FIXTURE_CSV, 22),
        ]

        for fixture_csv, time_limit in cases:
            with self.subTest(fixture=fixture_csv.name, time_limit=time_limit):
                photo1_out = run_cli("photo_1.py", fixture_csv, time_limit)
                photo3_out = run_cli("photo_3.py", fixture_csv, time_limit)

                route1, total_time1, score1 = parse_result(photo1_out)
                route3, total_time3, score3 = parse_result(photo3_out)

                self.assertEqual(route3, route1)
                self.assertTrue(math.isclose(total_time3, total_time1, abs_tol=1e-6))
                self.assertTrue(math.isclose(score3, score1, abs_tol=1e-6))


if __name__ == "__main__":
    unittest.main()
