import argparse
import math
import statistics
import time
from dataclasses import dataclass
from typing import Callable, List, Tuple

import photo_1
import photo_3


@dataclass
class RunResult:
    elapsed_sec: float
    best_value: float
    best_time: float
    best_route_names: List[str]


def reduce_instance(
    names: List[str],
    scores: List[float],
    times: List[List[float]],
    max_nodes: int | None,
) -> Tuple[List[str], List[float], List[List[float]]]:
    if max_nodes is None or max_nodes >= len(names):
        return names, scores, times
    if max_nodes < 2:
        raise ValueError("max_nodes must be >= 2")

    keep_middle = max_nodes - 2
    indices = [0] + list(range(1, 1 + keep_middle)) + [len(names) - 1]

    reduced_names = [names[i] for i in indices]
    reduced_scores = [scores[i] for i in indices]
    reduced_times = [[times[i][j] for j in indices] for i in indices]
    return reduced_names, reduced_scores, reduced_times


def run_benchmark(
    label: str,
    repeats: int,
    solver: Callable[[], Tuple[float, float, List[str]]],
) -> List[RunResult]:
    results: List[RunResult] = []
    for i in range(repeats):
        start = time.perf_counter()
        best_value, best_time, best_route_names = solver()
        elapsed = time.perf_counter() - start
        results.append(
            RunResult(
                elapsed_sec=elapsed,
                best_value=best_value,
                best_time=best_time,
                best_route_names=best_route_names,
            )
        )
        print(
            f"[{label}] run={i + 1}/{repeats} elapsed={elapsed:.4f}s "
            f"value={best_value:.2f} time={best_time:.2f}"
        )
    return results


def summarize_runtime(results: List[RunResult]) -> Tuple[float, float, float, float]:
    elapsed = [r.elapsed_sec for r in results]
    mean_sec = statistics.mean(elapsed)
    min_sec = min(elapsed)
    max_sec = max(elapsed)
    stdev_sec = statistics.stdev(elapsed) if len(elapsed) > 1 else 0.0
    return mean_sec, min_sec, max_sec, stdev_sec


def main() -> None:
    parser = argparse.ArgumentParser(
        description="photo_1.py と photo_3.py の性能を比較します。"
    )
    parser.add_argument("csv_path", help="入力 CSV ファイルパス")
    parser.add_argument(
        "-t",
        "--time-limit",
        type=float,
        required=True,
        help="許容所要時間（分）",
    )
    parser.add_argument(
        "-r",
        "--repeats",
        type=int,
        default=3,
        help="各手法の繰り返し回数",
    )
    parser.add_argument(
        "-n",
        "--max-nodes",
        type=int,
        default=None,
        help="先頭・末尾を保持して比較対象ノード数を制限（全探索の爆発回避用）",
    )
    parser.add_argument(
        "--solver",
        choices=["AUTO", "CBC", "SCIP"],
        default="AUTO",
        help="photo_3.py で使用する MIP ソルバ",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-6,
        help="評価値・所要時間の同等判定に使う許容絶対誤差",
    )
    args = parser.parse_args()

    if args.repeats < 1:
        raise ValueError("repeats must be >= 1")

    names, scores, times = photo_1.read_csv(args.csv_path)
    original_n = len(names)
    names, scores, times = reduce_instance(names, scores, times, args.max_nodes)

    print("=== Benchmark Setup ===")
    print(f"csv_path           : {args.csv_path}")
    print(f"time_limit(min)    : {args.time_limit}")
    print(f"repeats            : {args.repeats}")
    print(f"solver(photo_3)    : {args.solver}")
    print(f"nodes              : {len(names)} (original={original_n})")
    print()

    photo1_results = run_benchmark(
        label="photo_1",
        repeats=args.repeats,
        solver=lambda: photo_1.search_best_route(names, scores, times, args.time_limit),
    )
    photo3_results = run_benchmark(
        label="photo_3",
        repeats=args.repeats,
        solver=lambda: photo_3.search_best_route_mip(
            names, scores, times, args.time_limit, solver_name=args.solver
        ),
    )

    p1_mean, p1_min, p1_max, p1_std = summarize_runtime(photo1_results)
    p3_mean, p3_min, p3_max, p3_std = summarize_runtime(photo3_results)

    p1_best = photo1_results[0]
    p3_best = photo3_results[0]
    same_value = math.isclose(p1_best.best_value, p3_best.best_value, abs_tol=args.atol)
    same_time = math.isclose(p1_best.best_time, p3_best.best_time, abs_tol=args.atol)
    same_route = p1_best.best_route_names == p3_best.best_route_names
    speedup = p1_mean / p3_mean if p3_mean > 0 else float("inf")

    print("\n=== Runtime Summary ===")
    print(
        f"photo_1 mean={p1_mean:.4f}s min={p1_min:.4f}s max={p1_max:.4f}s std={p1_std:.4f}s"
    )
    print(
        f"photo_3 mean={p3_mean:.4f}s min={p3_min:.4f}s max={p3_max:.4f}s std={p3_std:.4f}s"
    )
    print(f"speedup(photo_1/photo_3) : {speedup:.3f}x")

    print("\n=== Output Comparison (first run) ===")
    print(f"value same          : {same_value} ({p1_best.best_value:.6f} vs {p3_best.best_value:.6f})")
    print(f"time same           : {same_time} ({p1_best.best_time:.6f} vs {p3_best.best_time:.6f})")
    print(f"route same          : {same_route}")
    print(f"photo_1 route       : {' -> '.join(p1_best.best_route_names)}")
    print(f"photo_3 route       : {' -> '.join(p3_best.best_route_names)}")
    if same_value and (not same_time or not same_route):
        print("note                : 同一評価値の別最適解の可能性があります。")


if __name__ == "__main__":
    main()
