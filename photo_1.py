import csv
from typing import List, Tuple

PENALTY_PER_MIN = 10  # 1 分あたり 10 点減点


def read_csv(filepath: str) -> Tuple[List[str], List[float], List[List[float]]]:
    """
    CSV を読み込んで、
    - names: 地点名のリスト
    - scores: 各地点の得点
    - times: 所要時間行列 times[i][j] = 地点 i から地点 j への時間（分）
    を返す。
    """
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = list(csv.reader(f))

    if not reader or len(reader) < 3:
        raise ValueError("CSV の行数が不足しています。")

    header = reader[0]  # 1 行目
    first_col = [row[0] for row in reader]

    # 地点名（1 列目の 2 行目以降）
    names = [row[0] for row in reader[1:]]
    n = len(names)
    if n < 2:
        raise ValueError("地点は 2 つ以上必要です。")

    # 得点（1 行目の 2 列目以降）: 地点数と同じ数が必要
    scores_raw = header[1 : 1 + n]
    if len(scores_raw) != n:
        raise ValueError("1 行目の得点の数が地点数と一致しません。")
    scores = [float(s) for s in scores_raw]

    # 所要時間行列（2 行目以降 × 2 列目以降）
    times: List[List[float]] = []
    for i in range(1, 1 + n):
        row = reader[i][1 : 1 + n]
        if len(row) != n:
            raise ValueError(f"{i + 1} 行目の所要時間の列数が地点数と一致しません。")
        times.append([float(x) for x in row])

    return names, scores, times


def search_best_route(
    names: List[str],
    scores: List[float],
    times: List[List[float]],
    time_limit: float,
) -> Tuple[float, float, List[str]]:
    """
    スタート地点 = 先頭の地点 (index 0)
    ゴール地点   = 最後の地点 (index n-1)
    として、訪問する中間地点の組合せと順序を全探索し、
    評価値 = 得点合計 − 超過時間×ペナルティ を最大にする経路を求める。

    戻り値:
      best_value: 最大評価値
      best_time:  その経路の所要時間
      best_route_names: 地点名の順序
    """
    n = len(names)
    start = 0
    goal = n - 1

    # 中間地点のインデックス集合（start, goal を除く）
    intermediates = [i for i in range(n) if i not in (start, goal)]

    total_score_all = sum(scores)

    best_value = float("-inf")
    best_time = 0.0
    best_route: List[int] = []

    # ビットマスクで訪問済み管理（最大 20～22 地点くらいまで想定）
    # start は最初から訪問済みとする
    visited_start_mask = 1 << start

    from functools import lru_cache

    @lru_cache(maxsize=None)
    def remaining_score_max(visited_mask: int) -> float:
        """訪問していない地点の得点の合計（上界）"""
        current_score = 0.0
        for i in range(n):
            if visited_mask & (1 << i):
                current_score += scores[i]
        return total_score_all - current_score

    def dfs(
        current: int,
        visited_mask: int,
        current_time: float,
        current_score: float,
        path: List[int],
    ) -> None:
        nonlocal best_value, best_time, best_route

        # 上界による枝刈り：
        # これ以降どれだけ得点を稼げても、今のベストを超えないなら打ち切る。
        # ペナルティの観点からは「これ以上時間を増やさない」ことが最善なので、
        # ゴールへ直行する場合を仮定して上界を計算する。
        min_time_to_goal = times[current][goal] if current != goal else 0.0
        optimistic_total_time = current_time + min_time_to_goal
        optimistic_score = current_score + remaining_score_max(visited_mask)
        optimistic_value = (
            optimistic_score
            - max(0.0, optimistic_total_time - time_limit) * PENALTY_PER_MIN
        )
        if optimistic_value <= best_value:
            return

        # いつでも「今の地点からゴールへ直行して終える」選択肢を評価
        if current != goal:
            final_time = current_time + times[current][goal]
            # ゴール地点の得点を加算（まだ訪問していない前提）
            final_score = current_score
            if not (visited_mask & (1 << goal)):
                final_score += scores[goal]

            value = final_score - max(0.0, final_time - time_limit) * PENALTY_PER_MIN

            if value > best_value:
                best_value = value
                best_time = final_time
                best_route = path + [goal]

        # まだ訪れていない中間地点へ進む
        for nxt in intermediates:
            if visited_mask & (1 << nxt):
                continue

            next_time = current_time + times[current][nxt]
            next_score = current_score + scores[nxt]
            next_visited = visited_mask | (1 << nxt)
            dfs(nxt, next_visited, next_time, next_score, path + [nxt])

    # 開始：スタート地点
    dfs(start, visited_start_mask, 0.0, scores[start], [start])

    best_route_names = [names[i] for i in best_route]
    return best_value, best_time, best_route_names


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="時間制約付きで得点が最大となる経路を探索します。"
    )
    parser.add_argument(
        "csv_path", help="2 地点間所要時間と得点が格納された CSV ファイルパス"
    )
    parser.add_argument(
        "-t",
        "--time-limit",
        type=float,
        required=True,
        help="許容所要時間（分）。これを超えた分だけ 1 分あたり 10 点減点します。",
    )
    args = parser.parse_args()

    names, scores, times = read_csv(args.csv_path)
    best_value, best_time, best_route_names = search_best_route(
        names, scores, times, args.time_limit
    )

    print("=== 結果 ===")
    print(f"地点一覧          : {', '.join(names)}")
    print(f"スタート地点      : {names[0]}")
    print(f"ゴール地点        : {names[-1]}")
    print(f"最良経路          : {' -> '.join(best_route_names)}")
    print(f"所要時間（分）    : {best_time:.2f}")
    print(f"評価値            : {best_value:.2f}")
    print(f"(得点合計 − 超過時間×{PENALTY_PER_MIN})")


if __name__ == "__main__":
    main()
