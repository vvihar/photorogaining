import csv
import math
import random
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
    として、貪欲法ベースのヒューリスティックで
    評価値 = 得点合計 − 超過時間×ペナルティ を近似的に最大にする経路を求める。

    ※44 地点のような大規模ケースでは、全探索は事実上不可能なため、
      近似解を高速に求める方式に変更している。

    戻り値:
      best_value: 評価値
      best_time:  その経路の所要時間
      best_route_names: 地点名の順序
    """
    n = len(names)
    if n < 2:
        raise ValueError("地点は 2 つ以上必要です。")

    start = 0
    goal = n - 1

    # 評価関数
    def evaluate(route: List[int]) -> Tuple[float, float]:
        total_time = 0.0
        for i in range(len(route) - 1):
            total_time += times[route[i]][route[i + 1]]

        total_score = sum(scores[i] for i in route)
        value = total_score - max(0.0, total_time - time_limit) * PENALTY_PER_MIN
        return value, total_time

    # まずは「スタート→ゴール直行」の経路をベースラインとする
    route: List[int] = [start, goal]
    best_value, best_time = evaluate(route)

    # 中間地点（スタートとゴール以外）
    intermediates = [i for i in range(n) if i not in (start, goal)]
    full_intermediates = set(intermediates)
    unvisited = set(intermediates)

    # --- 第 1 段階: 貪欲に中間地点を 1 つずつ挿入していく ---
    while unvisited:
        improved = False
        best_candidate_value = best_value
        best_candidate_time = best_time
        best_candidate_route = route

        for candidate in list(unvisited):
            # 候補地点を、現在のルートのどこかに挿入してみて
            # 最も評価値が上がる位置を探す
            for insert_pos in range(1, len(route)):
                new_route = route[:insert_pos] + [candidate] + route[insert_pos:]
                value, total_time = evaluate(new_route)
                if value > best_candidate_value:
                    best_candidate_value = value
                    best_candidate_time = total_time
                    best_candidate_route = new_route
                    improved = True

        if improved:
            route = best_candidate_route
            best_value = best_candidate_value
            best_time = best_candidate_time
            # ルートに含まれた候補は訪問済みにする
            unvisited -= set(route)
        else:
            # これ以上どこに挿入しても評価が上がらないので終了
            break

    # --- 第 2 段階: 焼きなまし法ベースの局所探索で改善を試みる ---

    def random_neighbor_route(current_route: List[int]) -> List[int]:
        """現在のルートからランダムに近傍解を 1 つ生成する。"""
        if len(current_route) <= 2:
            return current_route

        op = random.choice(["swap", "remove", "insert", "two_opt"])

        # スタートとゴール以外のインデックス位置
        inner_positions = list(range(1, len(current_route) - 1))

        # 交換（swap）
        if op == "swap" and len(inner_positions) >= 2:
            i, j = sorted(random.sample(inner_positions, 2))
            new_route = current_route[:]
            new_route[i], new_route[j] = new_route[j], new_route[i]
            return new_route

        # 削除（remove）
        if op == "remove" and inner_positions:
            i = random.choice(inner_positions)
            new_route = current_route[:i] + current_route[i + 1 :]
            return new_route

        # 未訪問ノードの挿入（insert）
        if op == "insert":
            visited_set = set(current_route)
            candidates = list(full_intermediates - visited_set)
            if candidates:
                node = random.choice(candidates)
                pos = random.randint(1, len(current_route) - 1)
                new_route = current_route[:pos] + [node] + current_route[pos:]
                return new_route

        # 2-opt（区間反転）
        if op == "two_opt" and len(inner_positions) >= 2:
            i, j = sorted(random.sample(inner_positions, 2))
            new_route = (
                current_route[:i]
                + list(reversed(current_route[i : j + 1]))
                + current_route[j + 1 :]
            )
            return new_route

        # どの操作も適用できない場合はそのまま返す
        return current_route

    # 焼きなましパラメータ
    current_route = route
    current_value = best_value
    current_time = best_time
    best_route = route

    # 初期温度は評価値のスケールに基づいて決める（適当に調整）
    T = max(1.0, abs(best_value) * 0.1)
    cooling_rate = 0.9999
    max_iter = 1000000

    for _ in range(max_iter):
        neighbor = random_neighbor_route(current_route)
        if neighbor == current_route:
            T *= cooling_rate
            continue

        value, total_time = evaluate(neighbor)
        delta = value - current_value

        if delta >= 0:
            # 改善 or 現状維持なら無条件で採用
            current_route = neighbor
            current_value = value
            current_time = total_time
        else:
            # 悪化しても確率的に採用（焼きなまし）
            prob = math.exp(delta / T) if T > 1e-9 else 0.0
            if random.random() < prob:
                current_route = neighbor
                current_value = value
                current_time = total_time

        # グローバルベストの更新
        if current_value > best_value:
            best_value = current_value
            best_time = current_time
            best_route = current_route

        # 温度を徐々に下げる
        T *= cooling_rate
        if T < 1e-6:
            break

    final_route = best_route if "best_route" in locals() else route
    best_route_names = [names[i] for i in final_route]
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
