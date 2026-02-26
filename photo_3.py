import csv

from ortools.linear_solver import pywraplp

PENALTY_PER_MIN = 10  # 1 分あたり 10 点減点


def read_csv(filepath: str) -> tuple[list[str], list[float], list[list[float]]]:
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
    times: list[list[float]] = []
    for i in range(1, 1 + n):
        row = reader[i][1 : 1 + n]
        if len(row) != n:
            raise ValueError(f"{i + 1} 行目の所要時間の列数が地点数と一致しません。")
        times.append([float(x) for x in row])

    return names, scores, times


def search_best_route_mip(
    names: list[str],
    scores: list[float],
    times: list[list[float]],
    time_limit: float,
    solver_name: str = "AUTO",  # "AUTO", "CBC" or "SCIP"
) -> tuple[float, float, list[str]]:
    """
    Open-source MIP solver（CBC/SCIP）で Orieenteering(パス版) を MILP として解く。
    start = 0, goal = n-1
    """
    n = len(names)
    start, goal = 0, n - 1
    V = range(n)

    # OR-Tools solver backend
    requested = solver_name.upper()
    if requested == "AUTO":
        # This model is generally much faster with SCIP than CBC.
        solver = pywraplp.Solver.CreateSolver("SCIP")
        if solver is None:
            solver = pywraplp.Solver.CreateSolver("CBC_MIXED_INTEGER_PROGRAMMING")
    elif requested == "CBC":
        solver = pywraplp.Solver.CreateSolver("CBC_MIXED_INTEGER_PROGRAMMING")
    elif requested == "SCIP":
        solver = pywraplp.Solver.CreateSolver("SCIP")
    else:
        raise ValueError("solver_name must be 'AUTO', 'CBC' or 'SCIP'")

    if solver is None:
        raise RuntimeError("Failed to create solver. Check OR-Tools installation.")

    INF = solver.infinity()
    # Eliminate arcs that are impossible by definition:
    # - from goal (goal has out-degree 0)
    # - into start (start has in-degree 0)
    arcs = [(i, j) for i in V for j in V if i != j and i != goal and j != start]
    outgoing: dict[int, list[tuple[int, int]]] = {i: [] for i in V}
    incoming: dict[int, list[tuple[int, int]]] = {i: [] for i in V}
    for i, j in arcs:
        outgoing[i].append((i, j))
        incoming[j].append((i, j))

    # Decision variables
    x = {}  # x[i,j] in {0,1} : use arc i->j
    for i, j in arcs:
        x[(i, j)] = solver.BoolVar(f"x_{i}_{j}")

    y = [solver.BoolVar(f"y_{i}") for i in V]  # visit node i
    u = [solver.NumVar(0.0, n - 1, f"u_{i}") for i in V]  # MTZ order variable

    T = solver.NumVar(0.0, INF, "T")  # total travel time
    overtime = solver.NumVar(0.0, INF, "overtime")  # max(0, T - time_limit)

    # Mandatory visits
    solver.Add(y[start] == 1)
    solver.Add(y[goal] == 1)

    # Path degree constraints
    # start: out=1, in=0
    solver.Add(sum(x[a] for a in outgoing[start]) == 1)
    solver.Add(sum(x[a] for a in incoming[start]) == 0)

    # goal: in=1, out=0
    solver.Add(sum(x[a] for a in incoming[goal]) == 1)
    solver.Add(sum(x[a] for a in outgoing[goal]) == 0)

    # intermediate: in = out = y[i]
    for i in V:
        if i in (start, goal):
            continue
        solver.Add(sum(x[a] for a in outgoing[i]) == y[i])
        solver.Add(sum(x[a] for a in incoming[i]) == y[i])

    # Link arcs to visited nodes (tightening)
    for i, j in arcs:
        solver.Add(x[(i, j)] <= y[i])
        solver.Add(x[(i, j)] <= y[j])

    # MTZ subtour elimination (simple & effective for small~mid n)
    solver.Add(u[start] == 0)
    for i in V:
        if i == start:
            continue
        # if y[i]=0 then u[i]=0 allowed, if y[i]=1 then u[i] <= n-1
        solver.Add(u[i] <= (n - 1) * y[i])
        # tightening: visited nodes have order >=1 (optional but helps)
        solver.Add(u[i] >= y[i])

    M = n
    for i, j in arcs:
        # if x[i,j]=1 then u[j] >= u[i] + 1
        solver.Add(u[j] >= u[i] + 1 - M * (1 - x[(i, j)]))

    # Time definition
    solver.Add(T == sum(times[i][j] * x[(i, j)] for i, j in arcs))

    # Overtime linearization
    solver.Add(overtime >= T - time_limit)
    solver.Add(overtime >= 0)

    # Objective: maximize total score - penalty * overtime
    objective = solver.Objective()
    for i in V:
        objective.SetCoefficient(y[i], scores[i])
    objective.SetCoefficient(overtime, -PENALTY_PER_MIN)
    objective.SetMaximization()

    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise RuntimeError(f"No feasible solution found. status={status}")

    # Extract route (follow successor arcs from start)
    succ = {i: None for i in V}
    for (i, j), var in x.items():
        if var.solution_value() > 0.5:
            succ[i] = j

    route = [start]
    cur = start
    seen = set([start])
    while cur != goal:
        nxt = succ.get(cur)
        if nxt is None:
            break
        if nxt in seen:
            # should not happen if MTZ works, but guard anyway
            break
        route.append(nxt)
        seen.add(nxt)
        cur = nxt

    best_time = T.solution_value()
    best_value = objective.Value()
    best_route_names = [names[i] for i in route]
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
    parser.add_argument(
        "--solver",
        choices=["AUTO", "CBC", "SCIP"],
        default="AUTO",
        help="使用する MIP ソルバ（AUTO は SCIP 優先、不可なら CBC）。",
    )
    args = parser.parse_args()

    names, scores, times = read_csv(args.csv_path)
    best_value, best_time, best_route_names = search_best_route_mip(
        names, scores, times, args.time_limit, solver_name=args.solver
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
