"""Small assertion checks for the implementation stages of lab10."""


def check_conflicts(find_conflict, split_conflict):
    left, middle, right = (0, 0), (0, 1), (0, 2)
    assert find_conflict([[left], [right]]) is None
    assert find_conflict([[middle], [middle]]) == ((0, 1), 0, None, middle)

    vertex = find_conflict([[middle], [right, right, middle]])
    assert vertex == ((0, 1), 2, None, middle), "Keep goals occupied after arrival."
    assert tuple(split_conflict(vertex)) == ((0, 2, None, middle), (1, 2, None, middle))

    swap = find_conflict([[left, left, middle], [middle, middle, left]])
    assert swap == ((0, 1), 2, left, middle)
    assert tuple(split_conflict(swap)) == (
        (0, 2, left, middle), (1, 2, middle, left)
    ), "Forbid each agent's own directed move at the arrival timestep."
    assert find_conflict([[left, middle], [middle, right]]) is None
    print("Conflict detection and splitting checks passed.")


def check_low_level(
    make_map, CATable, compute_cost_timesteps, get_neighbors_timestep,
    manhattan_distance, plan_path,
):
    left, middle, right = (0, 0), (0, 1), (0, 2)
    grid = make_map("...")

    assert compute_cost_timesteps(*left, *left) == 1
    assert compute_cost_timesteps(*left, *middle) == 1
    for target in (right, (1, 1)):
        try:
            compute_cost_timesteps(*left, *target)
        except ValueError:
            continue
        raise AssertionError(f"An illegal move to {target} must raise ValueError.")
    assert manhattan_distance(4, 6, 1, 2) == 7
    assert manhattan_distance(1, 2, 4, 6) == 7
    assert set(get_neighbors_timestep(*left, 0, grid, CATable())) == {left, middle}

    def run(start, goal, table, max_steps=None):
        return plan_path(grid, start, goal, table, max_steps, manhattan_distance)

    path, expanded = run(left, right, CATable())
    assert path == [left, middle, right]
    assert isinstance(expanded, int) and expanded > 0
    assert run(left, right, CATable(), max_steps=1)[0] is None

    for source in (None, left):
        table = CATable()
        table.add_constraint(1, middle, source)
        path, _ = run(left, right, table)
        assert path == [left, left, middle, right], "Wait if the forward move is blocked."

    table = CATable()
    table.add_constraint(1, right)
    path, _ = run(right, right, table)
    assert path == [right, middle, right], "Leave a goal that will be occupied later."

    table = CATable()
    table.add_constraint(2, right, source=right)
    path, _ = run(right, right, table)
    assert path == [right, middle, right], "A future forbidden wait also delays finishing."

    table = CATable()
    table.add_constraint(1, middle, source=left)
    assert table.check_move(*middle, *left, 0), "Leave the opposite move legal."

    table = CATable()
    table.add_constraint(0, left)
    assert run(left, right, table)[0] is None

    table = CATable()
    table.add_trajectory(0, [left, middle])
    assert table.last_visited(*left) == 0
    assert table.last_visited(*middle) == float("inf")
    assert table.last_visited(*right) == -1
    assert not table.check_move(*middle, *left, 0), "Reservations forbid swaps."
    assert run(right, middle, table)[0] is None
    assert plan_path(make_map(".#."), left, right, CATable(), None, manhattan_distance)[0] is None
    print("Space-time A* checks passed.")


def _check_solved(result, grid, starts, goals, check_paths):
    assert type(result) is tuple and len(result) == 5
    found, paths, steps, makespan, flowtime = result
    assert found is True and isinstance(paths, list)
    assert isinstance(steps, int) and steps > 0
    assert check_paths(grid, starts, goals, paths)
    durations = [len(path) - 1 for path in paths]
    assert makespan == max(durations) and flowtime == sum(durations)


def check_pbs(make_map, priority_order, update_paths, check_paths, manhattan_distance, pbs):
    chain = frozenset({(0, 1), (1, 2)})
    order, ancestors = priority_order(3, chain)
    assert tuple(order) == (0, 1, 2) and ancestors[2] == {0, 1}
    assert priority_order(3, chain | {(2, 0)}) is None

    grid = make_map("...", "...", "...", "...")
    starts = [(0, 0), (3, 0), (0, 1)]
    goals = [(0, 2), (3, 2), (0, 0)]
    paths = [[(0, 0), (0, 1), (0, 2)], [(3, 0), (3, 1), (3, 2)], [(0, 1), (0, 0)]]
    updated, expanded = update_paths(grid, starts, goals, paths, chain, 1, None, manhattan_distance)
    assert updated is not None and expanded > 0
    assert updated[0] == paths[0] and updated[2] != paths[2]
    assert check_paths(grid, starts, goals, updated), (
        "A descendant must avoid indirect predecessors."
    )

    grid = make_map("...", "#.#")
    starts, goals = [(1, 1), (0, 0)], [(0, 1), (0, 2)]
    result = pbs(grid, starts, goals, None, manhattan_distance)
    _check_solved(result, grid, starts, goals, check_paths)
    stats = {}
    assert pbs(grid, starts, goals, max_nodes=1, stats=stats) == (False, None, None, None, None)
    assert stats["status"] == "node_limit" and stats["high_expansions"] == 1

    starts, goals = [(0, 0), (0, 2)], [(0, 2), (0, 0)]
    assert pbs(grid, starts, goals, stats=stats) == (False, None, None, None, None)
    assert stats["status"] == "exhausted"
    print("Priority-Based Search checks passed.")


def check_cbs(make_map, cbs, check_paths):
    grid = make_map("..", "..")
    starts, goals = [(0, 0), (0, 1)], [(0, 1), (0, 0)]
    result = cbs(grid, starts, goals)
    _check_solved(result, grid, starts, goals, check_paths)
    assert result[4] == 4
    stats = {}
    assert cbs(grid, starts, goals, max_nodes=1, stats=stats) == (False, None, None, None, None)
    assert stats["status"] == "node_limit" and stats["high_expansions"] == 1

    grid = make_map("...", "#.#")
    starts, goals = [(0, 0), (0, 2)], [(0, 2), (0, 0)]
    result = cbs(grid, starts, goals)
    _check_solved(result, grid, starts, goals, check_paths)
    assert result[4] == 7, "CBS must find the optimal passing-bay solution."
    assert cbs(grid, starts, goals, max_steps=1) == (False, None, None, None, None)

    assert cbs(make_map(".#."), [(0, 0)], [(0, 2)], stats=stats) == (False, None, None, None, None)
    assert stats["status"] == "exhausted" and stats["high_expansions"] == 0
    print("Conflict-Based Search checks passed.")


def check_prioritized_planning(
    make_map, prioritized_planning, shortest_first, manhattan_distance, check_paths,
):
    starts = [(0, 0), (2, 0), (4, 0)]
    goals = [(0, 3), (2, 1), (4, 2)]
    assert list(shortest_first(starts, goals, manhattan_distance)) == [1, 2, 0]

    starts, goals = [(0, 0), (0, 1)], [(0, 1), (0, 0)]
    grid = make_map("..", "..")
    stats = {}
    result = prioritized_planning(grid, starts, goals, None, manhattan_distance, shortest_first, stats=stats)
    _check_solved(result, grid, starts, goals, check_paths)
    assert result[1][0] == [starts[0], goals[0]]
    assert result[3:] == (3, 4)
    assert stats == {"status": "solved", "high_expansions": 0, "steps": result[2]}

    result = prioritized_planning(make_map(".."), starts, goals, None, manhattan_distance, shortest_first, stats=stats)
    assert result == (False, None, None, None, None)
    assert stats["status"] == "exhausted" and stats["steps"] > 0
    print("Fixed-priority planning checks passed.")
