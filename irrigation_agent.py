"""
Intelligent Agricultural Irrigation Agent Using Uninformed State-Space Search
=============================================================================
Course      : Artificial Intelligence (Individual Project)
Scenario #6 : Intelligent Agricultural Irrigation Agent
Algorithms  : Depth-First Search (DFS) & Iterative Deepening Search (IDS / DFID)
Language    : Python 3 (Standard Library Only — No ML or External Search Libraries)

Description:
    Models a 10-zone agricultural field as a weighted, undirected state-space graph
    (14 bidirectional channels with Irrigation Cost Units, ICU). Implements a
    Goal-Based Problem-Solving Agent using DFS and IDS (DFID) from scratch, and
    evaluates both algorithms across four multi-start test configurations (TC-1..TC-4).
"""

from typing import Dict, List, Optional, Tuple


# ==============================================================================
# 1. STATE-SPACE REPRESENTATION (10-Zone Agricultural Field Adjacency List)
# ==============================================================================
# Each key is a farm zone (state). Its value is a list of (neighbor, step_cost_ICU)
# tuples sorted alphabetically to enforce deterministic course tie-breaking.
FARM_GRAPH: Dict[str, List[Tuple[str, int]]] = {
    "Pump_Station": [
        ("North_Channel", 3),
        ("South_Channel", 6),
    ],
    "North_Channel": [
        ("Central_Valve", 5),
        ("Greenhouse_A", 4),
        ("Pump_Station", 3),
        ("Seedling_Nursery", 2),
    ],
    "South_Channel": [
        ("Central_Valve", 2),
        ("Pump_Station", 6),
        ("Wheat_Strip", 7),
    ],
    "Seedling_Nursery": [
        ("North_Channel", 2),
    ],
    "Greenhouse_A": [
        ("Citrus_Plot", 2),
        ("North_Channel", 4),
    ],
    "Central_Valve": [
        ("Herb_Beds", 4),
        ("North_Channel", 5),
        ("Olive_Grove", 10),
        ("South_Channel", 2),
        ("Wheat_Strip", 3),
    ],
    "Herb_Beds": [
        ("Central_Valve", 4),
        ("Citrus_Plot", 5),
    ],
    "Citrus_Plot": [
        ("Greenhouse_A", 2),
        ("Herb_Beds", 5),
        ("Olive_Grove", 4),
    ],
    "Wheat_Strip": [
        ("Central_Valve", 3),
        ("Olive_Grove", 4),
        ("South_Channel", 7),
    ],
    "Olive_Grove": [
        ("Central_Valve", 10),
        ("Citrus_Plot", 4),
        ("Wheat_Strip", 4),
    ],
}

# Default Initial State and Goal State (TC-1)
DEFAULT_INITIAL_STATE: str = "Pump_Station"
DEFAULT_GOAL_STATE: str = "Olive_Grove"

# Planned Multi-Configuration Test Cases (TC-1 through TC-4)
TEST_CASES: List[Dict[str, str]] = [
    {
        "id": "TC-1",
        "initial_state": DEFAULT_INITIAL_STATE,
        "goal_state": DEFAULT_GOAL_STATE,
        "description": "Default full-field irrigation from Main Pump Station to Olive Grove",
    },
    {
        "id": "TC-2",
        "initial_state": "Seedling_Nursery",
        "goal_state": "Olive_Grove",
        "description": "Distant single-entry dead-end start to Olive Grove",
    },
    {
        "id": "TC-3",
        "initial_state": "Greenhouse_A",
        "goal_state": "Wheat_Strip",
        "description": "Cross-field reconfiguration (alternative start and goal)",
    },
    {
        "id": "TC-4",
        "initial_state": "South_Channel",
        "goal_state": "Seedling_Nursery",
        "description": "Reverse perimeter-to-nursery search through central hub",
    },
]


# ==============================================================================
# 2. PROBLEM FORMULATION HELPER FUNCTIONS
# ==============================================================================
def get_successors(
    graph: Dict[str, List[Tuple[str, int]]], state: str
) -> List[Tuple[str, int]]:
    """Transition Model / Successor Function: returns sorted (next_state, cost) pairs."""
    return sorted(graph.get(state, []), key=lambda item: item[0])


def goal_test(state: str, goal_state: str) -> bool:
    """Goal Test: returns True if the current farm zone matches the irrigation target."""
    return state == goal_state


def compute_path_cost(
    graph: Dict[str, List[Tuple[str, int]]], path: List[str]
) -> int:
    """Path Cost g(p): computes cumulative Irrigation Cost Units (ICU) along a path."""
    if not path or len(path) < 2:
        return 0
    total_cost = 0
    for i in range(len(path) - 1):
        current_zone = path[i]
        next_zone = path[i + 1]
        step_cost = next(cost for nbr, cost in graph[current_zone] if nbr == next_zone)
        total_cost += step_cost
    return total_cost


# ==============================================================================
# 3. ALGORITHM 1: DEPTH-FIRST SEARCH (DFS) — LIFO STACK + VISITED SET
# ==============================================================================
def depth_first_search(
    graph: Dict[str, List[Tuple[str, int]]],
    initial_state: str,
    goal_state: str,
) -> Dict[str, object]:
    """
    Depth-First Search (DFS) implemented iteratively with a LIFO Stack.

    Repeated-State Avoidance (Course Approach 3 — Global Visited Set):
        Prevents infinite loops on the cyclic undirected farm graph.
    Tie-Breaking:
        Successors are pushed in reverse alphabetical order so that the
        alphabetically earliest unvisited neighbor sits on top of the stack.
    """
    # Stack stores tuples of (current_state, path_from_start)
    stack: List[Tuple[str, List[str]]] = [(initial_state, [initial_state])]
    visited: set = set()
    expansion_order: List[str] = []

    while stack:
        current_state, path = stack.pop()

        # Skip states already expanded (Approach 3: avoid repeated states)
        if current_state in visited:
            continue

        visited.add(current_state)
        expansion_order.append(current_state)

        # Apply Goal Test upon expansion
        if goal_test(current_state, goal_state):
            return {
                "algorithm": "DFS",
                "found": True,
                "path": path,
                "hops": len(path) - 1,
                "cost": compute_path_cost(graph, path),
                "expansion_order": expansion_order,
                "expanded_count": len(expansion_order),
            }

        # Push unvisited neighbors in reverse alphabetical order (LIFO -> alphabetical pop)
        successors = get_successors(graph, current_state)
        for neighbor, _ in reversed(successors):
            if neighbor not in visited:
                stack.append((neighbor, path + [neighbor]))

    return {
        "algorithm": "DFS",
        "found": False,
        "path": None,
        "hops": None,
        "cost": None,
        "expansion_order": expansion_order,
        "expanded_count": len(expansion_order),
    }


# ==============================================================================
# 4. ALGORITHM 2: ITERATIVE DEEPENING SEARCH (IDS / DFID) — REPEATED DLS
# ==============================================================================
def depth_limited_search(
    graph: Dict[str, List[Tuple[str, int]]],
    current_state: str,
    goal_state: str,
    limit: int,
    path: List[str],
    iteration_order: List[str],
) -> Tuple[str, Optional[List[str]]]:
    """
    Recursive Depth-Limited Search (DLS) helper for IDS.

    Repeated-State Avoidance (Course Approach 2 — Active Path-Cycle Avoidance):
        Never generates a successor already present on the current active path.
    Returns:
        ("solution", path), ("cutoff", None), or ("failure", None).
    """
    iteration_order.append(current_state)

    if goal_test(current_state, goal_state):
        return "solution", path

    if limit == 0:
        return "cutoff", None

    cutoff_occurred = False
    for neighbor, _ in get_successors(graph, current_state):
        # Course Approach 2: never create cycles along the current search path
        if neighbor in path:
            continue

        status, result_path = depth_limited_search(
            graph=graph,
            current_state=neighbor,
            goal_state=goal_state,
            limit=limit - 1,
            path=path + [neighbor],
            iteration_order=iteration_order,
        )
        if status == "cutoff":
            cutoff_occurred = True
        elif status == "solution":
            return "solution", result_path

    return ("cutoff", None) if cutoff_occurred else ("failure", None)


def iterative_deepening_search(
    graph: Dict[str, List[Tuple[str, int]]],
    initial_state: str,
    goal_state: str,
    max_depth: Optional[int] = None,
) -> Dict[str, object]:
    """
    Iterative Deepening Search (IDS / DFID).

    Runs Depth-Limited Search (DLS) for increasing depth limits l = 0, 1, 2, ...
    until a goal state is found or failure occurs.
    """
    # On a finite graph with path-cycle avoidance, maximum simple path depth is |Q| - 1
    depth_cap = max_depth if max_depth is not None else len(graph) - 1
    cumulative_order: List[str] = []
    iterations_log: List[Dict[str, object]] = []

    for limit in range(depth_cap + 1):
        iteration_order: List[str] = []
        status, solution_path = depth_limited_search(
            graph=graph,
            current_state=initial_state,
            goal_state=goal_state,
            limit=limit,
            path=[initial_state],
            iteration_order=iteration_order,
        )
        cumulative_order.extend(iteration_order)
        iterations_log.append(
            {
                "limit": limit,
                "status": status,
                "visited_in_iteration": iteration_order,
                "count": len(iteration_order),
            }
        )

        if status == "solution" and solution_path is not None:
            return {
                "algorithm": "IDS (DFID)",
                "found": True,
                "path": solution_path,
                "hops": len(solution_path) - 1,
                "cost": compute_path_cost(graph, solution_path),
                "expansion_order": cumulative_order,
                "expanded_count": len(cumulative_order),
                "depth_found": limit,
                "iterations_log": iterations_log,
            }

        if status == "failure":
            break

    return {
        "algorithm": "IDS (DFID)",
        "found": False,
        "path": None,
        "hops": None,
        "cost": None,
        "expansion_order": cumulative_order,
        "expanded_count": len(cumulative_order),
        "depth_found": None,
        "iterations_log": iterations_log,
    }


# ==============================================================================
# 5. READABLE OUTPUT FORMATTING & MULTI-CONFIGURATION TEST RUNNER
# ==============================================================================
def print_search_result(result: Dict[str, object]) -> None:
    """Prints a clean, readable trace of an algorithm's search process and outcome."""
    algo = result["algorithm"]
    print(f"  --- {algo} ---")

    if algo == "IDS (DFID)" and "iterations_log" in result:
        for entry in result["iterations_log"]:
            order_str = " -> ".join(entry["visited_in_iteration"])
            print(
                f"    Depth Limit l={entry['limit']} [{entry['status'].upper():8s}] "
                f"({entry['count']:2d} states): {order_str}"
            )
    else:
        print("    Visited/Expanded Order :", " -> ".join(result["expansion_order"]))

    if result["found"]:
        print("    Solution Found         : Yes")
        print("    Final Solution Path    :", " -> ".join(result["path"]))
        print(f"    Transitions (Hops)     : {result['hops']}")
        print(f"    Total Path Cost (ICU)  : {result['cost']} ICU")
    else:
        print("    Solution Found         : No")

    print(f"    Total States Expanded  : {result['expanded_count']}")


def run_all_tests() -> None:
    """Executes DFS and IDS across all four agricultural field test configurations."""
    print("=" * 84)
    print("  INTELLIGENT AGRICULTURAL IRRIGATION AGENT — UNINFORMED SEARCH (DFS vs. IDS)")
    print("=" * 84)
    print(f"  State Space : {len(FARM_GRAPH)} Farm Zones | 14 Bidirectional Weighted Channels")
    print("  Tie-Breaking: Alphabetical Successor Ordering")
    print("=" * 84)

    summary_rows = []

    for tc in TEST_CASES:
        tc_id = tc["id"]
        start = tc["initial_state"]
        goal = tc["goal_state"]
        desc = tc["description"]

        print(f"\n[{tc_id}] {desc}")
        print(f"  Initial State (s0): {start}  -->  Goal State (G): {goal}")
        print("-" * 84)

        dfs_res = depth_first_search(FARM_GRAPH, start, goal)
        ids_res = iterative_deepening_search(FARM_GRAPH, start, goal)

        print_search_result(dfs_res)
        print()
        print_search_result(ids_res)

        summary_rows.append((tc_id, start, goal, dfs_res, ids_res))

    # Compact side-by-side summary table
    print("\n" + "=" * 84)
    print("  CONSOLIDATED COMPARISON SUMMARY (DFS vs. IDS / DFID)")
    print("=" * 84)
    header = (
        f"{'TC':<5} | {'Algorithm':<10} | {'Found':<5} | {'Hops':<4} | "
        f"{'Cost(ICU)':<9} | {'Expanded':<8} | {'Solution Path'}"
    )
    print(header)
    print("-" * 84)
    for tc_id, _, _, dfs_res, ids_res in summary_rows:
        for res in (dfs_res, ids_res):
            path_str = " -> ".join(res["path"]) if res["found"] else "None"
            print(
                f"{tc_id:<5} | {res['algorithm']:<10} | "
                f"{('Yes' if res['found'] else 'No'):<5} | "
                f"{str(res['hops']):<4} | {str(res['cost']):<9} | "
                f"{str(res['expanded_count']):<8} | {path_str}"
            )
        print("-" * 84)


if __name__ == "__main__":
    run_all_tests()
