import numpy as np

EMPTY = 0
GROUP_A = 1
GROUP_B = 2


def row_dissimilarity_index(grid: np.ndarray, group_value: int = GROUP_A) -> float:
    total = np.count_nonzero(grid != EMPTY)
    if total == 0:
        return 0.0

    group_total = np.count_nonzero(grid == group_value)
    other_total = total - group_total
    if group_total == 0 or other_total == 0:
        return 0.0

    dissimilarity = 0.0
    for row in grid:
        row_count = np.count_nonzero(row != EMPTY)
        if row_count == 0:
            continue
        group_count = np.count_nonzero(row == group_value)
        other_count = row_count - group_count
        dissimilarity += abs(group_count / group_total - other_count / other_total)

    return 0.5 * dissimilarity


def isolation_index(grid: np.ndarray, group_value: int = GROUP_A) -> float:
    total_group = np.count_nonzero(grid == group_value)
    if total_group == 0:
        return 0.0

    rows, cols = grid.shape
    neighbor_sum = 0
    neighbor_count = 0

    for row in range(rows):
        for col in range(cols):
            if grid[row, col] != group_value:
                continue
            neighbors = grid[max(0, row - 1): min(rows, row + 2), max(0, col - 1): min(cols, col + 2)].copy()
            neighbors[row - max(0, row - 1), col - max(0, col - 1)] = EMPTY
            occupied = neighbors[neighbors != EMPTY]
            if occupied.size == 0:
                continue
            neighbor_sum += np.count_nonzero(occupied == group_value) / occupied.size
            neighbor_count += 1

    return neighbor_sum / neighbor_count if neighbor_count > 0 else 0.0


def average_homogeneous_row_fraction(grid: np.ndarray) -> float:
    homogeneous = 0
    rows = grid.shape[0]
    for row in grid:
        occupied = row[row != EMPTY]
        if occupied.size == 0:
            continue
        if np.all(occupied == occupied[0]):
            homogeneous += 1
    return homogeneous / rows if rows > 0 else 0.0


def summary_statistics(grid: np.ndarray) -> dict:
    return {
        "dissimilarity_a": row_dissimilarity_index(grid, group_value=GROUP_A),
        "dissimilarity_b": row_dissimilarity_index(grid, group_value=GROUP_B),
        "isolation_a": isolation_index(grid, group_value=GROUP_A),
        "isolation_b": isolation_index(grid, group_value=GROUP_B),
        "homogeneous_row_fraction": average_homogeneous_row_fraction(grid),
    }
