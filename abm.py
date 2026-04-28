import random
from dataclasses import dataclass
from typing import Optional

import numpy as np

EMPTY = 0
GROUP_A = 1
GROUP_B = 2


@dataclass
class ModelConfig:
    rows: int = 30
    cols: int = 30
    vacancy_rate: float = 0.1
    group_a_ratio: float = 0.45
    tolerance: float = 0.3
    neighborhood_radius: int = 1
    max_steps: int = 200
    random_seed: Optional[int] = None
    # External pressure parameters: systemic racism, redlining
    external_pressure_intensity: float = 0.0  # Overall pressure toward segregation (0.0-1.0)
    group_a_redline_strength: float = 0.0  # Redlining bias against Group A (0.0-1.0)
    group_b_redline_strength: float = 0.0  # Redlining bias against Group B (0.0-1.0)
    restricted_zones_enabled: bool = False  # Enable restricted zones for groups


class ChicagoSegregationModel:
    def __init__(self, config: ModelConfig):
        if config.random_seed is not None:
            random.seed(config.random_seed)
            np.random.seed(config.random_seed)

        self.config = config
        self.grid = self._initialize_grid()
        self.restricted_zones = self._initialize_restricted_zones()

    def _initialize_grid(self) -> np.ndarray:
        total_cells = self.config.rows * self.config.cols
        occupied_cells = int(total_cells * (1 - self.config.vacancy_rate))
        group_a_cells = int(occupied_cells * self.config.group_a_ratio)
        group_b_cells = occupied_cells - group_a_cells

        cell_values = ([GROUP_A] * group_a_cells) + ([GROUP_B] * group_b_cells) + ([EMPTY] * (total_cells - occupied_cells))
        random.shuffle(cell_values)
        return np.array(cell_values, dtype=np.int8).reshape((self.config.rows, self.config.cols))

    def _get_neighbors(self, row: int, col: int) -> np.ndarray:
        r0 = max(0, row - self.config.neighborhood_radius)
        r1 = min(self.config.rows, row + self.config.neighborhood_radius + 1)
        c0 = max(0, col - self.config.neighborhood_radius)
        c1 = min(self.config.cols, col + self.config.neighborhood_radius + 1)
        neighborhood = self.grid[r0:r1, c0:c1].copy()
        neighborhood[row - r0, col - c0] = EMPTY
        return neighborhood

    def _is_satisfied(self, row: int, col: int) -> bool:
        agent = self.grid[row, col]
        if agent == EMPTY:
            return True

        neighbors = self._get_neighbors(row, col)
        occupied = neighbors[neighbors != EMPTY]
        if occupied.size == 0:
            return True

        same_group = np.count_nonzero(occupied == agent)
        similarity = same_group / occupied.size
        
        # Apply external pressure modifier
        external_modifier = self._calculate_external_pressure_modifier(agent, row, col)
        adjusted_tolerance = self.config.tolerance + external_modifier
        
        return similarity >= adjusted_tolerance

    def _calculate_external_pressure_modifier(self, group: int, row: int, col: int) -> float:
        """Calculate additional pressure for segregation from external factors (redlining, systemic racism).
        
        Returns a modifier that is ADDED to tolerance, making agents harder to satisfy.
        Higher pressure = higher tolerance requirement = more unsatisfied agents = more segregation.
        """
        if self.config.external_pressure_intensity == 0:
            return 0.0
        
        # Determine if this location has redlining pressure against this group
        zone_penalty = self._get_zone_redline_penalty(group, row, col)
        
        # Combine external pressure intensity with zone-specific penalty
        modifier = self.config.external_pressure_intensity * (1.0 + zone_penalty)
        
        return min(modifier, 1.0 - self.config.tolerance)  # Cap to prevent tolerance > 1.0

    def _initialize_restricted_zones(self) -> np.ndarray:
        """Create zones marking areas with redlining (restricted access).
        
        Returns an array where each cell indicates redline zone intensity (0.0-1.0).
        Zones can be manually configured or created based on config patterns.
        """
        zones = np.zeros((self.config.rows, self.config.cols), dtype=np.float32)
        
        if not self.config.restricted_zones_enabled:
            return zones
        
        # Example: Create horizontal redline bands (historical pattern)
        # Top and bottom thirds are restricted against Group A
        restricted_rows_a = list(range(0, self.config.rows // 3)) + list(range(2 * self.config.rows // 3, self.config.rows))
        zones[restricted_rows_a, :] = 0.5  # Medium restriction
        
        return zones

    def _get_zone_redline_penalty(self, group: int, row: int, col: int) -> float:
        """Get the redline penalty for a specific location.
        
        Returns penalty value (0.0-1.0) where higher values mean stronger restriction.
        """
        zone_intensity = self.restricted_zones[row, col]
        
        if group == GROUP_A:
            penalty = zone_intensity * self.config.group_a_redline_strength
        else:
            penalty = zone_intensity * self.config.group_b_redline_strength
        
        return penalty

    def _is_accessible_location(self, group: int, row: int, col: int) -> bool:
        """Check if a group can access a location (considering redlining).
        
        A location becomes inaccessible if random chance exceeds threshold.
        """
        if not self.config.restricted_zones_enabled:
            return True
        
        penalty = self._get_zone_redline_penalty(group, row, col)
        # Random check: higher penalty means more likely to be blocked
        return random.random() > penalty

    def _get_unsatisfied_locations(self) -> list[tuple[int, int]]:
        unsatisfied = []
        for row in range(self.config.rows):
            for col in range(self.config.cols):
                if self.grid[row, col] != EMPTY and not self._is_satisfied(row, col):
                    unsatisfied.append((row, col))
        return unsatisfied

    def _get_empty_locations(self) -> list[tuple[int, int]]:
        empties = [(row, col) for row in range(self.config.rows) for col in range(self.config.cols) if self.grid[row, col] == EMPTY]
        return empties

    def step(self) -> bool:
        unsatisfied = self._get_unsatisfied_locations()
        if not unsatisfied:
            return False

        empty_locations = self._get_empty_locations()
        random.shuffle(unsatisfied)
        random.shuffle(empty_locations)

        moves_made = 0
        for location in unsatisfied:
            if moves_made >= len(empty_locations):
                break
            
            row, col = location
            agent_group = self.grid[row, col]
            
            # Try to find an accessible empty location
            found_accessible = False
            for idx, (new_row, new_col) in enumerate(empty_locations):
                if self._is_accessible_location(agent_group, new_row, new_col):
                    # Move agent to this location
                    self.grid[new_row, new_col] = agent_group
                    self.grid[row, col] = EMPTY
                    # Mark this location as used by replacing it with original location
                    empty_locations[idx] = (row, col)
                    found_accessible = True
                    moves_made += 1
                    break
        
        return moves_made > 0

    def run(self) -> tuple[np.ndarray, int]:
        step = 0
        while step < self.config.max_steps:
            moved = self.step()
            step += 1
            if not moved:
                break
        return self.grid, step

    def describe(self) -> str:
        description = (
            f"ChicagoSegregationModel(rows={self.config.rows}, cols={self.config.cols}, "
            f"vacancy_rate={self.config.vacancy_rate}, group_a_ratio={self.config.group_a_ratio}, "
            f"tolerance={self.config.tolerance}, neighborhood_radius={self.config.neighborhood_radius}, "
            f"max_steps={self.config.max_steps}"
        )
        
        if self.config.external_pressure_intensity > 0 or self.config.group_a_redline_strength > 0 or self.config.group_b_redline_strength > 0:
            description += (
                f", external_pressure={self.config.external_pressure_intensity}, "
                f"group_a_redline={self.config.group_a_redline_strength}, "
                f"group_b_redline={self.config.group_b_redline_strength}"
            )
        
        description += ")"
        return description
