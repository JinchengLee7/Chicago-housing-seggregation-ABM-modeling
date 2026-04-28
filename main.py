import argparse

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from abm import ChicagoSegregationModel, ModelConfig
from metrics import summary_statistics


def plot_grid(grid, title="Segregation Grid"):
    cmap = ListedColormap(["lightgray", "darkred", "navy"])
    plt.figure(figsize=(6, 6))
    plt.imshow(grid, cmap=cmap, interpolation="nearest")
    plt.title(title)
    plt.axis("off")
    plt.show()


def parse_args():
    parser = argparse.ArgumentParser(description="Run a Chicago segregation ABM simulation.")
    parser.add_argument("--rows", type=int, default=30, help="Number of grid rows.")
    parser.add_argument("--cols", type=int, default=30, help="Number of grid columns.")
    parser.add_argument("--vacancy", type=float, default=0.1, help="Share of empty cells.")
    parser.add_argument("--ratio", type=float, default=0.45, help="Share of group A among occupied cells.")
    parser.add_argument("--tolerance", type=float, default=0.3, help="Minimum same-group neighbor share.")
    parser.add_argument("--max-steps", type=int, default=200, help="Maximum simulation steps.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    
    # External pressure and redlining parameters
    parser.add_argument("--external-pressure", type=float, default=0.0, 
                        help="Systemic pressure toward segregation (0.0-1.0).")
    parser.add_argument("--redline-group-a", type=float, default=0.0,
                        help="Redlining bias against Group A (0.0-1.0).")
    parser.add_argument("--redline-group-b", type=float, default=0.0,
                        help="Redlining bias against Group B (0.0-1.0).")
    parser.add_argument("--enable-zones", action="store_true",
                        help="Enable spatial redline zones.")
    
    return parser.parse_args()


def main():
    args = parse_args()
    config = ModelConfig(
        rows=args.rows,
        cols=args.cols,
        vacancy_rate=args.vacancy,
        group_a_ratio=args.ratio,
        tolerance=args.tolerance,
        max_steps=args.max_steps,
        random_seed=args.seed,
        external_pressure_intensity=args.external_pressure,
        group_a_redline_strength=args.redline_group_a,
        group_b_redline_strength=args.redline_group_b,
        restricted_zones_enabled=args.enable_zones,
    )

    model = ChicagoSegregationModel(config)
    print(model.describe())

    plot_grid(model.grid, "Initial configuration")

    final_grid, step_count = model.run()
    print(f"Simulation completed in {step_count} steps.")

    stats = summary_statistics(final_grid)
    print("Final segregation metrics:")
    for name, value in stats.items():
        print(f"  {name}: {value:.4f}")

    plot_grid(final_grid, "Final configuration")


if __name__ == "__main__":
    main()
