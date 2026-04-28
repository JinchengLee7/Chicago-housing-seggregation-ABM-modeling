# Chicago Housing Segregation ABM

This project implements a simplified agent-based model for housing segregation inspired by Schelling and the Chicago segregation literature.

## Goals
- Create a reproducible ABM core for segregation dynamics.
- Provide a framework for exploring thresholds, neighborhood structure, and segregation metrics.
- Support a future extension toward Chicago-like spatial and demographic data.

## Files
- `abm.py` - simulation core and agent movement rules.
- `metrics.py` - segregation and spatial clustering metrics.
- `main.py` - example runner, parameter settings, and plotting.

## Requirements
- Python 3.10+
- `numpy`
- `matplotlib`

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py
```

This will execute the simulation with a default grid and show model progress and segregation metrics.

### Advanced Usage: External Pressure & Redlining

You can now simulate systemic racism, redlining, and external pressures on segregation:

```bash
# Basic external pressure (systemic bias)
python main.py --external-pressure 0.5

# Redlining against Group A (bias factor 0.0-1.0)
python main.py --redline-group-a 0.4

# Redlining against Group B
python main.py --redline-group-b 0.3

# Enable spatial redline zones (geographic restrictions)
python main.py --enable-zones

# Combine multiple parameters
python main.py --external-pressure 0.3 --redline-group-a 0.5 --enable-zones --max-steps 100
```

### Parameters

**Original Parameters:**
- `--rows`: Grid height (default: 30)
- `--cols`: Grid width (default: 30)
- `--vacancy`: Share of empty cells (default: 0.1)
- `--ratio`: Share of Group A among occupied cells (default: 0.45)
- `--tolerance`: Minimum same-group neighbor share for satisfaction (default: 0.3)
- `--max-steps`: Maximum simulation steps (default: 200)
- `--seed`: Random seed for reproducibility (default: 42)

**New External Pressure Parameters:**
- `--external-pressure`: Systemic pressure toward segregation (0.0-1.0, default: 0.0)
  - Reduces agent satisfaction, making them easier to displace
  - Simulates systemic racism, discriminatory practices
- `--redline-group-a`: Redlining/discriminatory bias against Group A (0.0-1.0, default: 0.0)
  - Restricts Group A access to certain areas
  - Can represent historical redlining or discriminatory lending practices
- `--redline-group-b`: Redlining/discriminatory bias against Group B (0.0-1.0, default: 0.0)
  - Restricts Group B access to certain areas
- `--enable-zones`: Activates spatial redline zones
  - Creates geographic areas with differential access
  - Creates more realistic spatial patterns of segregation

## Model Extensions

### External Pressure & Systemic Racism

The updated model now supports parameters that represent systemic forces beyond individual preferences:

**External Pressure Intensity** (`external_pressure_intensity`):
- Acts as a system-wide factor that makes agents more easily unsatisfied with their neighbors
- Combined with agent tolerance to create additional pressure toward segregation
- Represents structural barriers, discriminatory policies, and systemic racism

**Group-Specific Redlining** (`group_a_redline_strength`, `group_b_redline_strength`):
- Applies differential restrictions on group access to neighborhoods
- Reduces accessibility probability to certain locations
- Simulates practices like redlining, discriminatory housing, zoning policies

**Restricted Zones** (`restricted_zones_enabled`):
- Enables geographic zones with varying redline intensity
- Default implementation creates horizontal bands with medium restriction
- Can be customized for specific spatial patterns

### Understanding Outputs

Compare segregation metrics between baseline runs and runs with external pressure to see:
- How systemic factors amplify segregation beyond individual preferences
- The differential impact on Group A vs. Group B
- The emergence of concentrated, segregated zones when redlining is enabled
