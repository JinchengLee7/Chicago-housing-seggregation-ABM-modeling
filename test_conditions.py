from abm import ChicagoSegregationModel, ModelConfig
from metrics import summary_statistics
import numpy as np

# Test 1: Baseline (no external pressure)
print("=" * 70)
print("TEST 1: BASELINE (No External Pressure)")
print("=" * 70)
c1 = ModelConfig(random_seed=42, tolerance=0.3)
m1 = ChicagoSegregationModel(c1)
initial1 = m1.grid.copy()
final1, steps1 = m1.run()
stats1 = summary_statistics(final1)
print(f"Steps to convergence: {steps1}")
print(f"Segregation metrics:")
for name, value in stats1.items():
    print(f"  {name}: {value:.4f}")

# Test 2: External pressure only
print("\n" + "=" * 70)
print("TEST 2: WITH EXTERNAL PRESSURE (0.4 intensity)")
print("=" * 70)
c2 = ModelConfig(random_seed=42, tolerance=0.3, external_pressure_intensity=0.4)
m2 = ChicagoSegregationModel(c2)
initial2 = m2.grid.copy()
final2, steps2 = m2.run()
stats2 = summary_statistics(final2)
print(f"Steps to convergence: {steps2}")
print(f"Segregation metrics:")
for name, value in stats2.items():
    print(f"  {name}: {value:.4f}")

# Test 3: Redlining against Group A
print("\n" + "=" * 70)
print("TEST 3: REDLINING (Group A redline strength: 0.5)")
print("=" * 70)
c3 = ModelConfig(random_seed=42, tolerance=0.3, group_a_redline_strength=0.5, restricted_zones_enabled=True)
m3 = ChicagoSegregationModel(c3)
initial3 = m3.grid.copy()
final3, steps3 = m3.run()
stats3 = summary_statistics(final3)
print(f"Steps to convergence: {steps3}")
print(f"Segregation metrics:")
for name, value in stats3.items():
    print(f"  {name}: {value:.4f}")

# Test 4: Combined pressure + redlining
print("\n" + "=" * 70)
print("TEST 4: COMBINED (External pressure 0.3 + Redlining 0.4 + Zones)")
print("=" * 70)
c4 = ModelConfig(random_seed=42, tolerance=0.3, external_pressure_intensity=0.3, 
                 group_a_redline_strength=0.4, group_b_redline_strength=0.3, restricted_zones_enabled=True)
m4 = ChicagoSegregationModel(c4)
initial4 = m4.grid.copy()
final4, steps4 = m4.run()
stats4 = summary_statistics(final4)
print(f"Steps to convergence: {steps4}")
print(f"Segregation metrics:")
for name, value in stats4.items():
    print(f"  {name}: {value:.4f}")

# Test 5: Extreme conditions
print("\n" + "=" * 70)
print("TEST 5: EXTREME CONDITIONS (Max pressure & redlining)")
print("=" * 70)
c5 = ModelConfig(random_seed=42, tolerance=0.3, external_pressure_intensity=0.9, 
                 group_a_redline_strength=0.9, group_b_redline_strength=0.9, restricted_zones_enabled=True)
m5 = ChicagoSegregationModel(c5)
initial5 = m5.grid.copy()
final5, steps5 = m5.run()
stats5 = summary_statistics(final5)
print(f"Steps to convergence: {steps5}")
print(f"Segregation metrics:")
for name, value in stats5.items():
    print(f"  {name}: {value:.4f}")

# Summary comparison
print("\n" + "=" * 70)
print("SUMMARY COMPARISON")
print("=" * 70)
print(f"{'Scenario':<40} {'Steps':<8} {'Dissim_A':<12} {'Isolation_A':<12}")
print("-" * 72)
print(f"{'1. Baseline':<40} {steps1:<8} {stats1['dissimilarity_a']:<12.4f} {stats1['isolation_a']:<12.4f}")
print(f"{'2. External Pressure (0.4)':<40} {steps2:<8} {stats2['dissimilarity_a']:<12.4f} {stats2['isolation_a']:<12.4f}")
print(f"{'3. Redlining Group A (0.5)':<40} {steps3:<8} {stats3['dissimilarity_a']:<12.4f} {stats3['isolation_a']:<12.4f}")
print(f"{'4. Combined Pressure+Redline':<40} {steps4:<8} {stats4['dissimilarity_a']:<12.4f} {stats4['isolation_a']:<12.4f}")
print(f"{'5. Extreme Conditions':<40} {steps5:<8} {stats5['dissimilarity_a']:<12.4f} {stats5['isolation_a']:<12.4f}")

print("\n" + "=" * 70)
print("KEY OBSERVATIONS")
print("=" * 70)
print(f"Baseline vs External Pressure: {((steps2 - steps1) / steps1 * 100):.1f}% change in steps")
print(f"Baseline vs Redlining: {((steps3 - steps1) / steps1 * 100):.1f}% change in steps")
print(f"Baseline vs Extreme: {((steps5 - steps1) / steps1 * 100):.1f}% change in steps")
