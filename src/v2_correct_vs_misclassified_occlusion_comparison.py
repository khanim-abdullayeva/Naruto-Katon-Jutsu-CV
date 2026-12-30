
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. RESULTS
# --------------------------------------------------

CLASSIFIED_GROUPS = {
    "Misclassified": {
        "indices": [1456, 1529, 1622, 1685, 1751],
        "Face": [-0.0025, -0.0592, -0.0721, -0.0057, -0.0449],
        "Palm": [0.0002, -0.0234, -0.0062, -0.0007, -0.0089],
        "Background": [-0.0151, -0.0825, -0.1339, -0.0214, -0.0678]
    },
    "Correct": {
        "indices": [1554, 1638, 1579, 1600, 1550],
        "Face": [-0.1059, -0.0827, -0.1285, -0.1715, -0.1232],
        "Palm": [-0.0147, -0.0223, -0.0110, -0.0202, -0.0122],
        "Background": [-0.2155, -0.0105, -0.1257, -0.0536, -0.0792]
    }
}

REGIONS = ["Face", "Palm", "Background"]

# --------------------------------------------------
# 2. CALCULATE STATISTICS
# --------------------------------------------------

statistics = {}

for group_name, group_data in CLASSIFIED_GROUPS.items():
    statistics[group_name] = {}

    for region in REGIONS:
        values = np.array(group_data[region])

        mean = np.mean(values)
        std = np.std(values)

        statistics[group_name][region] = {
            "mean": mean,
            "std": std
        }

# --------------------------------------------------
# 3. PRINT RESULTS
# --------------------------------------------------

print("=" * 75)
print("CORRECT VS MISCLASSIFIED TIGER - OCCLUSION COMPARISON")
print("=" * 75)

for group_name in ["Misclassified", "Correct"]:
    print(f"\n{group_name.upper()} TIGERS")
    print("-" * 75)

    for region in REGIONS:
        mean = statistics[group_name][region]["mean"]
        std = statistics[group_name][region]["std"]

        print(f"{region:<15} Mean: {mean:.4f} | Std: {std:.4f}")

print("\nAVERAGE PROBABILITY CHANGE COMPARISON")
print("-" * 75)
print(
    f"{'Region':<15}"
    f"{'Misclassified':<20}"
    f"{'Correct':<20}"
    f"{'Difference':<15}"
)

for region in REGIONS:
    misclassified_mean = statistics["Misclassified"][region]["mean"]
    correct_mean = statistics["Correct"][region]["mean"]

    difference = correct_mean - misclassified_mean

    print(
        f"{region:<15}"
        f"{misclassified_mean:<20.4f}"
        f"{correct_mean:<20.4f}"
        f"{difference:<15.4f}"
    )

# --------------------------------------------------
# 4. CREATE COMPARISON CHART
# --------------------------------------------------

misclassified_means = [
    statistics["Misclassified"][region]["mean"]
    for region in REGIONS
]

correct_means = [
    statistics["Correct"][region]["mean"]
    for region in REGIONS
]

misclassified_stds = [
    statistics["Misclassified"][region]["std"]
    for region in REGIONS
]

correct_stds = [
    statistics["Correct"][region]["std"]
    for region in REGIONS
]

x = np.arange(len(REGIONS))
width = 0.35

fig, ax = plt.subplots(figsize = (10, 6))

ax.bar(
    x - width / 2,
    misclassified_means,
    width,
    yerr = misclassified_stds,
    capsize = 5,
    label = "Misclassified Tigers"
)

ax.bar(
    x + width / 2,
    correct_means,
    width,
    yerr = correct_stds,
    capsize = 5,
    label = "Correct Tigers"
)

ax.axhline(y = 0, linewidth = 0.8)

ax.set_title(
    "Tiger Occlusion Analysis: Correct vs Misclassified Predictions"
)
ax.set_xlabel("Occluded Region")
ax.set_ylabel("Change in Tiger Probability")
ax.set_xticks(x)
ax.set_xticklabels(REGIONS)
ax.legend()

ax.grid(axis = "y", alpha = 0.3)

plt.tight_layout()

# --------------------------------------------------
# 5. SAVE PNG
# --------------------------------------------------

output_dir = Path("results") / "occlusion_analysis"
output_dir.mkdir(parents = True, exist_ok = True)

output_path = (
    output_dir / "v2_correct_vs_misclassified_occlusion_comparison.png"
)

plt.savefig(output_path, dpi = 300, bbox_inches = "tight")

print("\n" + "=" * 75)
print(f"Chart saved to: {output_path}")
print("=" * 75)

plt.show()
