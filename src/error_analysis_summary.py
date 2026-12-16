# Error Analysis Summary

class_names = [
    "snake", "ram", "monkey",
    "boar", "horse", "tiger", "other"
]

# Tiger correctly classified samples
correct_tiger_indices = [1461, 1518, 1533, 1539, 1541]

# Tiger incorrectly classified as Snake
misclassified_tiger_indices = [1456, 1529, 1622, 1685, 1751]

# Occlusion Analysis: correctly classified Tiger samples
correct_tiger_occlusion = {
    "finger_avg_change": -0.1399,
    "background_avg_change": 0.1033,
    "palm_avg_change": -0.0330
}
# Occlusion Analysis: misclassified Tiger samples
misclassified_tiger_occlusion = {
    "finger_avg_change": -0.0215,
    "background_avg_change": 0.0275,
    "palm_avg_change": 0.0042
}

# Class Probability Analysis

class_probability_findings = {
    "correct_tiger": {
        "indices": [1461, 1518, 1533, 1539, 1541],
        "actual_class": "tiger",
        "predicted_class": "tiger"
    },
    "misclassified_tiger": {
        "indices": [1456, 1529, 1622, 1685, 1751],
        "actual_class": "tiger",
        "predicted_class": "snake"
    }
}

# Grad-CAM Analysis

gradcam_findings = {
    "target_class_1": "snake",
    "target_class_2": "tiger",
    "sample_indices": [1456, 1529, 1622, 1685, 1751],
    "observations": [
        "Both class-specific heatmaps show similar attention patterns.",
        "Face, shoulder, arm and hand regions are highlighted.",
        "Attention is not exclusively focused on finger configurations.",
        "The model may use broader visual context when distinguishing classes."
    ],
    "conclusion": (
        "Grad-CAM does not provide clear evidence that "
        "the model relies specifically on hand signs."
    )
}


print("ERROR ANALYSIS SUMMARY")
print("=" * 50)

print("\nCorrectly classified Tiger samples:")
print(correct_tiger_indices)

print("\nMisclassified Tiger samples:")
print(misclassified_tiger_indices)

print("\nOcclusion Analysis:")
print("Correct Tiger:", correct_tiger_occlusion)
print("Misclassified Tiger:", misclassified_tiger_occlusion)

print("\nClass Probability Analysis:")
print(class_probability_findings)

print("\nGrad-CAM Analysis:")
print(gradcam_findings)

# Final Conclusion

final_conclusion = [
    "The model correctly classifies some Tiger samples but confuses others with Snake.",
    "Finger occlusion has a stronger effect on correctly classified Tiger samples.",
    "Misclassified samples show weaker and less consistent sensitivity to finger occlusion.",
    "Grad-CAM highlights broader regions, including the face, shoulders, arms and hands.",
    "The current model may not be learning sufficiently discriminative hand-sign features.",
    "Further experiments are needed to improve generalization and classification accuracy."
]

print("\nFINAL CONCLUSION")
print("=" * 50)

for point in final_conclusion:
    print("-", point)