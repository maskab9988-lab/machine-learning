# Credit Risk Machine Learning Visualisations
# AI assistance: Microsoft Copilot helped develop this code.

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Folder containing this Python script
folder = Path(__file__).resolve().parent

# Load actual dataset and experimental results
data = pd.read_csv(folder / "training_data 1.csv")
results = pd.read_csv(folder / "ML_Results.csv")

sns.set_theme(style="whitegrid")

# ==========================================
# CHART 1: CREDIT RISK DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=data,
    x="Risk",
    order=["good", "bad"],
    hue="Risk",
    palette={"good": "green", "bad": "red"},
    legend=False
)

plt.title("Distribution of Credit Risk Categories")
plt.xlabel("Credit Risk")
plt.ylabel("Number of Applicants")
plt.tight_layout()

plt.savefig(folder / "Risk_Distribution.png", dpi=300)
plt.show()


# ==========================================
# CHART 2: ALGORITHM PERFORMANCE COMPARISON
# ==========================================

metrics = [
    "Accuracy",
    "Precision_bad",
    "Recall_bad",
    "F1_bad"
]

comparison = results.melt(
    id_vars="Model",
    value_vars=metrics,
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=comparison,
    x="Metric",
    y="Score",
    hue="Model"
)

plt.title("Decision Tree vs Random Forest Performance")
plt.xlabel("Evaluation Metric")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(folder / "Algorithm_Comparison.png", dpi=300)
plt.show()


# ==========================================
# CHARTS 3 AND 4: CONFUSION MATRICES
# ==========================================

for _, row in results.iterrows():

    matrix = [
        [int(row["TN"]), int(row["FP"])],
        [int(row["FN"]), int(row["TP"])]
    ]

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Good", "Bad"],
        yticklabels=["Good", "Bad"]
    )

    plt.title(f'{row["Model"]} Confusion Matrix')
    plt.xlabel("Predicted Risk")
    plt.ylabel("Actual Risk")
    plt.tight_layout()

    filename = row["Model"].replace(" ", "_")

    plt.savefig(
        folder / f"{filename}_Confusion_Matrix.png",
        dpi=300
    )

    plt.show()


# ==========================================
# CHART 5: CREDIT AMOUNT BY RISK CATEGORY
# ==========================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=data,
    x="Risk",
    y="Credit amount",
    order=["good", "bad"],
    hue="Risk",
    palette={"good": "green", "bad": "red"},
    legend=False
)

plt.title("Credit Amount by Risk Category")
plt.xlabel("Credit Risk")
plt.ylabel("Credit Amount")
plt.tight_layout()

plt.savefig(folder / "Credit_Amount_by_Risk.png", dpi=300)
plt.show()

print("All five charts have been generated successfully!")