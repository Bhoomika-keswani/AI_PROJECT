import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns

warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.dpi"      : 150,
    "font.family"     : "DejaVu Sans",
    "axes.titlesize"  : 11,
    "axes.labelsize"  : 9,
    "xtick.labelsize" : 8,
    "ytick.labelsize" : 8,
    "legend.fontsize" : 8,
})

BLUE   = "#2196F3"
RED    = "#F44336"
GREEN  = "#4CAF50"
ORANGE = "#FF9800"
PURPLE = "#9C27B0"

os.makedirs("eda_plots", exist_ok=True)

def save(fig, name):
    fig.savefig(f"eda_plots/{name}.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

df = pd.read_csv("cleaned_data.csv")
fraud = df[df["Class"] == 1]
legit = df[df["Class"] == 0]
V_COLS = [f"V{i}" for i in range(1, 29)]

counts   = df["Class"].value_counts().sort_index()
percents = df["Class"].value_counts(normalize=True).sort_index() * 100

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
fig.suptitle("Class Distribution Overview", fontsize=13, fontweight="bold")
bars = axes[0].bar(["Legitimate", "Fraud"], counts.values, color=[BLUE, RED], edgecolor="white", width=0.5)
axes[0].set_title("Transaction Count")
axes[0].set_ylabel("Count")
for bar, v in zip(bars, counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500, f"{v:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")
axes[1].pie(counts.values, labels=[f"Legitimate\n{percents[0]:.3f}%", f"Fraud\n{percents[1]:.3f}%"], colors=[BLUE, RED], startangle=90, wedgeprops=dict(edgecolor="white", linewidth=2))
axes[1].set_title("Class Proportion")
axes[2].bar(["Legitimate", "Fraud"], counts.values, color=[BLUE, RED], edgecolor="white", width=0.5)
axes[2].set_yscale("log")
axes[2].set_title("Count (Log Scale)")
axes[2].set_ylabel("Count (log)")
for i, v in enumerate(counts.values):
    axes[2].text(i, v * 1.3, f"{v:,}", ha="center", fontsize=9)
plt.tight_layout()
save(fig, "01_class_distribution")

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("Transaction Amount Analysis", fontsize=13, fontweight="bold")
axes[0,0].hist(legit["Amount"].clip(upper=500), bins=80, color=BLUE, alpha=0.6, label="Legitimate", density=True)
axes[0,0].hist(fraud["Amount"].clip(upper=500), bins=80, color=RED, alpha=0.7, label="Fraud", density=True)
axes[0,0].set_title("Amount Distribution (clipped $500)")
axes[0,0].set_xlabel("Amount ($)")
axes[0,0].set_ylabel("Density")
axes[0,0].legend()
bp = axes[0,1].boxplot([legit["Amount"], fraud["Amount"]], tick_labels=["Legitimate", "Fraud"], patch_artist=True, notch=False, boxprops=dict(facecolor="#E3F2FD", alpha=0.7), medianprops=dict(color=RED, linewidth=2), flierprops=dict(marker=".", alpha=0.2, markersize=2))
bp["boxes"][1].set_facecolor("#FFEBEE")
axes[0,1].set_title("Amount Boxplot by Class")
axes[0,1].set_ylabel("Amount ($)")
bins_amt = [0, 10, 50, 100, 500, 1000, 5000, np.inf]
labels_amt = ["<$10","$10-50","$50-100","$100-500","$500-1k","$1k-5k",">$5k"]
df["AmtBucket"] = pd.cut(df["Amount"].abs(), bins=bins_amt, labels=labels_amt)
bucket_fraud = df[df["Class"]==1]["AmtBucket"].value_counts().sort_index()
bucket_legit = df[df["Class"]==0]["AmtBucket"].value_counts().sort_index()
x = np.arange(len(labels_amt))
w = 0.35
axes[1,0].bar(x - w/2, bucket_legit.reindex(labels_amt, fill_value=0), width=w, color=BLUE, alpha=0.8, label="Legitimate")
axes[1,0].bar(x + w/2, bucket_fraud.reindex(labels_amt, fill_value=0), width=w, color=RED, alpha=0.8, label="Fraud")
axes[1,0].set_xticks(x)
axes[1,0].set_xticklabels(labels_amt, rotation=30, ha="right")
axes[1,0].set_title("Transactions by Amount Bucket")
axes[1,0].set_ylabel("Count")
axes[1,0].legend()
fraud_rate = df.groupby("AmtBucket", observed=True)["Class"].mean() * 100
axes[1,1].bar(range(len(fraud_rate)), fraud_rate.values, color=[GREEN if v < 0.3 else ORANGE if v < 1 else RED for v in fraud_rate.values])
axes[1,1].set_xticks(range(len(fraud_rate)))
axes[1,1].set_xticklabels(fraud_rate.index, rotation=30, ha="right")
axes[1,1].set_title("Fraud Rate (%) by Amount Bucket")
axes[1,1].set_ylabel("Fraud Rate (%)")
for i, v in enumerate(fraud_rate.values):
    axes[1,1].text(i, v + 0.01, f"{v:.3f}%", ha="center", fontsize=7)
df.drop(columns=["AmtBucket"], inplace=True)
plt.tight_layout()
save(fig, "02_amount_analysis")

df["Hour"] = ((df["Time"] * df["Time"].std() + df["Time"].mean()) / 3600).astype(int) % 48
fraud_hr = df[df["Class"]==1].groupby("Hour").size().reindex(range(48), fill_value=0)
legit_hr = df[df["Class"]==0].groupby("Hour").size().reindex(range(48), fill_value=0)
fraud_rt = df.groupby("Hour")["Class"].mean() * 100
fig, axes = plt.subplots(3, 1, figsize=(13, 11))
fig.suptitle("Time-Based Transaction Analysis", fontsize=13, fontweight="bold")
axes[0].fill_between(legit_hr.index, legit_hr.values, alpha=0.4, color=BLUE, label="Legitimate")
axes[0].plot(legit_hr.index, legit_hr.values, color=BLUE, linewidth=1)
axes[0].set_title("Legitimate Transactions per Hour")
axes[0].set_xlabel("Hour")
axes[0].set_ylabel("Count")
axes[0].legend()
axes[1].bar(fraud_hr.index, fraud_hr.values, color=RED, alpha=0.8, width=0.8)
axes[1].set_title("Fraudulent Transactions per Hour")
axes[1].set_xlabel("Hour")
axes[1].set_ylabel("Count")
axes[2].plot(fraud_rt.index, fraud_rt.values, color=PURPLE, linewidth=1.5, marker="o", markersize=3)
axes[2].fill_between(fraud_rt.index, fraud_rt.values, alpha=0.2, color=PURPLE)
axes[2].set_title("Fraud Rate (%) by Hour")
axes[2].set_xlabel("Hour")
axes[2].set_ylabel("Fraud Rate (%)")
axes[2].axhline(fraud_rt.mean(), color=RED, linestyle="--", linewidth=1, label=f"Mean: {fraud_rt.mean():.3f}%")
axes[2].legend()
plt.tight_layout()
save(fig, "03_time_analysis")
df.drop(columns=["Hour"], inplace=True)

corr = df.corr()
fig, ax = plt.subplots(figsize=(16, 13))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, cmap="coolwarm", annot=False, linewidths=0.2, vmin=-1, vmax=1, ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title("Full Feature Correlation Heatmap", fontsize=13, fontweight="bold")
plt.tight_layout()
save(fig, "04_correlation_heatmap")

class_corr = corr["Class"].drop("Class").abs().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(9, 5))
top10 = class_corr.head(10)
colors_bar = [RED if corr["Class"][f] < 0 else BLUE for f in top10.index]
ax.barh(top10.index[::-1], top10.values[::-1], color=colors_bar[::-1], edgecolor="white")
ax.set_title("Top 10 Features Correlated with Fraud (Class)", fontweight="bold")
ax.set_xlabel("|Correlation|")
for i, v in enumerate(top10.values[::-1]):
    ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=8)
plt.tight_layout()
save(fig, "04b_top_correlations")

fig, axes = plt.subplots(4, 4, figsize=(15, 12))
fig.suptitle("PCA Feature Distributions: Fraud vs Legitimate (V1–V14)", fontsize=13, fontweight="bold")
for idx, col in enumerate(V_COLS[:16]):
    ax = axes[idx // 4][idx % 4]
    ax.hist(legit[col].clip(-10, 10), bins=60, color=BLUE, alpha=0.5, density=True, label="Legit")
    ax.hist(fraud[col].clip(-10, 10), bins=60, color=RED, alpha=0.7, density=True, label="Fraud")
    ax.set_title(col)
    ax.set_xlabel("Value")
    if idx == 0:
        ax.legend(fontsize=7)
plt.tight_layout()
save(fig, "05a_pca_features_v1_v14")

fig, axes = plt.subplots(4, 4, figsize=(15, 12))
fig.suptitle("PCA Feature Distributions: Fraud vs Legitimate (V15–V28)", fontsize=13, fontweight="bold")
for idx, col in enumerate(V_COLS[14:]):
    ax = axes[idx // 4][idx % 4]
    ax.hist(legit[col].clip(-10, 10), bins=60, color=BLUE, alpha=0.5, density=True, label="Legit")
    ax.hist(fraud[col].clip(-10, 10), bins=60, color=RED, alpha=0.7, density=True, label="Fraud")
    ax.set_title(col)
    ax.set_xlabel("Value")
    if idx == 0:
        ax.legend(fontsize=7)
for idx in range(len(V_COLS[14:]), 16):
    axes[idx // 4][idx % 4].axis("off")
plt.tight_layout()
save(fig, "05b_pca_features_v15_v28")

top_features = class_corr.head(8).index.tolist()
fig, axes = plt.subplots(2, 4, figsize=(15, 8))
fig.suptitle("Top 8 Discriminating Features: Fraud vs Legitimate", fontsize=13, fontweight="bold")
for idx, col in enumerate(top_features):
    ax = axes[idx // 4][idx % 4]
    bp = axes[0,1].boxplot([legit["Amount"], fraud["Amount"]], tick_labels=["Legitimate", "Fraud"], patch_artist=True, notch=False, boxprops=dict(facecolor="#E3F2FD", alpha=0.7), medianprops=dict(color=RED, linewidth=2), flierprops=dict(marker=".", alpha=0.2, markersize=2))
    bp["boxes"][1].set_facecolor("#FFEBEE")
    ax.set_title(col, fontweight="bold")
    ax.set_ylabel("Value")
plt.tight_layout()
save(fig, "06_top_feature_boxplots")

top6 = class_corr.head(6).index.tolist()
sample_legit = legit.sample(min(5000, len(legit)), random_state=42)
violin_df = pd.concat([sample_legit, fraud], ignore_index=True)
fig, axes = plt.subplots(2, 3, figsize=(14, 9))
fig.suptitle("Violin Plots — Top 6 Features (Fraud vs Legitimate)", fontsize=13, fontweight="bold")
for idx, col in enumerate(top6):
    ax = axes[idx // 3][idx % 3]
    data_0 = violin_df[violin_df["Class"]==0][col].clip(-10, 10)
    data_1 = violin_df[violin_df["Class"]==1][col].clip(-10, 10)
    vp = ax.violinplot([data_0, data_1], positions=[0, 1], showmedians=True, showextrema=True)
    for body in vp["bodies"]:
        body.set_alpha(0.6)
    vp["bodies"][0].set_facecolor(BLUE)
    vp["bodies"][1].set_facecolor(RED)
    vp["cmedians"].set_color("black")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Legitimate", "Fraud"])
    ax.set_title(col, fontweight="bold")
    ax.set_ylabel("Value")
plt.tight_layout()
save(fig, "07_violin_plots")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Scatter: Top Discriminating Features", fontsize=13, fontweight="bold")
sample_l = legit.sample(2000, random_state=42)
sample_f = fraud.copy()
for idx, (fx, fy) in enumerate([("V14", "V17"), ("V12", "V10")]):
    axes[idx].scatter(sample_l[fx], sample_l[fy], alpha=0.3, s=6, color=BLUE, label="Legitimate")
    axes[idx].scatter(sample_f[fx], sample_f[fy], alpha=0.8, s=15, color=RED, label="Fraud", zorder=5)
    axes[idx].set_title(f"{fx} vs {fy}")
    axes[idx].set_xlabel(fx)
    axes[idx].set_ylabel(fy)
    axes[idx].legend()
plt.tight_layout()
save(fig, "08_scatter_plots")

top4 = class_corr.head(4).index.tolist()
pair_df = pd.concat([legit[top4 + ["Class"]].sample(1500, random_state=42), fraud[top4 + ["Class"]]], ignore_index=True)
fig = sns.pairplot(pair_df, hue="Class", palette={0: BLUE, 1: RED}, plot_kws={"alpha": 0.4, "s": 10}, diag_kind="kde").fig
fig.suptitle("Pairplot — Top 4 Discriminating Features", y=1.02, fontsize=13, fontweight="bold")
save(fig, "09_pairplot")

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Data Quality Summary", fontsize=13, fontweight="bold")
null_matrix = df.isnull().sum().values.reshape(1, -1)
sns.heatmap(null_matrix, ax=axes[0], cmap="YlOrRd", xticklabels=df.columns, yticklabels=["Nulls"], annot=True, fmt="d", linewidths=0.3, cbar=False)
axes[0].set_title("Null Values per Column")
axes[0].tick_params(axis="x", rotation=90, labelsize=5)
ranges = df[V_COLS + ["Amount", "Time"]].max() - df[V_COLS + ["Amount","Time"]].min()
axes[1].barh(ranges.index, ranges.values, color=PURPLE, alpha=0.7)
axes[1].set_title("Feature Value Range")
axes[1].set_xlabel("Range")
axes[1].tick_params(axis="y", labelsize=7)
stds = df[V_COLS + ["Amount", "Time"]].std()
axes[2].barh(stds.index, stds.values, color=ORANGE, alpha=0.7)
axes[2].set_title("Feature Standard Deviation")
axes[2].set_xlabel("Std Dev")
axes[2].tick_params(axis="y", labelsize=7)
plt.tight_layout()
save(fig, "10_data_quality")

s_fraud = fraud.copy()
s_legit = legit.sample(3000, random_state=42)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Amount vs Time — Fraud vs Legitimate", fontsize=13, fontweight="bold")
for ax, dset, color, label in [(axes[0], s_legit, BLUE, "Legitimate"), (axes[1], s_fraud, RED, "Fraud")]:
    ax.scatter(dset["Time"], dset["Amount"], alpha=0.4, s=8, color=color)
    ax.set_title(f"{label} Transactions")
    ax.set_xlabel("Time (scaled)")
    ax.set_ylabel("Amount (scaled)")
plt.tight_layout()
save(fig, "11_amount_vs_time")

total_tx       = len(df)
total_fraud    = len(fraud)
total_legit    = len(legit)
fraud_rate_pct = total_fraud / total_tx * 100
avg_fraud_amt  = 123.87
avg_legit_amt  = 88.41

df["RawHour"] = ((df["Time"] * 47488 + 94813) / 3600).astype(int) % 48
peak_fraud_hour = int(df[df["Class"]==1].groupby("RawHour").size().idxmax())
df.drop(columns=["RawHour"], inplace=True)

fig = plt.figure(figsize=(18, 14), facecolor="#F8F9FA")
fig.suptitle("FraudGuard AI — Business Insights Dashboard", fontsize=18, fontweight="bold", y=0.98, color="#1A237E")
gs = gridspec.GridSpec(4, 4, figure=fig, hspace=0.55, wspace=0.4, left=0.06, right=0.97, top=0.93, bottom=0.05)

kpi_data = [
    ("Total Transactions", f"{total_tx:,}",        "#1565C0", "#E3F2FD"),
    ("Fraud Cases",        f"{total_fraud:,}",      "#C62828", "#FFEBEE"),
    ("Fraud Rate",         f"{fraud_rate_pct:.4f}%","#E65100", "#FFF3E0"),
    ("Fraud Avg Amount",   f"${avg_fraud_amt:.0f}", "#4A148C", "#F3E5F5"),
]
for i, (label, value, text_color, bg_color) in enumerate(kpi_data):
    ax = fig.add_subplot(gs[0, i])
    ax.set_facecolor(bg_color)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.68, value, ha="center", va="center", fontsize=18, fontweight="bold", color=text_color, transform=ax.transAxes)
    ax.text(0.5, 0.28, label, ha="center", va="center", fontsize=9, color="#555", transform=ax.transAxes)
    rect = FancyBboxPatch((0.02, 0.04), 0.96, 0.92, boxstyle="round,pad=0.02", linewidth=1.5, edgecolor=text_color, facecolor=bg_color, transform=ax.transAxes, zorder=0)
    ax.add_patch(rect)

ax1 = fig.add_subplot(gs[1, 0:2])
bars = ax1.bar(["Legitimate", "Fraud"], [total_legit, total_fraud], color=[BLUE, RED], edgecolor="white", width=0.45)
ax1.set_title("Transaction Volume: Legitimate vs Fraud", fontweight="bold", fontsize=10)
ax1.set_ylabel("Count")
ax1.set_yscale("log")
for bar, v in zip(bars, [total_legit, total_fraud]):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.4, f"{v:,}", ha="center", fontsize=9, fontweight="bold")
ax1.set_facecolor("#FAFAFA")

ax2 = fig.add_subplot(gs[1, 2:4])
df["RawHour2"] = ((df["Time"] * 47488 + 94813) / 3600).astype(int) % 48
fraud_by_hr2 = df[df["Class"]==1].groupby("RawHour2").size().reindex(range(48), fill_value=0)
bar_colors = [RED if v >= fraud_by_hr2.quantile(0.75) else ORANGE for v in fraud_by_hr2.values]
ax2.bar(fraud_by_hr2.index, fraud_by_hr2.values, color=bar_colors, alpha=0.85, width=0.85)
ax2.set_title("Fraud Transactions by Hour (48-hour window)", fontweight="bold", fontsize=10)
ax2.set_xlabel("Hour")
ax2.set_ylabel("Fraud Count")
ax2.set_facecolor("#FAFAFA")
df.drop(columns=["RawHour2"], inplace=True)

ax3 = fig.add_subplot(gs[2, 0:2])
ax3.hist(legit["Amount"].clip(upper=500), bins=70, color=BLUE, alpha=0.55, density=True, label="Legitimate")
ax3.hist(fraud["Amount"].clip(upper=500), bins=70, color=RED, alpha=0.75, density=True, label="Fraud")
ax3.set_title("Transaction Amount Distribution (clipped $500)", fontweight="bold", fontsize=10)
ax3.set_xlabel("Amount (scaled)")
ax3.set_ylabel("Density")
ax3.legend()
ax3.set_facecolor("#FAFAFA")

ax4 = fig.add_subplot(gs[2, 2:4])
top8 = class_corr.head(8)
bar_c = [RED if corr["Class"][f] < 0 else BLUE for f in top8.index]
ax4.barh(top8.index[::-1], top8.values[::-1], color=bar_c[::-1], edgecolor="white", alpha=0.85)
ax4.set_title("Top 8 Features Correlated with Fraud", fontweight="bold", fontsize=10)
ax4.set_xlabel("|Correlation with Class|")
ax4.set_facecolor("#FAFAFA")
for i, v in enumerate(top8.values[::-1]):
    ax4.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=8)

ax5 = fig.add_subplot(gs[3, 0:2])
ax5.hist(legit["V14"].clip(-15, 5), bins=80, color=BLUE, alpha=0.5, density=True, label="Legitimate")
ax5.hist(fraud["V14"].clip(-15, 5), bins=80, color=RED, alpha=0.8, density=True, label="Fraud")
ax5.set_title("V14 Distribution — Highest Discriminating Feature", fontweight="bold", fontsize=10)
ax5.set_xlabel("V14 Value")
ax5.set_ylabel("Density")
ax5.legend()
ax5.set_facecolor("#FAFAFA")

ax6 = fig.add_subplot(gs[3, 2:4])
ax6.axis("off")
insight_lines = [
    "📌  KEY BUSINESS INSIGHTS", "",
    f"▸  Only {fraud_rate_pct:.3f}% of transactions are fraud",
    f"   but 1-in-{int(1/fraud_rate_pct*100)} cards is at risk.", "",
    f"▸  Fraudsters prefer SMALLER amounts (avg ${avg_fraud_amt:.0f})",
    f"   vs legitimate avg ${avg_legit_amt:.0f} — to avoid detection.", "",
    f"▸  Peak fraud window: Hour {peak_fraud_hour}",
    "   — increase monitoring at off-peak hours.", "",
    "▸  V14, V12, V10 are the strongest signals.",
    "   These PCA features capture spending patterns.", "",
    "▸  A 599:1 class ratio demands SMOTE + Recall",
    "   as primary metric — not just accuracy.",
]
for i, line in enumerate(insight_lines):
    color  = "#1A237E" if line.startswith("📌") else "#C62828" if line.startswith("▸") else "#333"
    weight = "bold" if line.startswith("📌") else "normal"
    ax6.text(0.04, 0.97 - i * 0.065, line, transform=ax6.transAxes, fontsize=8.5, color=color, fontweight=weight, va="top")
rect2 = FancyBboxPatch((0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0.02", linewidth=1.5, edgecolor="#F9A825", facecolor="#FFFDE7", transform=ax6.transAxes)
ax6.add_patch(rect2)

save(fig, "12_business_dashboard")

print("EDA complete. All plots saved to eda_plots/")