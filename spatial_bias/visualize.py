import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
#  nohup python /data/wufanghao/AAAI_2025/benchmark/spatial_bias/test.py > /data/wufanghao/AAAI_2025/benchmark/spatial_bias/distance_correlation_visual_hard.log 2>&1 &
from scipy.stats import pointbiserialr
import statsmodels.api as sm
import os,math
DATA_PATH = "/data/wufanghao/AAAI_2025/benchmark/spatial_bias/distance_correlation_hard.json"

with open(DATA_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

df = pd.DataFrame(data)

print("Total samples:", len(df))
print(df.head())

# correct ∈ {0,1}
# d_euclid, d_x, d_y ∈ ℝ⁺

# 欧式距离分桶（推荐）
def accuracy_by_bins(df, dist_col, n_bins=5):
    df = df.copy()
    df["bin"] = pd.qcut(df[dist_col], q=n_bins, duplicates="drop")
    acc = df.groupby("bin")["correct"].mean()
    cnt = df.groupby("bin")["correct"].count()
    return acc, cnt

acc_e, cnt_e = accuracy_by_bins(df, "d_euclid", n_bins=8)

print("Accuracy by Euclidean Distance Bin:")
print(pd.DataFrame({
    "accuracy": acc_e,
    "count": cnt_e
}))
# plt.figure()
# acc_e.plot(kind="bar")
# plt.ylabel("Accuracy")
# plt.xlabel("Euclidean Distance Bin")
# plt.title("Accuracy vs Euclidean Distance")
# plt.tight_layout()
# plt.show()
# Point-Biserial Correlation（核心统计指标）
y = df["correct"].values
print(type(df["image_size_x"]))
print(df["image_size_x"])
r_e, p_e = pointbiserialr(y, df["d_euclid"]/np.hypot(df["image_size_x"],df["image_size_y"])*1000)
r_x, p_x = pointbiserialr(y, df["d_x"]/df["image_size_x"]*1000)
r_y, p_y = pointbiserialr(y, df["d_y"]/df["image_size_y"]*1000)

print("Point-Biserial Correlation Results:")
print(f"Euclidean: r={r_e:.4f}, p={p_e:.4e}")
print(f"Horizontal(dx): r={r_x:.4f}, p={p_x:.4e}")
print(f"Vertical(dy): r={r_y:.4f}, p={p_y:.4e}")
# Logistic Regression（dx / dy 谁更显著）
X = df[["d_x", "d_y"]]
X = sm.add_constant(X)   # 加 bias 项
y = df["correct"]

logit = sm.Logit(y, X)
result = logit.fit()

print(result.summary())
# 横向 vs 纵向偏置可视化（非常推荐）
# 方法 A：dx / dy 分桶对比
acc_x, _ = accuracy_by_bins(df, "d_x", n_bins=8)
acc_y, _ = accuracy_by_bins(df, "d_y", n_bins=8)

# plt.figure()
# acc_x.values.plot(label="Horizontal (dx)", marker="o")
# acc_y.values.plot(label="Vertical (dy)", marker="s")

# plt.xlabel("Distance Bin (Near → Far)")
# plt.ylabel("Accuracy")
# plt.title("Horizontal vs Vertical Spatial Bias")
# plt.legend()
# plt.tight_layout()
# plt.show()
# 2D 平面（dx, dy → correctness）
# plt.figure()
# plt.scatter(
#     df["d_x"],
#     df["d_y"],
#     c=df["correct"],
#     alpha=0.4
# )

# plt.xlabel("Horizontal Distance (dx)")
# plt.ylabel("Vertical Distance (dy)")
# plt.title("Correctness Distribution in Spatial Space")
# plt.colorbar(label="Correct (1) / Incorrect (0)")
# plt.tight_layout()
# plt.show()


# 绘图
FIG_DIR = "/data/wufanghao/AAAI_2025/benchmark/spatial_bias/figures"
os.makedirs(FIG_DIR, exist_ok=True)
# 正确率 vs 欧式距离（柱状图）
plt.figure(figsize=(6, 4))
acc_e.plot(kind="bar")
plt.ylabel("Accuracy")
plt.xlabel("Euclidean Distance Bin")
plt.title("Accuracy vs Euclidean Distance")
plt.tight_layout()

out_path = os.path.join(FIG_DIR, "acc_vs_euclidean_distance.png")
plt.savefig(out_path, dpi=300)
plt.close()

print(f"Saved: {out_path}")
# 横向 vs 纵向距离分桶对比（折线图）
plt.figure(figsize=(6, 4))

plt.plot(acc_x.values, marker="o", label="Horizontal (dx)")
plt.plot(acc_y.values, marker="s", label="Vertical (dy)")

plt.xlabel("Distance Bin (Near → Far)")
plt.ylabel("Accuracy")
plt.title("Horizontal vs Vertical Spatial Bias")
plt.legend()
plt.tight_layout()

out_path = os.path.join(FIG_DIR, "horizontal_vs_vertical_bias.png")
plt.savefig(out_path, dpi=300)
plt.close()

print(f"Saved: {out_path}")
# 正确性在 (dx, dy) 空间分布（散点图）
plt.figure(figsize=(6, 5))

sc = plt.scatter(
    df["d_x"]/df["image_size_x"]*1000,
    df["d_y"]/df["image_size_y"]*1000,
    c=df["correct"],
    alpha=0.4
)

plt.xlabel("Horizontal Distance (dx)")
plt.ylabel("Vertical Distance (dy)")
plt.title("Correctness Distribution in Spatial Space")
plt.colorbar(sc, label="Correct (1) / Incorrect (0)")
plt.tight_layout()

out_path = os.path.join(FIG_DIR, "correctness_dx_dy_scatter.png")
plt.savefig(out_path, dpi=300)
plt.close()

print(f"Saved: {out_path}")
# figures/
# ├── acc_vs_euclidean_distance.png
# ├── horizontal_vs_vertical_bias.png
# └── correctness_dx_dy_scatter.png


