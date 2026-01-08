import numpy as np
import matplotlib.pyplot as plt

# 再現性
rng = np.random.default_rng(0)

# 時間軸
x = np.linspace(0, 10, 60)

# 系列 A
yA = (
    0.9 * np.sin(x)
    + 0.25 * np.sin(2.2 * x + 0.4)
    + 0.05 * rng.normal(size=x.size)
)

# 系列 B（横・縦方向にずらす）
x_shift = x + 0.6
yB = (
    0.9 * np.sin(x_shift)
    + 0.25 * np.sin(2.2 * x_shift + 0.4)
    + 0.05 * rng.normal(size=x.size)
    + 0.6
)

# 描画
plt.figure(figsize=(8, 4))
plt.plot(x, yA, "-o", markersize=3, linewidth=1.5, label="Series A")
plt.plot(x, yB, "-o", markersize=3, linewidth=1.5, label="Series B")

# Aの i 番目 ↔ Bの (i-3) 番目 を点線で接続
offset = 3
for i in range(offset, len(x)):
    plt.plot(
        [x[i], x[i - offset]],
        [yA[i], yB[i - offset]],
        linestyle="dotted",
        color="gray",
        alpha=0.6,
        linewidth=1
    )

plt.title("Correspondence")
plt.xlabel("Time")
plt.ylabel("Value")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
