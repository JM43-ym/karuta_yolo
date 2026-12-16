"""Five-point illuminance mapping. Run with uv run python illuminance/illuminance_mapper.py."""
from pathlib import Path
from datetime import datetime
import csv
import math
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle
from matplotlib.tri import Triangulation, LinearTriInterpolator
from matplotlib.colors import Normalize

OUT = Path(__file__).resolve().parent / "results"
NAMES = ("Top left", "Top right", "Bottom left", "Bottom right", "Center")
POINTS = np.array([[0, 1], [1, 1], [0, 0], [1, 0], [.5, .5]])
TRI = Triangulation(POINTS[:, 0], POINTS[:, 1], [[0, 1, 4], [1, 3, 4], [3, 2, 4], [2, 0, 4]])


def draw(fig, values, limits=None, cards=True):
    fig.clear()
    ax = fig.add_subplot(111)
    lo, hi = limits if limits else (min(values), max(values))
    if hi == lo:
        hi = lo + 1
    x, y = np.meshgrid(np.linspace(0, 1, 301), np.linspace(0, 1, 301))
    z = LinearTriInterpolator(TRI, np.asarray(values, dtype=float))(x, y)
    im = ax.pcolormesh(x, y, z, cmap="turbo", norm=Normalize(lo, hi), shading="auto")
    levels = np.linspace(lo, hi, 11)
    levels = levels[(levels > min(values)) & (levels < max(values))]
    if len(levels):
        ax.contour(x, y, z, levels=levels, colors="white", linewidths=.65, alpha=.7)
    if cards:
        for cx in (.18, .37, .63, .82):
            for cy in np.linspace(.16, .84, 5):
                ax.add_patch(Rectangle((cx-.079, cy-.063), .158, .126,
                                       facecolor="none", edgecolor="white", linewidth=1.2))
    for (px, py), v in zip(POINTS, values):
        ax.plot(px, py, "ko", markersize=4, clip_on=False)
        dx = 8 if px == 0 else -8 if px == 1 else 0
        dy = -10 if py == 1 else 10
        ax.annotate(f"{v:g} lx", (px, py), xytext=(dx, dy), textcoords="offset points",
                    ha="left" if px == 0 else "right" if px == 1 else "center",
                    va="top" if py == 1 else "bottom",
                    bbox=dict(boxstyle="round,pad=.25", fc="white", ec="#526475", alpha=.94),
                    fontsize=11, fontweight="bold")
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect=.75, xticks=[], yticks=[],
           title="Illuminance map")
    fig.colorbar(im, ax=ax, label="Illuminance (lx)", extend="both" if limits else "neither")
    avg = float(np.mean(values))
    uniformity = f"{min(values)/avg:.3f}" if avg else "N/A"
    ax.set_xlabel(f"5 measured points | Mean: {avg:.1f} lx | Uniformity: {uniformity}\n"
                  "Piecewise linear interpolation; schematic card positions")
    fig.tight_layout()


def main():
    root = tk.Tk()
    root.title("照度マップ作成")
    root.geometry("1080x730")
    controls = ttk.Frame(root, padding=16)
    controls.pack(side="left", fill="y")
    preview = ttk.Frame(root)
    preview.pack(side="right", fill="both", expand=True)
    fig = Figure(figsize=(7, 5.5), dpi=100)
    canvas = FigureCanvasTkAgg(fig, master=preview)
    canvas.get_tk_widget().pack(fill="both", expand=True)
    entries = []
    for label, value in zip(("左上", "右上", "左下", "右下", "中央"), (853, 871, 822, 855, 935)):
        ttk.Label(controls, text=label + " (lx)").pack(anchor="w", pady=(8, 0))
        entry = ttk.Entry(controls, width=18)
        entry.insert(0, str(value))
        entry.pack(anchor="w")
        entries.append(entry)
    fixed = tk.BooleanVar(value=False)
    cards = tk.BooleanVar(value=True)
    ttk.Checkbutton(controls, text="カラーバー固定", variable=fixed).pack(anchor="w", pady=(15, 0))
    bounds = []
    for label, value in (("下限", "800"), ("上限", "950")):
        ttk.Label(controls, text=label).pack(anchor="w")
        entry = ttk.Entry(controls, width=18)
        entry.insert(0, value)
        entry.pack(anchor="w")
        bounds.append(entry)
    ttk.Checkbutton(controls, text="札配置を表示", variable=cards).pack(anchor="w", pady=8)
    ttk.Label(controls, text="照明条件・メモ").pack(anchor="w")
    memo = ttk.Entry(controls, width=25)
    memo.pack(anchor="w")
    status = ttk.Label(controls, wraplength=220)
    status.pack(anchor="w", pady=10)

    def read():
        values = [float(e.get()) for e in entries]
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("照度は0以上の有限な数値を入力してください。")
        limits = tuple(float(e.get()) for e in bounds) if fixed.get() else None
        if limits and (not all(map(math.isfinite, limits)) or not 0 <= limits[0] < limits[1]):
            raise ValueError("カラーバーの上下限を確認してください。")
        return values, limits

    def render(save=False):
        try:
            values, limits = read()
            draw(fig, values, limits, cards.get())
            canvas.draw()
            avg = float(np.mean(values))
            u = min(values) / avg if avg else None
            status.config(text=f"平均: {avg:.1f} lx\n最小: {min(values):g} lx\n最大: {max(values):g} lx\n均斉度: " + (f"{u:.3f}" if u is not None else "N/A"))
            if save:
                OUT.mkdir(parents=True, exist_ok=True)
                now = datetime.now()
                base = OUT / now.strftime("illuminance_%Y%m%d_%H%M%S_%f")
                for ext in (".png", ".svg"):
                    fig.savefig(base.with_suffix(ext), dpi=300, facecolor="white", bbox_inches="tight")
                with base.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["datetime", *NAMES, "mean_lx", "min_lx", "max_lx", "uniformity", "scale_min", "scale_max", "cards", "memo"])
                    writer.writerow([now.isoformat(), *values, avg, min(values), max(values), u, *(limits or (min(values), max(values) if max(values) != min(values) else min(values)+1)), cards.get(), memo.get()])
                messagebox.showinfo("保存完了", str(base) + " (.png / .svg / .csv)")
        except Exception as exc:
            messagebox.showerror("エラー", str(exc))

    ttk.Button(controls, text="プレビュー更新", command=render).pack(fill="x", pady=4)
    ttk.Button(controls, text="画像・CSV保存", command=lambda: render(True)).pack(fill="x", pady=4)
    render()
    root.mainloop()


if __name__ == "__main__":
    main()
