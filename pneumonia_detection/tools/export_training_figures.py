"""
从已有 training_run_*.json / checkpoint 导出训练曲线图（无需重新训练）。
用法（在项目根目录 pneumonia_detection 下）:
  python tools/export_training_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from visualization.training_plots import (  # noqa: E402
    plot_loss_comparison,
    plot_training_history,
)

CHECKPOINT_DIR = ROOT / "outputs" / "checkpoints"
OUT_DIR = ROOT / "outputs" / "figures"


def _load_json_runs():
    if not CHECKPOINT_DIR.is_dir():
        return []
    files = sorted(CHECKPOINT_DIR.glob("training_run_*.json"))
    out = []
    for p in files:
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"跳过 {p.name}: {e}")
            continue
        run_id = data.get("run_id") or p.stem.replace("training_run_", "")
        history = data.get("history")
        if not isinstance(history, dict) or "train_loss" not in history:
            continue
        out.append(
            {
                "run_id": run_id,
                "model": (data.get("model") or "unknown"),
                "path": p,
                "history": history,
            }
        )
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = _load_json_runs()
    if not runs:
        print("未在 outputs/checkpoints 下找到 training_run_*.json（含 history）。")
        print("请确认已保存过训练记录，或将对方的 json 放到该目录后再运行本脚本。")
        return 1

    for r in runs:
        rid = r["run_id"]
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in rid)
        png = OUT_DIR / f"training_curve_{safe}.png"
        print(f"导出: {r['model']} ({rid}) -> {png}")
        fig = plot_training_history(r["history"], save_path=str(png), dpi=300)
        plt.close(fig)

    if len(runs) >= 2:
        by_name: dict = {}
        for r in runs:
            label = f"{r.get('model', '?')} ({r['run_id']})"
            by_name[label] = r["history"]
        comp = OUT_DIR / "loss_val_comparison.png"
        print(f"多模型对比 -> {comp}")
        fig2 = plot_loss_comparison(by_name, save_path=str(comp), dpi=300)
        plt.close(fig2)

    print(f"完成。图片目录: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
