"""
命令行训练（与 web/app 模型训练页逻辑一致），便于用 GPU 跑固定轮次并生成 training_run_*.json。

用法（在 pneumonia_detection 根目录下）:
  python tools/run_train_cli.py
  python tools/run_train_cli.py --model resnet50 --epochs 5
  python tools/run_train_cli.py --all --epochs 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

# 与 models/model_factory.py 中注册一致
ALL_MODELS = [
    "resnet50",
    "vgg16",
    "densenet121",
    "efficientnet_b0",
    "vit_base",
    "swin_tiny",
]

DATA_DIR = ROOT.parent / "zhanglabdata-chest-xray-DatasetNinja"
TRAIN_DIR = str(DATA_DIR / "train" / "img")
TEST_DIR = str(DATA_DIR / "test" / "img")
CHECKPOINT_DIR = str(ROOT / "outputs" / "checkpoints")


def _load_completed_models(mode: str, epochs: int) -> set[str]:
    """
    扫描已有 training_run_*.json，返回“已完成指定轮数”的模型集合。

    判定条件：
    - model 匹配
    - mode 匹配
    - error 为空
    - history.train_loss / history.val_loss 长度均 >= epochs
    """
    completed: set[str] = set()
    ckpt_dir = Path(CHECKPOINT_DIR)
    if not ckpt_dir.exists():
        return completed

    for p in ckpt_dir.glob("training_run_*.json"):
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            model = data.get("model")
            run_mode = data.get("mode")
            err = data.get("error")
            history = data.get("history") or {}
            train_loss = history.get("train_loss") or []
            val_loss = history.get("val_loss") or []
            if (
                model in ALL_MODELS
                and run_mode == mode
                and err in (None, "", "null")
                and len(train_loss) >= epochs
                and len(val_loss) >= epochs
            ):
                completed.add(model)
        except Exception:
            continue
    return completed


def _train_one(
    model_name: str,
    device: torch.device,
    train_loader,
    val_loader,
    *,
    mode: str,
    epochs: int,
    batch_size: int,
    lr: float,
) -> int:
    from data import get_dataloaders
    from models import create_model
    from training import Trainer

    print(f"\n========== 模型: {model_name} | {epochs} epochs ==========")

    num_classes = 2 if mode == "binary" else 3
    model = create_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=True,
    )
    train_config = {
        "model": {"name": model_name, "num_classes": num_classes},
        "training": {
            "epochs": epochs,
            "optimizer": {"name": "adamw", "lr": lr, "weight_decay": 0.01},
            "scheduler": {"name": "warmup_cosine", "T_max": epochs, "warmup_epochs": 3, "eta_min": 1e-6},
            "loss": {"name": "cross_entropy", "label_smoothing": 0.1},
            "ema_decay": 0.999,
            "early_stopping": {"enabled": True, "patience": 10},
        },
    }
    # 不生成 swin_tiny_best.pth 等别名副本，避免 checkpoint 占双倍磁盘
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        config=train_config,
        checkpoint_dir=CHECKPOINT_DIR,
        log_dir=str(ROOT / "outputs" / "logs"),
        create_alias_checkpoints=False,
    )
    history = trainer.train(epochs=epochs)
    if history is None:
        history = trainer.history

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    payload = {
        "run_id": trainer.run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": model_name,
        "mode": mode,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "best_val_loss": float(trainer.best_val_loss),
        "best_val_acc": float(trainer.best_val_acc),
        "best_epoch": int(trainer.best_epoch),
        "history": history,
        "train_config": train_config,
        "error": None,
    }
    history_file = os.path.join(CHECKPOINT_DIR, f"training_run_{trainer.run_id}.json")
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"训练记录已保存: {history_file}", flush=True)

    try:
        from visualization.training_plots import plot_training_history
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig_dir = ROOT / "outputs" / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        png = fig_dir / f"training_curve_{trainer.run_id}.png"
        fig = plot_training_history(history, save_path=str(png), dpi=300)
        plt.close(fig)
    except Exception as e:
        print("导出训练曲线图失败:", e, flush=True)
    return trainer.run_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model", default="resnet50", help="单个模型名；与 --all 二选一"
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="依次训练 ALL_MODELS 中的全部 6 个模型",
    )
    ap.add_argument("--mode", default="ternary", choices=["binary", "ternary"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default=None, help="cuda 或 cpu，默认自动")
    ap.add_argument(
        "--force-retrain",
        action="store_true",
        help="即使检测到已完成记录，也强制从头重训（仅对 --all 生效）",
    )
    args = ap.parse_args()

    if not os.path.isdir(TRAIN_DIR) or not os.listdir(TRAIN_DIR):
        print(f"训练数据目录无效或为空: {TRAIN_DIR}", flush=True)
        return 1

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}", flush=True)
    if device.type == "cpu":
        print("未检测到 CUDA，将使用 CPU（较慢）。", flush=True)

    if args.all:
        models = list(ALL_MODELS)
        if not args.force_retrain:
            completed = _load_completed_models(mode=args.mode, epochs=args.epochs)
            if completed:
                print(
                    f"断点续训：检测到已完成模型，自动跳过 -> {sorted(completed)}",
                    flush=True,
                )
            models = [m for m in models if m not in completed]
            if not models:
                print("所有模型都已完成当前设定轮数，无需继续训练。", flush=True)
                return 0
            print(f"将继续训练模型 -> {models}", flush=True)
    else:
        if args.model not in ALL_MODELS:
            print(
                f"未知模型: {args.model}，可选: {', '.join(ALL_MODELS)}",
                flush=True,
            )
            return 1
        models = [args.model]

    from utils import set_seed
    from data import get_dataloaders

    set_seed(42)
    print("加载数据（全任务共用一份 DataLoader）...", flush=True)
    train_loader, val_loader, _ = get_dataloaders(
        train_dir=TRAIN_DIR,
        test_dir=TEST_DIR,
        mode=args.mode,
        batch_size=args.batch_size,
        val_split=0.2,
        num_workers=0,
    )

    failed: list[str] = []
    this_run_ids: list[tuple[str, str]] = []
    for m in models:
        try:
            rid = _train_one(
                m,
                device,
                train_loader,
                val_loader,
                mode=args.mode,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
            )
            this_run_ids.append((m, rid))
        except Exception:
            print(f"[FAIL] 模型 {m} 训练失败:\n{traceback.format_exc()}", flush=True)
            failed.append(m)

    if failed:
        print(f"以下模型未成功: {failed}", flush=True)
        return 1

    if len(this_run_ids) >= 2:
        try:
            from visualization.training_plots import plot_loss_comparison
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            histories: dict = {}
            for model_name, rid in this_run_ids:
                path = os.path.join(CHECKPOINT_DIR, f"training_run_{rid}.json")
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                h = data.get("history")
                if isinstance(h, dict) and "val_loss" in h:
                    histories[f"{model_name}"] = h
            if len(histories) >= 2:
                out = ROOT / "outputs" / "figures" / "loss_val_this_session.png"
                fig = plot_loss_comparison(histories, save_path=str(out), dpi=300)
                plt.close(fig)
                print(f"本次多模型验证损失对比图: {out}", flush=True)
        except Exception as e:
            print("未生成多模型对比图（可之后运行 tools/export_training_figures.py）:", e, flush=True)

    print("全部完成。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
