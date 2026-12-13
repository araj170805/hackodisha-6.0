#!/usr/bin/env python3
"""Train SignalCare SignTCN on S01 (train) with CE label smoothing + jitter + temporal dropout, S03 (val), S05 (test)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.dataset import LandmarkSequenceDataset, load_capture_files, signer_wise_split
from ml.models import build_model, count_parameters, ensure_torch_runtime
from ml.train import evaluate_model, set_seed
from ml.vocab import CLASSES

PROCESSED_DIR = ROOT / "ml" / "data" / "processed"
SIGNERS_CSV = ROOT / "ml" / "data" / "signers_real.csv"
LOG_PATH = ROOT / "ml" / "logs" / "train.log"
BEST_PT = ROOT / "ml" / "checkpoints" / "best.pt"
ARTIFACTS_CKPT = ROOT / "artifacts" / "checkpoints" / "sign_tcn_fp32.pt"
METRICS_JSON = ROOT / "artifacts" / "reports" / "train_metrics.json"


@torch.no_grad()
def eval_loss_and_metrics(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict]:
    model.eval()
    total_loss = 0.0
    total_items = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item()) * x.size(0)
        total_items += x.size(0)
    metrics = evaluate_model(model, loader, device)
    return total_loss / max(total_items, 1), metrics


def main() -> None:
    epochs = 50
    patience = 10
    batch_size = 16
    lr = 5e-4
    weight_decay = 1e-2
    seed = 42

    set_seed(seed)
    ensure_torch_runtime()
    device = torch.device("cpu")

    samples = load_capture_files(
        [PROCESSED_DIR / "train.json", PROCESSED_DIR / "val.json", PROCESSED_DIR / "test.json"]
    )
    train_s, val_s, test_s = signer_wise_split(samples, signers_csv=SIGNERS_CSV)
    assert {s.signer_id for s in train_s} == {"S01"}
    assert {s.signer_id for s in val_s} == {"S03"}
    assert {s.signer_id for s in test_s} == {"S05"}

    train_ds = LandmarkSequenceDataset(train_s, augment=True, seed=seed)
    train_eval_ds = LandmarkSequenceDataset(train_s, augment=False, seed=seed)
    val_ds = LandmarkSequenceDataset(val_s, augment=False, seed=seed)
    test_ds = LandmarkSequenceDataset(test_s, augment=False, seed=seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = build_model("tcn", dropout=0.35).to(device)
    param_count = count_parameters(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    BEST_PT.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_CKPT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    no_improve = 0
    history: list[dict[str, float]] = []
    log_lines: list[str] = []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct_tr = 0
        total_tr = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            # Spatial jitter + 10% temporal frame dropout (training only)
            x = x + torch.randn_like(x) * 0.02
            frame_mask = (torch.rand(x.size(0), x.size(1), 1, device=x.device) > 0.1).float()
            x = x * frame_mask
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            running_loss += float(loss.item()) * x.size(0)
            correct_tr += int((logits.argmax(dim=-1) == y).sum().item())
            total_tr += x.size(0)

        scheduler.step()
        train_loss = running_loss / max(total_tr, 1)
        train_acc = correct_tr / max(total_tr, 1)
        val_loss, val_metrics = eval_loss_and_metrics(model, val_loader, criterion, device)

        line = (
            f"epoch={epoch:02d} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_top1={val_metrics['top1_accuracy']:.4f} "
            f"val_top3={val_metrics['top3_accuracy']:.4f}"
        )
        print(line, flush=True)
        log_lines.append(line)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_top1": val_metrics["top1_accuracy"],
                "val_top3": val_metrics["top3_accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                stop_msg = f"Early stopping triggered at epoch {epoch} (best_epoch={best_epoch}, best_val_loss={best_val_loss:.4f})"
                print(stop_msg, flush=True)
                log_lines.append(stop_msg)
                break

    elapsed_sec = time.perf_counter() - t0
    assert best_state is not None
    model.load_state_dict(best_state)

    ckpt_payload = {
        "arch": "tcn",
        "state_dict": model.state_dict(),
        "param_count": param_count,
        "classes": list(CLASSES),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
    }
    torch.save(ckpt_payload, BEST_PT)
    torch.save(ckpt_payload, ARTIFACTS_CKPT)

    train_final = evaluate_model(model, train_eval_loader, device)
    val_final = evaluate_model(model, val_loader, device)
    test_final = evaluate_model(model, test_loader, device)

    s05_classes = sorted({s.label_name for s in test_s})
    summary = {
        "arch": "tcn",
        "param_count": param_count,
        "checkpoint": str(ARTIFACTS_CKPT),
        "best_checkpoint": str(BEST_PT),
        "is_synthetic_only": False,
        "epochs_trained": len(history),
        "best_epoch": best_epoch,
        "training_time_sec": round(elapsed_sec, 2),
        "splits": {
            "train_signers": ["S01"],
            "val_signers": ["S03"],
            "test_signers": ["S05"],
            "train_takes": len(train_s),
            "val_takes": len(val_s),
            "test_takes": len(test_s),
            "test_classes_present": s05_classes,
        },
        "train_metrics": train_final,
        "val_metrics": val_final,
        "test_metrics": test_final,
        "history": history,
    }
    METRICS_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary_line = (
        f"FINAL train_top1={train_final['top1_accuracy']:.4f} val_top1={val_final['top1_accuracy']:.4f} "
        f"test_top1={test_final['top1_accuracy']:.4f} test_top3={test_final['top3_accuracy']:.4f} "
        f"epochs={len(history)} time_sec={elapsed_sec:.2f}"
    )
    print(summary_line)
    log_lines.append(summary_line)
    LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
