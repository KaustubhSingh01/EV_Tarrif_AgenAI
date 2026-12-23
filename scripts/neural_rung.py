"""Rung 4 of the forecast ladder: a small GRU, trained outside the project environment.

PyTorch is not a project dependency. The work is split so that an existing PyTorch environment can
run the training without installing anything into it:

    .venv python       scripts/neural_rung.py export    writes artifacts/neural_input.npz
    any torch python   scripts/neural_rung.py train     writes artifacts/neural_predictions.npz
    .venv python       scripts/run_pipeline.py --stages forecast      scores the predictions

The GRU reads the same inputs as LightGBM, hour after hour for each zone. Every input is at least 24
hours old, so its memory cannot see the day it predicts.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
INPUT = ARTIFACTS / "neural_input.npz"
OUTPUT = ARTIFACTS / "neural_predictions.npz"

SEEDS = (1, 2, 3)
HIDDEN, EMBEDDING, DROPOUT = 64, 8, 0.2
LEARNING_RATE, WEIGHT_DECAY = 2e-3, 1e-2
BATCH_ZONES, CROP_HOURS = 64, 168
MAX_EPOCHS, PATIENCE, VALIDATION_HOURS = 300, 40, 48


def export() -> None:
    from ev_tariff.config import load_config
    from ev_tariff.data.panel import CityPanel
    from ev_tariff.forecasting.neural import build_input

    config = load_config()
    arrays = build_input(CityPanel.load(config.paths.processed_dir), config.forecast)
    np.savez(INPUT, **arrays)
    print(f"wrote {INPUT.name}: {' x '.join(map(str, arrays['features'].shape))}")


def train() -> None:
    # Keep pandas and pyarrow out of this step: next to PyTorch they can crash Python on exit.
    import torch
    from torch import nn

    class DemandGRU(nn.Module):
        def __init__(self, n_inputs: int, n_zones: int) -> None:
            super().__init__()
            self.zone = nn.Embedding(n_zones, EMBEDDING)
            self.enter = nn.Sequential(
                nn.Linear(n_inputs + EMBEDDING, HIDDEN), nn.GELU(), nn.Dropout(DROPOUT)
            )
            self.memory = nn.GRU(HIDDEN, HIDDEN, batch_first=True)
            self.leave = nn.Sequential(nn.LayerNorm(HIDDEN), nn.Dropout(DROPOUT))
            self.output = nn.Linear(HIDDEN, 1)
            nn.init.zeros_(self.output.weight)  # start from the baseline forecast
            nn.init.zeros_(self.output.bias)

        def forward(self, x: Any, zone: Any) -> Any:
            identity = self.zone(zone)[:, None].expand(-1, x.shape[1], -1)
            entered = self.enter(torch.cat([x, identity], dim=-1))
            remembered, _ = self.memory(entered)
            return self.output(self.leave(entered + remembered)).squeeze(-1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    data = dict(np.load(INPUT))
    n_hours, n_zones, n_inputs = data["features"].shape

    def tensor(values: Any) -> Any:  # zones first
        return torch.tensor(np.swapaxes(values, 0, 1), dtype=torch.float32, device=device)

    target, level = tensor(data["target"]), tensor(data["level"])
    weight = level / level.mean()
    all_zones = torch.arange(n_zones, device=device)

    def fit(train_end: int, score_end: int, seed: int) -> tuple[Any, int]:
        torch.manual_seed(seed)
        known = data["features"][:train_end].reshape(-1, n_inputs)
        scaled = (data["features"] - known.mean(axis=0)) / (known.std(axis=0) + 1e-6)
        x = tensor(np.clip(scaled, -5, 5))
        fit_end = train_end - VALIDATION_HOURS
        model = DemandGRU(n_inputs, n_zones).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )
        scaler = torch.amp.GradScaler(device, enabled=use_amp)
        best_loss, best_state, best_epoch = float("inf"), None, 0
        for epoch in range(MAX_EPOCHS):
            model.train()
            for zones in torch.randperm(n_zones, device=device).split(BATCH_ZONES):
                crop = min(CROP_HOURS, fit_end)
                start = int(torch.randint(0, fit_end - crop + 1, (1,)))
                window = slice(start, start + crop)
                with torch.autocast(device, enabled=use_amp):
                    predicted = model(x[zones, window], zones)
                error = (predicted.float() - target[zones, window]).abs()
                loss = (error * weight[zones, window]).mean()
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            model.eval()
            with torch.no_grad():
                predicted = model(x[:, :train_end], all_zones)[:, fit_end:]
                miss = (predicted - target[:, fit_end:train_end]).abs()
                loss = float((miss * weight[:, fit_end:train_end]).mean())
            if loss < best_loss:
                best_loss, best_epoch = loss, epoch
                best_state = {name: value.clone() for name, value in model.state_dict().items()}
            elif epoch - best_epoch >= PATIENCE:
                break
        if best_state is None:
            raise RuntimeError("Training never produced a finite validation loss")
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            predicted = model(x[:, :score_end], all_zones)[:, train_end:]
        return predicted.double().cpu().numpy().T, best_epoch

    started = time.perf_counter()
    relative = np.full((n_hours, n_zones), np.nan)
    epochs = []
    for train_end, length in data["folds"]:
        rows = slice(int(train_end), int(train_end + length))
        runs = [fit(rows.start, rows.stop, seed) for seed in SEEDS]
        relative[rows] = np.mean([predicted for predicted, _ in runs], axis=0)
        epochs.append([epoch for _, epoch in runs])
    scored = np.isfinite(relative)
    predicted = np.where(scored, np.maximum(data["base"] + data["level"] * relative, 0), np.nan)
    details = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if use_amp else "cpu",
        "parameters": sum(p.numel() for p in DemandGRU(n_inputs, n_zones).parameters()),
        "seeds": SEEDS,
        "best_epochs": epochs,
        "seconds": round(time.perf_counter() - started, 1),
    }
    np.savez(
        OUTPUT,
        predicted=predicted,
        digest=data["digest"],
        details=json.dumps(details),
    )
    print(json.dumps(details))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["export", "train"])
    {"export": export, "train": train}[parser.parse_args().step]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
