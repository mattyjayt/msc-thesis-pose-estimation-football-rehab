"""Variable-length temporal training with validation-only model selection."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from rehab_motion.artifacts import create_run_directory, write_json
from rehab_motion.config import ExperimentConfig
from rehab_motion.data.splits import SPLITS
from rehab_motion.evaluation import evaluate_run
from rehab_motion.models import Conv1DGRU, TemporalConvolutionalNetwork
from rehab_motion.runtime import inspect_runtime


class TemporalSequenceDataset(Dataset):
    """In-memory canonical sequences with exercise identity at every frame."""

    def __init__(
        self,
        dataset_root: Path,
        metadata: pd.DataFrame,
        exercises: list[str],
    ) -> None:
        self.metadata = metadata.reset_index(drop=True)
        self.samples: list[tuple[torch.Tensor, int, float]] = []
        for row in self.metadata.to_dict(orient="records"):
            with np.load(dataset_root / row["derived_path"]) as arrays:
                values = np.asarray(arrays["values"], dtype=np.float32)
            one_hot = np.asarray(
                [float(row["exercise_id"] == exercise) for exercise in exercises],
                dtype=np.float32,
            )
            values = np.concatenate(
                [values, np.repeat(one_hot[None, :], len(values), axis=0)], axis=1
            )
            self.samples.append(
                (
                    torch.from_numpy(values),
                    len(values),
                    float(row["label"] == "correct"),
                )
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, float, int]:
        values, length, target = self.samples[index]
        return values, length, target, index


def collate_sequences(
    batch: list[tuple[torch.Tensor, int, float, int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    values, lengths, targets, indices = zip(*batch, strict=True)
    return (
        pad_sequence(list(values), batch_first=True),
        torch.tensor(lengths, dtype=torch.long),
        torch.tensor(targets, dtype=torch.float32),
        torch.tensor(indices, dtype=torch.long),
    )


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, np.ndarray, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    loss_function = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_examples = 0
    probabilities: list[np.ndarray] = []
    sample_indices: list[np.ndarray] = []
    with torch.set_grad_enabled(training):
        for values, lengths, targets, indices in loader:
            values = values.to(device)
            lengths = lengths.to(device)
            targets = targets.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(values, lengths)
            loss = loss_function(logits, targets)
            if optimizer is not None:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            total_loss += float(loss.detach()) * len(targets)
            total_examples += len(targets)
            probabilities.append(torch.sigmoid(logits).detach().cpu().numpy())
            sample_indices.append(indices.numpy())
    return (
        total_loss / total_examples,
        np.concatenate(probabilities),
        np.concatenate(sample_indices),
    )


def _save_training_plot(history: list[dict[str, Any]], path: Path, model_name: str) -> None:
    epochs = [row["epoch"] for row in history]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(epochs, [row["train_loss"] for row in history], label="Train", marker="o")
    axis.plot(
        epochs, [row["validation_loss"] for row in history], label="Validation", marker="o"
    )
    losses = [row[name] for row in history for name in ("train_loss", "validation_loss")]
    padding = max(0.05, (max(losses) - min(losses)) * 0.1)
    axis.set_ylim(max(0.0, min(losses) - padding), max(losses) + padding)
    axis.set(title=f"{model_name} · early-stopping history", xlabel="Epoch", ylabel="BCE loss")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def train_temporal_models(
    experiment: ExperimentConfig,
    *,
    model_names: list[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Train GRU/TCN models and export the same prediction contract as baselines."""

    selected_models = model_names or ["gru", "tcn"]
    unknown = set(selected_models) - {"gru", "tcn"}
    if unknown:
        raise ValueError(f"Unknown temporal models: {sorted(unknown)}")
    runtime = inspect_runtime(experiment.runtime.device)
    device = torch.device(runtime["selected_device"])
    torch.manual_seed(experiment.seed)
    np.random.seed(experiment.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(experiment.seed)

    dataset_root = experiment.paths.data_root / "ui_prmd" / "reduced"
    preprocessed_root = dataset_root / "derived" / "preprocessed" / "standard"
    metadata = pd.read_parquet(preprocessed_root / "sequence_index.parquet")
    exercises = sorted(metadata["exercise_id"].unique())
    datasets = {
        split: TemporalSequenceDataset(
            dataset_root,
            metadata.loc[metadata["split"] == split],
            exercises,
        )
        for split in SPLITS
    }
    run_dir = create_run_directory(experiment.paths.artifact_root, experiment.name)
    (run_dir / "models").mkdir()
    write_json(
        run_dir / "run.json",
        {
            "name": experiment.name,
            "status": "running",
            "dataset": "ui-prmd-reduced",
            "models": selected_models,
            "seed": experiment.seed,
            "device": runtime["selected_device"],
            "config": experiment.model_dump(mode="json"),
            "evaluation": {
                "split": "fixed_subject_holdout_v1",
                "test_subjects": experiment.subject_split.test_subjects,
                "threshold": 0.5,
                "model_selection": "validation_loss",
                "test_used_for_selection": False,
            },
        },
    )

    model_parameters: dict[str, Any] = {}
    for model_name in selected_models:
        torch.manual_seed(experiment.seed)
        input_channels = 117 + len(exercises)
        model_class = Conv1DGRU if model_name == "gru" else TemporalConvolutionalNetwork
        model = model_class(
            input_channels=input_channels,
            channels=experiment.temporal.channels,
            dropout=experiment.temporal.dropout,
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=experiment.temporal.learning_rate,
            weight_decay=experiment.temporal.weight_decay,
        )
        generator = torch.Generator().manual_seed(experiment.seed)
        loaders = {
            split: DataLoader(
                datasets[split],
                batch_size=experiment.temporal.batch_size,
                shuffle=split == "train",
                generator=generator if split == "train" else None,
                collate_fn=collate_sequences,
                num_workers=0,
            )
            for split in SPLITS
        }
        best_loss = float("inf")
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0
        history: list[dict[str, Any]] = []
        for epoch in range(1, experiment.temporal.max_epochs + 1):
            train_loss, _, _ = _run_epoch(model, loaders["train"], device, optimizer)
            validation_loss, _, _ = _run_epoch(model, loaders["validation"], device, None)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                }
            )
            if progress:
                progress(
                    f"{model_name} epoch {epoch}: train={train_loss:.4f} "
                    f"validation={validation_loss:.4f}"
                )
            if validation_loss < best_loss - 1e-5:
                best_loss = validation_loss
                best_epoch = epoch
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
                stale_epochs = 0
            else:
                stale_epochs += 1
            if stale_epochs >= experiment.temporal.patience:
                break

        if best_state is None:
            raise RuntimeError(f"No checkpoint selected for {model_name}")
        model.load_state_dict(best_state)
        checkpoint = {
            "model_name": model_name,
            "state_dict": best_state,
            "input_channels": input_channels,
            "channels": experiment.temporal.channels,
            "dropout": experiment.temporal.dropout,
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
        }
        torch.save(checkpoint, run_dir / "models" / f"{model_name}.pt")
        write_json(run_dir / f"{model_name}_history.json", {"epochs": history})
        _save_training_plot(
            history, run_dir / "plots" / f"{model_name}_training.png", model_name
        )
        model_parameters[model_name] = {
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
        }

        for split in SPLITS:
            epoch_result = _run_epoch(model, loaders[split], device, None)
            probabilities = epoch_result[1]
            indices = epoch_result[2]
            predictions = datasets[split].metadata.iloc[indices].copy()
            predictions["target"] = (predictions["label"] == "correct").astype(np.int64)
            predictions["probability"] = probabilities
            predictions["predicted"] = np.asarray(probabilities >= 0.5, dtype=np.int64)
            predictions["correct_prediction"] = (
                predictions["target"] == predictions["predicted"]
            )
            predictions.to_csv(
                run_dir / "predictions" / f"{model_name}_{split}.csv", index=False
            )

    metrics = evaluate_run(run_dir)
    manifest_path = run_dir / "run.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(
        {
            "status": "completed",
            "sequence_count": len(metadata),
            "input_channels": 117 + len(exercises),
            "model_parameters": model_parameters,
        }
    )
    write_json(manifest_path, manifest)
    return {"run_dir": run_dir, "metrics": metrics, "model_parameters": model_parameters}
