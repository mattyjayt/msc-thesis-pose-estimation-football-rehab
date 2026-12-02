"""Train simple and temporal DTW-similarity approximations with frozen evaluation."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from rehab_motion.artifacts import write_json
from rehab_motion.config import ExperimentConfig
from rehab_motion.pairs import SPLITS
from rehab_motion.runtime import inspect_runtime
from rehab_motion.similarity_baselines import (
    engineered_pair_features,
    fit_ridge_regressor,
    fit_training_mean,
)
from rehab_motion.similarity_data import (
    PairSimilarityDataset,
    collate_similarity_pairs,
    load_scaled_sequences,
)
from rehab_motion.similarity_evaluation import (
    calibration_bins,
    failure_strata,
    regression_metrics,
)
from rehab_motion.similarity_models import SymmetricSimilarityNetwork


def _loader(
    dataset: PairSimilarityDataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
        collate_fn=collate_similarity_pairs,
        num_workers=0,
    )


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> float:
    training = optimizer is not None
    model.train(training)
    loss_function = nn.MSELoss()
    total_loss = 0.0
    total_examples = 0
    with torch.set_grad_enabled(training):
        for left, left_lengths, right, right_lengths, targets, _ in loader:
            left = left.to(device)
            right = right.to(device)
            targets = targets.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            predicted = model(left, left_lengths.to(device), right, right_lengths.to(device))
            loss = loss_function(predicted, targets)
            if optimizer is not None:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            total_loss += float(loss.detach()) * len(targets)
            total_examples += len(targets)
    return total_loss / total_examples


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


@torch.no_grad()
def _predict_neural(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    predictions: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    elapsed = 0.0
    for left, left_lengths, right, right_lengths, _, batch_indices in loader:
        _synchronize(device)
        started = time.perf_counter()
        predicted = model(
            left.to(device),
            left_lengths.to(device),
            right.to(device),
            right_lengths.to(device),
        )
        _synchronize(device)
        elapsed += time.perf_counter() - started
        predictions.append(predicted.cpu().numpy())
        indices.append(batch_indices.numpy())
    count = sum(len(values) for values in predictions)
    return (
        np.concatenate(predictions),
        np.concatenate(indices),
        1000.0 * elapsed / count,
    )


def _save_history_plot(history: list[dict[str, Any]], path: Path, name: str) -> None:
    epochs = [row["epoch"] for row in history]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(epochs, [row["train_loss"] for row in history], label="Train", marker="o")
    axis.plot(
        epochs,
        [row["validation_loss"] for row in history],
        label="Validation",
        marker="o",
    )
    axis.set(title=f"{name} · DTW similarity regression", xlabel="Epoch", ylabel="MSE")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def train_similarity_models(
    experiment: ExperimentConfig,
    *,
    dtw_root: Path,
    output_root: Path,
    model_names: list[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Fit on train pairs, select on validation, and evaluate frozen test models."""

    selected_models = model_names or ["gru", "tcn"]
    unknown = set(selected_models) - {"gru", "tcn"}
    if unknown:
        raise ValueError(f"Unknown similarity models: {sorted(unknown)}")
    output_root.mkdir(parents=True, exist_ok=True)
    for directory in ["models", "predictions", "plots"]:
        (output_root / directory).mkdir(exist_ok=True)
    pairs = pd.read_parquet(dtw_root / "pair_predictions.parquet")
    scaled_index = pd.read_parquet(dtw_root / "scaling" / "scaled_index.parquet")
    sequences = load_scaled_sequences(experiment.paths.data_root, scaled_index)
    computed = {
        split: pairs.loc[
            (pairs["split"] == split) & (pairs["status"] == "computed")
        ].reset_index(drop=True)
        for split in SPLITS
    }
    if any(computed[split].empty for split in SPLITS):
        raise ValueError("Similarity training requires computed pairs in every split")
    datasets = {
        split: PairSimilarityDataset(computed[split], sequences) for split in SPLITS
    }
    angle_channels = next(iter(sequences.values())).shape[1]
    runtime = inspect_runtime(experiment.runtime.device)
    device = torch.device(runtime["selected_device"])
    torch.manual_seed(experiment.seed)
    np.random.seed(experiment.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(experiment.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    write_json(
        output_root / "run.json",
        {
            "name": experiment.name,
            "status": "running",
            "dataset": "ucf101-ucf-source-groups",
            "models": ["direct_dtw", "mean", "ridge", *selected_models],
            "seed": experiment.seed,
            "device": runtime["selected_device"],
            "dtw_root": str(dtw_root),
            "config": experiment.model_dump(mode="json"),
            "evaluation": {
                "target": "direct_dtw_similarity",
                "model_selection": "validation_mse",
                "test_used_for_selection": False,
                "pair_independence_assumption": False,
                "clinical_correctness_target": False,
            },
        },
    )

    prediction_frames: dict[str, pd.DataFrame] = {}
    runtimes: dict[tuple[str, str], float | None] = {}
    for model_name in ["direct_dtw", "mean", "ridge", *selected_models]:
        model_frames = []
        for split in SPLITS:
            frame = pairs.loc[pairs["split"] == split].copy().reset_index(drop=True)
            frame["model"] = model_name
            frame["target_similarity"] = frame["similarity"]
            frame["predicted_similarity"] = np.nan
            frame["inference_ms_per_pair"] = np.nan
            model_frames.append(frame)
        prediction_frames[model_name] = pd.concat(model_frames, ignore_index=True)

    for split in SPLITS:
        direct = prediction_frames["direct_dtw"]
        selected = direct["split"] == split
        direct.loc[selected, "predicted_similarity"] = direct.loc[selected, "similarity"]
        if "dtw_ms" in direct:
            direct.loc[selected, "inference_ms_per_pair"] = direct.loc[
                selected, "dtw_ms"
            ]
            runtimes[("direct_dtw", split)] = float(
                direct.loc[selected & (direct["status"] == "computed"), "dtw_ms"].median()
            )
        else:
            runtimes[("direct_dtw", split)] = None

    mean_target = fit_training_mean(computed["train"]["similarity"].to_numpy())
    for split in SPLITS:
        started = time.perf_counter()
        predicted = np.full(len(computed[split]), mean_target)
        elapsed = 1000.0 * (time.perf_counter() - started) / len(predicted)
        frame = prediction_frames["mean"]
        split_frame = frame.loc[frame["split"] == split]
        indices = split_frame.index[split_frame["status"] == "computed"]
        frame.loc[indices, "predicted_similarity"] = predicted
        frame.loc[frame["split"] == split, "inference_ms_per_pair"] = elapsed
        runtimes[("mean", split)] = elapsed

    train_features = np.asarray(
        [
            engineered_pair_features(sequences[row["clip_a"]], sequences[row["clip_b"]])[0]
            for row in computed["train"].to_dict(orient="records")
        ]
    )
    ridge = fit_ridge_regressor(
        train_features,
        computed["train"]["similarity"].to_numpy(),
    )
    feature_names = engineered_pair_features(
        next(iter(sequences.values())), next(iter(sequences.values()))
    )[1]
    joblib.dump(
        {"model": ridge, "feature_names": feature_names, "angle_channels": angle_channels},
        output_root / "models" / "ridge.joblib",
    )
    for split in SPLITS:
        started = time.perf_counter()
        features = np.asarray(
            [
                engineered_pair_features(sequences[row["clip_a"]], sequences[row["clip_b"]])[0]
                for row in computed[split].to_dict(orient="records")
            ]
        )
        predicted = np.clip(ridge.predict(features), 0.0, 1.0)
        elapsed = 1000.0 * (time.perf_counter() - started) / len(predicted)
        frame = prediction_frames["ridge"]
        split_indices = frame.index[frame["split"] == split]
        computed_indices = split_indices[
            frame.loc[split_indices, "status"].to_numpy() == "computed"
        ]
        frame.loc[computed_indices, "predicted_similarity"] = predicted
        frame.loc[split_indices, "inference_ms_per_pair"] = elapsed
        runtimes[("ridge", split)] = elapsed

    training_parameters: dict[str, Any] = {}
    for model_name in selected_models:
        torch.manual_seed(experiment.seed)
        model = SymmetricSimilarityNetwork(
            architecture=model_name,
            angle_channels=angle_channels,
            channels=experiment.temporal.channels,
            dropout=experiment.temporal.dropout,
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=experiment.temporal.learning_rate,
            weight_decay=experiment.temporal.weight_decay,
        )
        train_loader = _loader(
            datasets["train"],
            batch_size=experiment.temporal.batch_size,
            shuffle=True,
            seed=experiment.seed,
        )
        validation_loader = _loader(
            datasets["validation"],
            batch_size=experiment.temporal.batch_size,
            shuffle=False,
            seed=experiment.seed,
        )
        best_loss = float("inf")
        best_epoch = 0
        best_state = None
        stale_epochs = 0
        history: list[dict[str, Any]] = []
        for epoch in range(1, experiment.temporal.max_epochs + 1):
            train_loss = _run_epoch(model, train_loader, device, optimizer)
            validation_loss = _run_epoch(model, validation_loader, device, None)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                }
            )
            if progress:
                progress(
                    f"{model_name} epoch {epoch}: train={train_loss:.6f} "
                    f"validation={validation_loss:.6f}"
                )
            if validation_loss < best_loss - 1e-6:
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
        checkpoint = {
            "model_name": model_name,
            "state_dict": best_state,
            "angle_channels": angle_channels,
            "channels": experiment.temporal.channels,
            "dropout": experiment.temporal.dropout,
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
            "target": "direct_dtw_similarity",
        }
        torch.save(checkpoint, output_root / "models" / f"{model_name}.pt")
        write_json(output_root / f"{model_name}_history.json", {"epochs": history})
        _save_history_plot(
            history, output_root / "plots" / f"{model_name}_training.png", model_name
        )
        model.load_state_dict(best_state)
        training_parameters[model_name] = {
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
        }
        for split in SPLITS:
            loader = _loader(
                datasets[split],
                batch_size=experiment.temporal.batch_size,
                shuffle=False,
                seed=experiment.seed,
            )
            predicted, row_indices, elapsed = _predict_neural(model, loader, device)
            frame = prediction_frames[model_name]
            split_indices = frame.index[frame["split"] == split]
            computed_indices = split_indices[
                frame.loc[split_indices, "status"].to_numpy() == "computed"
            ]
            frame.loc[computed_indices[row_indices], "predicted_similarity"] = predicted
            frame.loc[split_indices, "inference_ms_per_pair"] = elapsed
            runtimes[(model_name, split)] = elapsed

    all_predictions = pd.concat(prediction_frames.values(), ignore_index=True)
    all_predictions["absolute_error"] = np.abs(
        all_predictions["predicted_similarity"] - all_predictions["target_similarity"]
    )
    metrics: dict[str, Any] = {}
    calibration_rows = []
    for model_name in prediction_frames:
        metrics[model_name] = {}
        for split in SPLITS:
            split_frame = all_predictions.loc[
                (all_predictions["model"] == model_name)
                & (all_predictions["split"] == split)
                & (all_predictions["status"] == "computed")
            ]
            result = regression_metrics(
                split_frame["target_similarity"].to_numpy(),
                split_frame["predicted_similarity"].to_numpy(),
            )
            model_split = (all_predictions["model"] == model_name) & (
                all_predictions["split"] == split
            )
            result["candidate_pairs"] = int(model_split.sum())
            result["excluded_pairs"] = result["candidate_pairs"] - result["support"]
            result["inference_ms_per_pair"] = runtimes[(model_name, split)]
            metrics[model_name][split] = result
            for row in calibration_bins(
                split_frame["target_similarity"].to_numpy(),
                split_frame["predicted_similarity"].to_numpy(),
            ):
                calibration_rows.append({"model": model_name, "split": split, **row})
        for split in SPLITS:
            frame = all_predictions.loc[
                (all_predictions["model"] == model_name)
                & (all_predictions["split"] == split)
            ]
            frame.to_parquet(
                output_root / "predictions" / f"{model_name}_{split}.parquet", index=False
            )
            frame.to_csv(output_root / "predictions" / f"{model_name}_{split}.csv", index=False)

    write_json(output_root / "metrics.json", metrics)
    pd.DataFrame(calibration_rows).to_csv(output_root / "calibration_bins.csv", index=False)
    strata = failure_strata(all_predictions)
    strata.to_csv(output_root / "failure_strata.csv", index=False)
    failures = all_predictions.loc[
        (all_predictions["split"] == "test")
        & (all_predictions["status"] == "computed")
    ].sort_values(["model", "absolute_error"], ascending=[True, False])
    failures.groupby("model", group_keys=False).head(50).to_csv(
        output_root / "test_failures.csv", index=False
    )

    figure, axis = plt.subplots(figsize=(8, 5))
    for model_name in metrics:
        test = all_predictions.loc[
            (all_predictions["model"] == model_name)
            & (all_predictions["split"] == "test")
            & (all_predictions["status"] == "computed")
        ]
        axis.scatter(
            test["target_similarity"],
            test["predicted_similarity"],
            s=8,
            alpha=0.25,
            label=model_name,
        )
    axis.plot([0, 1], [0, 1], "k--", linewidth=1)
    axis.set(
        title="Frozen test DTW-similarity approximation",
        xlabel="Direct DTW target",
        ylabel="Predicted similarity",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_root / "plots" / "test_predictions.png", dpi=150)
    plt.close(figure)

    manifest_path = output_root / "run.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(
        {
            "status": "completed",
            "angle_channels": angle_channels,
            "input_channels": 2 * angle_channels,
            "training_pairs": len(computed["train"]),
            "validation_pairs": len(computed["validation"]),
            "test_pairs": len(computed["test"]),
            "training_parameters": training_parameters,
        }
    )
    write_json(manifest_path, manifest)
    return {
        "output_root": output_root,
        "metrics": metrics,
        "predictions": all_predictions,
        "training_parameters": training_parameters,
    }
