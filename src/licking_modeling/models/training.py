"""
training.py
-----------
Training loop and utilities for the GRU licking model.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Optional, Tuple, Callable
from pathlib import Path
import json
import time

from .gru_model import LickingGRU, GatedLickingLoss, LickingDataset, collate_sessions
from ..data.features import compute_feature_stats, normalize_features, get_h0_feature_indices


class EarlyStopping:
    """Early stopping handler."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        """
        Initialize early stopping.

        Args:
            patience: Number of epochs without improvement before stopping
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        """
        Check if training should stop.

        Args:
            val_loss: Current validation loss

        Returns:
            True if training should stop
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


def train_epoch(
    model: LickingGRU,
    dataloader: DataLoader,
    criterion: GatedLickingLoss,
    optimizer: optim.Optimizer,
    device: torch.device,
    gradient_clip_norm: float = 1.0,
) -> float:
    """
    Train for one epoch.

    Args:
        model: The model to train
        dataloader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        gradient_clip_norm: Maximum gradient norm for clipping

    Returns:
        Average training loss
    """
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch, lengths in dataloader:
        # move to device
        features = batch["features"].to(device)
        spont = batch["spont"].to(device)
        response = batch["response"].to(device)
        stimulus = batch["stimulus"].to(device)
        mask = batch["mask"].to(device)
        h0_features = batch.get("h0_features")
        if h0_features is not None:
            h0_features = h0_features.to(device)
        engaged = batch.get("engaged")
        if engaged is not None:
            engaged = engaged.to(device)

        # forward pass
        optimizer.zero_grad()
        probs, _ = model(features, lengths, h0_features=h0_features)

        # compute loss
        loss = criterion(probs, spont, response, stimulus, mask, engaged=engaged)

        # backward pass
        loss.backward()

        # gradient clipping
        if gradient_clip_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)

        optimizer.step()

        # accumulate
        batch_size = features.shape[0]
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


def validate(
    model: LickingGRU,
    dataloader: DataLoader,
    criterion: GatedLickingLoss,
    device: torch.device,
) -> float:
    """
    Validate the model.

    Args:
        model: The model to validate
        dataloader: Validation data loader
        criterion: Loss function
        device: Device to validate on

    Returns:
        Average validation loss
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch, lengths in dataloader:
            features = batch["features"].to(device)
            spont = batch["spont"].to(device)
            response = batch["response"].to(device)
            stimulus = batch["stimulus"].to(device)
            mask = batch["mask"].to(device)
            h0_features = batch.get("h0_features")
            if h0_features is not None:
                h0_features = h0_features.to(device)
            engaged = batch.get("engaged")
            if engaged is not None:
                engaged = engaged.to(device)

            probs, _ = model(features, lengths, h0_features=h0_features)
            loss = criterion(probs, spont, response, stimulus, mask, engaged=engaged)

            batch_size = features.shape[0]
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / max(total_samples, 1)


def _process_session_onpolicy(
    model: LickingGRU,
    sess: Dict,
    criterion: GatedLickingLoss,
    device: torch.device,
    feature_stats: Dict[str, np.ndarray],
    fidx: Dict[str, int],
    ar_indices: Dict[str, int],
) -> Tuple[torch.Tensor, int]:
    """Process one session fully on-policy (step-by-step with model predictions)."""
    T = sess["num_trials"]
    feat_mean = feature_stats["mean"]
    feat_std = feature_stats["std"]

    features_norm = torch.tensor(sess["features"], dtype=torch.float32, device=device)
    spont_true = torch.tensor(sess["spont"], dtype=torch.float32, device=device)
    response_true = torch.tensor(sess["response"], dtype=torch.float32, device=device)
    stimulus = sess["stimulus"]
    engaged_true = None
    if "engaged" in sess:
        engaged_true = torch.tensor(sess["engaged"], dtype=torch.float32, device=device)

    # Raw thirst for satiation_interaction
    thirst_idx = fidx.get("thirst_fraction")
    if thirst_idx is not None:
        thirst_raw = float(features_norm[0, thirst_idx].item() * feat_std[thirst_idx] + feat_mean[thirst_idx])
    else:
        thirst_raw = 0.0

    # h0
    h0_tensor = None
    if "h0_features" in sess and model.h0_input_size > 0:
        h0_tensor = torch.tensor(
            sess["h0_features"], dtype=torch.float32, device=device
        ).unsqueeze(0)

    if h0_tensor is not None:
        hidden = model.compute_h0(h0_tensor)
    else:
        hidden = model.init_hidden(1, device)

    # Running counters
    cumulative_rewards = 0
    cumulative_timeouts = 0
    trials_since_last_reward = 0
    prev_spont = 0
    prev_response = 0

    def _norm(idx, raw_val):
        return float((raw_val - feat_mean[idx]) / max(feat_std[idx], 1e-8))

    all_probs = []
    for t in range(T):
        if t > 0:
            # Replace autoregressive features with model-derived values
            x_t = features_norm[t].clone()
            if "prev_spont" in ar_indices:
                x_t[ar_indices["prev_spont"]] = _norm(ar_indices["prev_spont"], prev_spont)
            if "prev_response" in ar_indices:
                x_t[ar_indices["prev_response"]] = _norm(ar_indices["prev_response"], prev_response)
            if "trials_since_last_reward" in ar_indices:
                x_t[ar_indices["trials_since_last_reward"]] = _norm(
                    ar_indices["trials_since_last_reward"], trials_since_last_reward)
            if "cumulative_rewards" in ar_indices:
                x_t[ar_indices["cumulative_rewards"]] = _norm(
                    ar_indices["cumulative_rewards"], cumulative_rewards)
            if "reward_rate" in ar_indices:
                x_t[ar_indices["reward_rate"]] = _norm(
                    ar_indices["reward_rate"], cumulative_rewards / t)
            if "timeout_rate" in ar_indices:
                x_t[ar_indices["timeout_rate"]] = _norm(
                    ar_indices["timeout_rate"], cumulative_timeouts / t)
            if "satiation_interaction" in ar_indices:
                x_t[ar_indices["satiation_interaction"]] = _norm(
                    ar_indices["satiation_interaction"], thirst_raw * cumulative_rewards)
            x_input = x_t.unsqueeze(0).unsqueeze(0)
        else:
            x_input = features_norm[0].unsqueeze(0).unsqueeze(0)

        probs_t, hidden = model(x_input, hidden=hidden, h0_features=h0_tensor)
        all_probs.append(probs_t.squeeze(0))

        # Sample action from predictions (no gradient)
        with torch.no_grad():
            p = probs_t.squeeze().cpu().numpy()
        sampled_spont = int(np.random.rand() < float(p[0]))
        if sampled_spont:
            is_hit = False
            has_timeout = True
            sampled_response = 0
        else:
            stim = stimulus[t]
            if stim == 0:  # go
                sampled_response = int(np.random.rand() < float(p[1]))
                is_hit = (sampled_response == 1)
                has_timeout = False
            elif stim == 1:  # nogo
                sampled_response = int(np.random.rand() < float(p[2]))
                is_hit = False
                has_timeout = (sampled_response == 1)
            else:
                sampled_response = 0
                is_hit = False
                has_timeout = False
        prev_spont = sampled_spont
        prev_response = sampled_response
        if is_hit:
            cumulative_rewards += 1
            trials_since_last_reward = 0
        else:
            trials_since_last_reward += 1
        if has_timeout:
            cumulative_timeouts += 1

    all_probs_tensor = torch.cat(all_probs, dim=0).unsqueeze(0)
    mask = torch.ones(1, T, dtype=torch.float32, device=device)
    loss = criterion(
        all_probs_tensor,
        spont_true.unsqueeze(0),
        response_true.unsqueeze(0),
        torch.tensor(stimulus, dtype=torch.float32, device=device).unsqueeze(0),
        mask,
        engaged=engaged_true.unsqueeze(0) if engaged_true is not None else None,
    )
    return loss, T


def _process_session_tf(
    model: LickingGRU,
    sess: Dict,
    criterion: GatedLickingLoss,
    device: torch.device,
) -> Tuple[torch.Tensor, int]:
    """Process one session teacher-forced (single batched forward pass)."""
    T = sess["num_trials"]
    features = torch.tensor(sess["features"], dtype=torch.float32, device=device).unsqueeze(0)
    spont = torch.tensor(sess["spont"], dtype=torch.float32, device=device).unsqueeze(0)
    response = torch.tensor(sess["response"], dtype=torch.float32, device=device).unsqueeze(0)
    stimulus = torch.tensor(sess["stimulus"], dtype=torch.float32, device=device).unsqueeze(0)
    mask = torch.ones(1, T, dtype=torch.float32, device=device)

    h0_tensor = None
    if "h0_features" in sess and model.h0_input_size > 0:
        h0_tensor = torch.tensor(
            sess["h0_features"], dtype=torch.float32, device=device
        ).unsqueeze(0)

    engaged = None
    if "engaged" in sess:
        engaged = torch.tensor(sess["engaged"], dtype=torch.float32, device=device).unsqueeze(0)

    probs, _ = model(features, h0_features=h0_tensor)
    loss = criterion(probs, spont, response, stimulus, mask, engaged=engaged)
    return loss, T


def train_epoch_scheduled(
    model: LickingGRU,
    sessions: List[Dict],
    criterion: GatedLickingLoss,
    optimizer: optim.Optimizer,
    device: torch.device,
    feature_stats: Dict[str, np.ndarray],
    p_sample: float,
    gradient_clip_norm: float = 1.0,
    accumulation_steps: int = 8,
) -> float:
    """
    Train for one epoch with scheduled sampling (per-session).

    Each session is either fully teacher-forced or fully on-policy:
    - With probability p_sample, the session is processed on-policy (step-by-step
      with model's own predictions feeding the next step's autoregressive features).
    - With probability 1-p_sample, the session is teacher-forced (single forward pass).

    TF sessions use a fast batched forward pass; on-policy sessions use slower
    step-by-step processing. This hybrid is ~3x faster than per-step sampling
    while providing the same exposure-bias correction.

    Args:
        model: The model to train
        sessions: List of normalized session dicts
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        feature_stats: Feature normalization stats (mean/std) for denorm/renorm
        p_sample: Probability that a session is processed on-policy
        gradient_clip_norm: Maximum gradient norm for clipping
        accumulation_steps: Number of sessions to accumulate gradients over

    Returns:
        Average training loss
    """
    model.train()
    total_loss = 0.0
    total_trials = 0

    # Feature name → index mapping
    feature_names = sessions[0].get("feature_names", [])
    fidx = {name: i for i, name in enumerate(feature_names)}

    # Autoregressive feature indices
    ar_features = [
        "prev_spont", "prev_response", "prev_stimulus",
        "trials_since_last_reward", "cumulative_rewards",
        "reward_rate", "timeout_rate", "satiation_interaction",
    ]
    ar_indices = {name: fidx[name] for name in ar_features if name in fidx}

    # Shuffle sessions
    order = np.random.permutation(len(sessions))

    optimizer.zero_grad()

    for count, sess_i in enumerate(order):
        sess = sessions[sess_i]

        # Per-session decision: on-policy or teacher-forced
        if np.random.rand() < p_sample:
            loss, n_trials = _process_session_onpolicy(
                model, sess, criterion, device, feature_stats, fidx, ar_indices
            )
        else:
            loss, n_trials = _process_session_tf(model, sess, criterion, device)

        # Gradient accumulation
        scaled_loss = loss / accumulation_steps
        scaled_loss.backward()

        total_loss += loss.item() * n_trials
        total_trials += n_trials

        if (count + 1) % accumulation_steps == 0:
            if gradient_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()
            optimizer.zero_grad()

    # Final update for remaining accumulated gradients
    if (count + 1) % accumulation_steps != 0:
        if gradient_clip_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        optimizer.step()
        optimizer.zero_grad()

    return total_loss / max(total_trials, 1)


def train_model(
    model: LickingGRU,
    train_sessions: List[Dict],
    val_sessions: List[Dict],
    config: Dict,
    device: torch.device,
    checkpoint_dir: Optional[Path] = None,
    verbose: bool = True,
    scheduled_sampling: bool = False,
    ss_p_max: float = 0.5,
    ss_warmup_epochs: int = 20,
) -> Dict:
    """
    Full training loop.

    Args:
        model: The model to train
        train_sessions: Training session data
        val_sessions: Validation session data
        config: Training configuration
        device: Device to train on
        checkpoint_dir: Directory to save checkpoints
        verbose: Whether to print progress
        scheduled_sampling: If True, use scheduled sampling during training
        ss_p_max: Maximum sampling probability (reached at ss_warmup_epochs)
        ss_warmup_epochs: Epochs to linearly ramp p_sample from 0 to ss_p_max

    Returns:
        Dictionary with training history
    """
    # compute feature stats from training sessions for z-score normalization
    feature_stats = compute_feature_stats(train_sessions)

    # compute h0-specific normalization stats (subset of full feature stats)
    h0_stats = None
    if train_sessions and "h0_features" in train_sessions[0] and "feature_names" in train_sessions[0]:
        h0_indices = get_h0_feature_indices(train_sessions[0]["feature_names"])
        h0_stats = {
            "mean": feature_stats["mean"][h0_indices],
            "std": feature_stats["std"][h0_indices],
        }

    def normalize_session(s):
        normalized = {**s, "features": normalize_features(s["features"], feature_stats)}
        if "h0_features" in s and h0_stats is not None:
            normalized["h0_features"] = normalize_features(
                s["h0_features"].reshape(1, -1), h0_stats
            ).flatten()
        return normalized

    # create normalized copies for training (do NOT modify originals)
    train_normalized = [normalize_session(s) for s in train_sessions]
    val_normalized = [normalize_session(s) for s in val_sessions]

    # create datasets from normalized copies
    train_dataset = LickingDataset(train_normalized, device=torch.device("cpu"))
    val_dataset = LickingDataset(val_normalized, device=torch.device("cpu"))

    # create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.get("batch_size", 16),
        shuffle=True,
        collate_fn=collate_sessions,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.get("batch_size", 16),
        shuffle=False,
        collate_fn=collate_sessions,
    )

    # setup training
    criterion = GatedLickingLoss(
        reduction="mean",
        engagement_weight=config.get("engagement_weight", 1.0),
    )
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.get("learning_rate", 1e-3),
        weight_decay=config.get("weight_decay", 1e-5),
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    early_stopping = EarlyStopping(
        patience=config.get("early_stopping_patience", 10)
    )

    # training history
    history = {
        "train_loss": [],
        "val_loss": [],
        "learning_rates": [],
        "best_epoch": 0,
        "best_val_loss": float("inf"),
    }

    best_state = None
    max_epochs = config.get("max_epochs", 100)
    gradient_clip = config.get("gradient_clip_norm", 1.0)

    start_time = time.time()

    for epoch in range(max_epochs):
        # train
        if scheduled_sampling:
            # Linear warmup: p_sample goes from 0 to ss_p_max over ss_warmup_epochs
            if ss_warmup_epochs > 0:
                p_sample = min(ss_p_max, ss_p_max * epoch / ss_warmup_epochs)
            else:
                p_sample = ss_p_max
            train_loss = train_epoch_scheduled(
                model, train_normalized, criterion, optimizer, device,
                feature_stats, p_sample, gradient_clip,
            )
        else:
            train_loss = train_epoch(
                model, train_loader, criterion, optimizer, device, gradient_clip
            )

        # validate
        val_loss = validate(model, val_loader, criterion, device)

        # record history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["learning_rates"].append(optimizer.param_groups[0]["lr"])

        # check for best model
        if val_loss < history["best_val_loss"]:
            history["best_val_loss"] = val_loss
            history["best_epoch"] = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            if checkpoint_dir:
                torch.save(best_state, checkpoint_dir / "best_model.pt")

        # learning rate scheduling
        scheduler.step(val_loss)

        # early stopping
        if early_stopping(val_loss):
            if verbose:
                print(f"Early stopping at epoch {epoch + 1}")
            break

        # logging
        if verbose and (epoch + 1) % 10 == 0:
            elapsed = time.time() - start_time
            ss_str = f" | p_sample: {p_sample:.2f}" if scheduled_sampling else ""
            print(
                f"Epoch {epoch + 1}/{max_epochs} | "
                f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.2e} | "
                f"Time: {elapsed:.1f}s{ss_str}"
            )

    # restore best model
    if best_state is not None:
        model.load_state_dict(best_state)

    history["total_epochs"] = len(history["train_loss"])
    history["total_time"] = time.time() - start_time
    history["feature_stats"] = feature_stats

    return history


def predict_session(
    model: LickingGRU,
    session: Dict,
    device: torch.device,
    feature_stats: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """
    Get predictions for a single session.

    Args:
        model: Trained model
        session: Session dictionary with features
        device: Device to run on
        feature_stats: Optional normalization stats (mean/std). If provided,
                       features are z-score normalized before the forward pass.

    Returns:
        Dictionary with predictions:
            - p_spont: (T,) spontaneous probabilities
            - p_go: (T,) go response probabilities
            - p_nogo: (T,) nogo response probabilities
    """
    model.eval()

    feat = session["features"]
    if feature_stats is not None:
        feat = normalize_features(feat, feature_stats)

    features = torch.tensor(
        feat, dtype=torch.float32, device=device
    ).unsqueeze(0)  # (1, T, F)

    # Extract h0_features if available
    h0_feat = None
    if "h0_features" in session:
        h0_raw = session["h0_features"]
        if feature_stats is not None:
            # h0_features are session-level features extracted at raw scale;
            # normalize using the corresponding indices from the full feature stats
            feature_names = session.get("feature_names", [])
            h0_indices = get_h0_feature_indices(feature_names)
            h0_mean = feature_stats["mean"][h0_indices]
            h0_std = feature_stats["std"][h0_indices]
            h0_raw = (h0_raw - h0_mean) / h0_std
        h0_feat = torch.tensor(
            h0_raw, dtype=torch.float32, device=device
        ).unsqueeze(0)  # (1, h0_input_size)

    with torch.no_grad():
        probs, _ = model(features, h0_features=h0_feat)

    probs = probs.squeeze(0).cpu().numpy()  # (T, 3 or 4)

    result = {
        "p_spont": probs[:, 0],
        "p_go": probs[:, 1],
        "p_nogo": probs[:, 2],
    }
    if probs.shape[1] >= 4:
        result["p_engaged"] = probs[:, 3]
    return result


def predict_sessions(
    model: LickingGRU,
    sessions: List[Dict],
    device: torch.device,
) -> List[Dict[str, np.ndarray]]:
    """
    Get predictions for multiple sessions.

    Args:
        model: Trained model
        sessions: List of session dictionaries
        device: Device to run on

    Returns:
        List of prediction dictionaries
    """
    return [predict_session(model, session, device) for session in sessions]
