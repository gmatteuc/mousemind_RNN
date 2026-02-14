"""
gru_model.py
------------
GRU-based sequence model for predicting licking behavior.

Outputs three probabilities per trial:
- p_spont: P(spontaneous lick in quiet window)
- p_go: P(response lick | no spontaneous, go stimulus)
- p_nogo: P(response lick | no spontaneous, nogo stimulus)

Uses a gated likelihood that correctly ignores response labels when spont=1.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import numpy as np


class LickingGRU(nn.Module):
    """
    GRU-based model for predicting licking behavior.

    The model outputs three probabilities per trial:
    - p_spont: probability of spontaneous lick
    - p_go: probability of response lick given no spont and go stimulus
    - p_nogo: probability of response lick given no spont and nogo stimulus

    Includes an h₀ conditioning MLP that maps session-level features
    (thirst_fraction, session_idx, prev_session/all stats) to the initial
    GRU hidden state, replacing the default h₀=0.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
        h0_input_size: int = 0,
        engagement_head: bool = False,
    ):
        """
        Initialize the model.

        Args:
            input_size: Number of input features per trial
            hidden_size: GRU hidden state size
            num_layers: Number of GRU layers
            dropout: Dropout probability
            bidirectional: Whether to use bidirectional GRU
            h0_input_size: Number of session-level features for h₀ MLP
                          (0 to disable h₀ conditioning, use zeros)
            engagement_head: If True, add a P(engaged) output that gates
                            all behavioral probabilities. Output becomes
                            (B, T, 4) with channel 3 = p_engaged.
        """
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.h0_input_size = h0_input_size
        self.use_engagement_head = engagement_head

        # h₀ conditioning MLP: session-level features → initial hidden state
        if h0_input_size > 0:
            h0_output_size = num_layers * self.num_directions * hidden_size
            self.h0_mlp = nn.Sequential(
                nn.Linear(h0_input_size, 32),
                nn.ReLU(),
                nn.Linear(32, h0_output_size),
            )

        # input projection
        self.input_proj = nn.Linear(input_size, hidden_size)

        # GRU layers
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
            batch_first=True,
        )

        # output projection to 3 probabilities
        gru_output_size = hidden_size * self.num_directions
        self.output_proj = nn.Sequential(
            nn.Linear(gru_output_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 3),  # p_spont, p_go, p_nogo
        )

        # Session-level logit bias MLP: direct path from session features to output logits.
        # Upgraded from linear (36 params) to 2-layer MLP (~300 params) to capture
        # nonlinear session-context relationships (e.g., "very thirsty AND early in
        # training" → high baseline). Still bypasses GRU gates.
        if h0_input_size > 0:
            self.session_bias = nn.Sequential(
                nn.Linear(h0_input_size, 16),
                nn.ReLU(),
                nn.Linear(16, 3),
            )

        # Engagement head: predicts P(engaged) from GRU hidden state.
        # Gates all behavioral outputs: p_x_gated = p_x_raw * p_engaged.
        if engagement_head:
            self.engagement_proj = nn.Linear(gru_output_size, 1)

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        hidden: Optional[torch.Tensor] = None,
        h0_features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input features (batch_size, seq_len, input_size)
            lengths: Sequence lengths for packed sequences (batch_size,)
            hidden: Initial hidden state (overrides h0_features if provided)
            h0_features: Session-level features for h₀ MLP (batch_size, h0_input_size).
                         Used to compute initial hidden state. Ignored if hidden is provided.

        Returns:
            Tuple of:
                - probs: Predicted probabilities (batch_size, seq_len, 3)
                         [:, :, 0] = p_spont
                         [:, :, 1] = p_go
                         [:, :, 2] = p_nogo
                - hidden: Final hidden state
        """
        batch_size, seq_len, _ = x.shape

        # Compute initial hidden state
        if hidden is None:
            if h0_features is not None and self.h0_input_size > 0:
                hidden = self.compute_h0(h0_features)
            else:
                hidden = self.init_hidden(batch_size, x.device)

        # project input
        x = self.input_proj(x)
        x = F.relu(x)

        # handle variable length sequences
        if lengths is not None:
            # pack sequence
            x = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )

        # GRU forward
        gru_out, hidden = self.gru(x, hidden)

        # unpack if necessary
        if lengths is not None:
            gru_out, _ = nn.utils.rnn.pad_packed_sequence(
                gru_out, batch_first=True, total_length=seq_len
            )

        # project to probabilities
        logits = self.output_proj(gru_out)

        # Add session-level logit bias (direct path from session features to outputs)
        if h0_features is not None and self.h0_input_size > 0 and hasattr(self, 'session_bias'):
            # session_bias: (batch, 3) -> expand to (batch, seq_len, 3)
            bias = self.session_bias(h0_features)  # (batch, 3)
            logits = logits + bias.unsqueeze(1)  # broadcast across seq_len

        if self.use_engagement_head:
            # Compute P(engaged) from GRU hidden state
            eng_logit = self.engagement_proj(gru_out)  # (B, T, 1)
            p_engaged = torch.sigmoid(eng_logit.squeeze(-1))  # (B, T)

            # Raw behavioral probabilities
            probs_raw = torch.sigmoid(logits)  # (B, T, 3)

            # Gate by engagement: disengaged → all outputs → 0
            probs_gated = probs_raw * p_engaged.unsqueeze(-1)  # (B, T, 3)

            # Pack p_engaged as 4th channel for loss computation
            probs = torch.cat(
                [probs_gated, p_engaged.unsqueeze(-1)], dim=-1
            )  # (B, T, 4)
        else:
            probs = torch.sigmoid(logits)

        return probs, hidden

    def compute_h0(self, h0_features: torch.Tensor) -> torch.Tensor:
        """
        Compute initial hidden state from session-level features via h₀ MLP.

        Args:
            h0_features: Session-level features (batch_size, h0_input_size)

        Returns:
            Initial hidden state (num_layers * num_directions, batch_size, hidden_size)
        """
        batch_size = h0_features.shape[0]
        h0_flat = self.h0_mlp(h0_features)  # (batch, num_layers * num_dirs * hidden)
        h0 = h0_flat.view(batch_size, self.num_layers * self.num_directions, self.hidden_size)
        h0 = h0.permute(1, 0, 2).contiguous()  # (num_layers * num_dirs, batch, hidden)
        return h0

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """
        Initialize hidden state to zeros (fallback when no h0_features).

        Args:
            batch_size: Batch size
            device: Device to create tensor on

        Returns:
            Initial hidden state
        """
        return torch.zeros(
            self.num_layers * self.num_directions,
            batch_size,
            self.hidden_size,
            device=device,
        )


class GatedLickingLoss(nn.Module):
    """
    Gated loss function for licking behavior prediction.

    The loss correctly handles the two-stage gated process:
    1. First stage: spontaneous lick (Bernoulli with p_spont)
    2. Second stage: response lick (only if no spont, Bernoulli with p_go or p_nogo)

    When spont=1, only the spont Bernoulli term applies (response is undefined).
    When spont=0, both spont=0 and response terms apply.
    """

    def __init__(self, reduction: str = "mean", eps: float = 1e-7,
                 engagement_weight: float = 1.0):
        """
        Initialize the loss.

        Args:
            reduction: Reduction method ('mean', 'sum', 'none')
            eps: Small constant for numerical stability
            engagement_weight: Weight for engagement BCE loss (only used when
                             probs has 4 channels and engaged labels are provided)
        """
        super().__init__()
        self.reduction = reduction
        self.eps = eps
        self.engagement_weight = engagement_weight

    def forward(
        self,
        probs: torch.Tensor,
        spont: torch.Tensor,
        response: torch.Tensor,
        stimulus: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        engaged: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute gated negative log-likelihood loss.

        Args:
            probs: Predicted probabilities (batch, seq_len, 3 or 4)
                   [:, :, 0] = p_spont (gated if engagement head active)
                   [:, :, 1] = p_go (gated if engagement head active)
                   [:, :, 2] = p_nogo (gated if engagement head active)
                   [:, :, 3] = p_engaged (only if engagement head active)
            spont: Spontaneous lick labels (batch, seq_len), 0 or 1
            response: Response lick labels (batch, seq_len), 0, 1, or -1 (undefined)
            stimulus: Stimulus type (batch, seq_len), 0=go, 1=nogo, -1=spont
            mask: Valid trial mask (batch, seq_len), True for valid trials
            engaged: Engagement labels (batch, seq_len), 1=engaged, 0=disengaged.
                     Only used when probs has 4 channels.

        Returns:
            Loss value
        """
        batch_size, seq_len, n_channels = probs.shape

        # Extract engagement prediction if present
        p_engaged_pred = None
        if n_channels == 4:
            p_engaged_pred = probs[:, :, 3]
            probs = probs[:, :, :3]

        # extract probabilities
        p_spont = probs[:, :, 0].clamp(self.eps, 1 - self.eps)
        p_go = probs[:, :, 1].clamp(self.eps, 1 - self.eps)
        p_nogo = probs[:, :, 2].clamp(self.eps, 1 - self.eps)

        # compute spontaneous lick NLL (applies to all trials)
        # -[spont * log(p_spont) + (1-spont) * log(1-p_spont)]
        nll_spont = -(
            spont * torch.log(p_spont) +
            (1 - spont) * torch.log(1 - p_spont)
        )

        # compute response NLL (only applies when spont=0)
        # create masks for go and nogo trials
        is_go = (stimulus == 0).float()
        is_nogo = (stimulus == 1).float()
        not_spont = (spont == 0).float()

        # response probability based on stimulus type
        # p_response = p_go if go, p_nogo if nogo
        p_response = is_go * p_go + is_nogo * p_nogo

        # response NLL
        # -[response * log(p_response) + (1-response) * log(1-p_response)]
        response_safe = response.clamp(0, 1)  # treat -1 as 0 (will be masked out)
        nll_response = -(
            response_safe * torch.log(p_response.clamp(self.eps, 1 - self.eps)) +
            (1 - response_safe) * torch.log((1 - p_response).clamp(self.eps, 1 - self.eps))
        )

        # mask response NLL for spontaneous trials
        nll_response = nll_response * not_spont

        # total NLL
        nll = nll_spont + nll_response

        # Engagement BCE loss
        if p_engaged_pred is not None and engaged is not None:
            p_eng = p_engaged_pred.clamp(self.eps, 1 - self.eps)
            nll_engaged = -(
                engaged * torch.log(p_eng) +
                (1 - engaged) * torch.log(1 - p_eng)
            )
            nll = nll + self.engagement_weight * nll_engaged

        # apply mask for padded trials
        if mask is not None:
            nll = nll * mask.float()
            valid_count = mask.sum()
        else:
            valid_count = batch_size * seq_len

        # reduction
        if self.reduction == "mean":
            return nll.sum() / valid_count.clamp(min=1)
        elif self.reduction == "sum":
            return nll.sum()
        else:  # none
            return nll

    def compute_trial_nll(
        self,
        probs: torch.Tensor,
        spont: torch.Tensor,
        response: torch.Tensor,
        stimulus: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute per-trial NLL (useful for evaluation).

        Args:
            probs: Predicted probabilities (batch, seq_len, 3)
            spont: Spontaneous lick labels (batch, seq_len)
            response: Response lick labels (batch, seq_len)
            stimulus: Stimulus type (batch, seq_len)

        Returns:
            Per-trial NLL (batch, seq_len)
        """
        return self.forward(probs, spont, response, stimulus, mask=None)


def create_dataset_tensors(
    features: np.ndarray,
    spont: np.ndarray,
    response: np.ndarray,
    stimulus: np.ndarray,
    h0_features: Optional[np.ndarray] = None,
    engaged: Optional[np.ndarray] = None,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, torch.Tensor]:
    """
    Create PyTorch tensors from numpy arrays.

    Args:
        features: Feature array (seq_len, n_features)
        spont: Spontaneous labels (seq_len,)
        response: Response labels (seq_len,)
        stimulus: Stimulus type (seq_len,)
        h0_features: Session-level features for h₀ MLP (h0_input_size,)
        engaged: Engagement labels (seq_len,), 1=engaged, 0=disengaged
        device: Device to create tensors on

    Returns:
        Dictionary of tensors
    """
    result = {
        "features": torch.tensor(features, dtype=torch.float32, device=device),
        "spont": torch.tensor(spont, dtype=torch.float32, device=device),
        "response": torch.tensor(response, dtype=torch.float32, device=device),
        "stimulus": torch.tensor(stimulus, dtype=torch.float32, device=device),
    }
    if h0_features is not None:
        result["h0_features"] = torch.tensor(h0_features, dtype=torch.float32, device=device)
    if engaged is not None:
        result["engaged"] = torch.tensor(engaged, dtype=torch.float32, device=device)
    return result


def pad_sequences(
    sequences: List[Dict[str, torch.Tensor]],
    pad_value: float = 0.0,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """
    Pad a batch of sequences to the same length.

    Args:
        sequences: List of sequence dictionaries
        pad_value: Value to use for padding

    Returns:
        Tuple of (padded tensors dict, lengths tensor)
    """
    batch_size = len(sequences)
    max_len = max(seq["features"].shape[0] for seq in sequences)

    # determine dimensions
    n_features = sequences[0]["features"].shape[1]
    device = sequences[0]["features"].device

    # create padded tensors
    features = torch.full((batch_size, max_len, n_features), pad_value, device=device)
    spont = torch.zeros(batch_size, max_len, device=device)
    response = torch.full((batch_size, max_len), -1.0, device=device)  # -1 for undefined
    stimulus = torch.full((batch_size, max_len), -1.0, device=device)
    mask = torch.zeros(batch_size, max_len, dtype=torch.bool, device=device)

    lengths = torch.zeros(batch_size, dtype=torch.long)

    # Check if h0_features and engaged are present
    has_h0 = "h0_features" in sequences[0]
    has_engaged = "engaged" in sequences[0]

    # Create engaged tensor if needed (default 0 = disengaged for padding)
    if has_engaged:
        engaged_tensor = torch.zeros(batch_size, max_len, device=device)

    for i, seq in enumerate(sequences):
        seq_len = seq["features"].shape[0]
        lengths[i] = seq_len

        features[i, :seq_len, :] = seq["features"]
        spont[i, :seq_len] = seq["spont"]
        response[i, :seq_len] = seq["response"]
        stimulus[i, :seq_len] = seq["stimulus"]
        mask[i, :seq_len] = True
        if has_engaged:
            engaged_tensor[i, :seq_len] = seq["engaged"]

    result = {
        "features": features,
        "spont": spont,
        "response": response,
        "stimulus": stimulus,
        "mask": mask,
    }

    # Stack h0_features if present
    if has_h0:
        h0_list = [seq["h0_features"] for seq in sequences]
        result["h0_features"] = torch.stack(h0_list, dim=0)

    if has_engaged:
        result["engaged"] = engaged_tensor

    return result, lengths


class LickingDataset(torch.utils.data.Dataset):
    """PyTorch dataset for licking behavior data."""

    def __init__(
        self,
        sessions: List[Dict],
        device: torch.device = torch.device("cpu"),
    ):
        """
        Initialize the dataset.

        Args:
            sessions: List of session dictionaries with features and labels
            device: Device to create tensors on
        """
        self.sessions = sessions
        self.device = device

    def __len__(self) -> int:
        return len(self.sessions)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        session = self.sessions[idx]
        return create_dataset_tensors(
            features=session["features"],
            spont=session["spont"],
            response=session["response"],
            stimulus=session["stimulus"],
            h0_features=session.get("h0_features"),
            engaged=session.get("engaged"),
            device=self.device,
        )


def collate_sessions(
    batch: List[Dict[str, torch.Tensor]],
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """
    Collate function for DataLoader.

    Args:
        batch: List of session tensors

    Returns:
        Tuple of (padded batch dict, lengths)
    """
    return pad_sequences(batch)
