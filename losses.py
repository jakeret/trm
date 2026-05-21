"""
Loss functions for TRM training.

Implements the loss functions specified in Algorithm 3 (Figure 3, Page 5)
of the paper "Less is More: Recursive Reasoning with Tiny Networks".
"""

import torch
import torch.nn.functional as F


# Standard PyTorch constant for ignoring labels in loss computation
# Used for padding tokens where we don't want to compute loss
IGNORE_LABEL_ID = -100


def s(x: torch.Tensor, epsilon: float = 1e-30) -> torch.Tensor:
    """
    Stable transformation function for stable-max loss.

    Replaces exp(x) in standard softmax with a piecewise linear transformation
    that provides better numerical stability.

    Args:
        x: Input tensor (logits)
        epsilon: Small constant to prevent division by zero

    Returns:
        Transformed tensor where:
        - Negative values mapped to (0, 1) via 1/(1-x)
        - Non-negative values mapped to [1, ∞) via x+1

    Reference:
        Prieto et al., 2025: "Grokking at the edge of numerical stability"
        Used in TRM paper (page 11) for improved training stability

    Implementation note:
        Using ``torch.where(cond, a(x), b(x))`` with both branches as
        expressions of ``x`` is a known autograd footgun: PyTorch evaluates
        the gradient of BOTH branches, and a divide-by-zero / overflow in
        the unselected branch still produces NaN/Inf gradients that flow
        through the chosen path. Here, the negative branch ``1/(1-x+eps)``
        has gradient ``1/(1-x+eps)**2``, which is enormous when ``x`` is
        non-negative and close to 1, producing NaN gradients on MPS even
        though that branch is masked out in the forward.

        We sanitise ``x`` per-branch BEFORE applying it to each formula so
        each formula sees only inputs in its domain.
    """
    # Negative branch: 1/(1 - x + eps), valid for x < 0.
    # Clamp the input feeding this branch to (-inf, 0] so the formula
    # (and its gradient) never blow up regardless of the true value of x.
    x_neg = torch.clamp(x, max=0.0)
    neg_branch = 1.0 / (1.0 - x_neg + epsilon)

    # Non-negative branch: x + 1, valid for x >= 0. Already linear, safe.
    pos_branch = x + 1.0

    return torch.where(x < 0, neg_branch, pos_branch)


def log_stablemax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Compute log probabilities using stable-max transformation.

    Analogous to log_softmax but uses s(x) instead of exp(x).

    Args:
        x: Input logits tensor
        dim: Dimension along which to compute stable-max

    Returns:
        Log probabilities: log(s(x) / sum(s(x)))
    """
    s_x = s(x)
    return torch.log(s_x / torch.sum(s_x, dim=dim, keepdim=True))


def stablemax_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Stable-max cross-entropy loss.

    Computes cross-entropy loss using stable-max probabilities instead of
    standard softmax. Provides better numerical stability during training.

    Args:
        logits: [N, C] unnormalized logits (C = number of classes)
        labels: [N] target class indices
        ignore_index: Label value to ignore in loss computation
        valid_mask: [N] optional boolean mask for valid positions (if None, computed from ignore_index)

    Returns:
        [N] per-sample cross-entropy losses

    Reference:
        Prieto et al., 2025: "Grokking at the edge of numerical stability"
        Specified in TRM paper (page 11): "stable-max loss for improved stability"
    """
    logprobs = log_stablemax(logits, dim=-1)

    # Mask invalid labels
    if valid_mask is None:
        valid_mask = labels != IGNORE_LABEL_ID
    transformed_labels = torch.where(valid_mask, labels, 0)

    # Gather log probabilities for target classes
    prediction_logprobs = torch.gather(
        logprobs,
        index=transformed_labels.to(torch.long).unsqueeze(-1),
        dim=-1
    ).squeeze(-1)

    # Return negative log likelihood (only for valid labels)
    return -torch.where(valid_mask, prediction_logprobs, 0.0)


def prediction_loss(y_hat: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """
    Stable-max cross-entropy loss for prediction accuracy with per-sample normalization

    Args:
        y_hat: [B, L, vocab_size] logits from output head
        y_true: [B, L] target tokens (ground truth)

    Returns:
        Scalar loss value (summed across batch)

    Implementation:
        - Computes mask for valid (non-padding) positions
        - Normalizes loss by valid token count per sample
        - Returns sum across batch (matches reference implementation)
        - Pattern: (loss / loss_divisor).sum() from reference line 87
    """
    B, L, V = y_hat.shape

    # Compute mask for valid positions (non-padding tokens)
    mask = (y_true != IGNORE_LABEL_ID)
    loss_counts = mask.sum(-1)  # [B] - count of valid tokens per sample
    loss_divisor = loss_counts.clamp_min(1).unsqueeze(-1)  # [B, 1] - avoid division by zero

    # Compute per-position losses [B, L]
    per_position_losses = stablemax_cross_entropy(
        y_hat.view(B * L, V),
        y_true.view(B * L).long(),
        valid_mask=mask.view(B * L)
    ).view(B, L)

    # Normalize by valid token count per sample, then sum across batch
    return (per_position_losses / loss_divisor).sum()

# def prediction_loss(y_hat, y_true):
#     """
#     Softmax cross-entropy loss for prediction accuracy
#
#     Args:
#         y_hat: [B, L, vocab_size] logits from output head
#         y_true: [B, L] target tokens (ground truth)
#
#     Returns:
#         Scalar loss value
#
#     Implementation:
#         - Reshapes logits to [B*L, vocab_size] and targets to [B*L]
#         - Computes cross-entropy loss across all positions
#     """
#     B, L, V = y_hat.shape
#     return F.cross_entropy(y_hat.view(B * L, V), y_true.view(B * L).long())


def halting_loss(q_hat: torch.Tensor, y_hat: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """
    Binary cross-entropy for halting prediction (ACT mechanism)

    Predicts whether the model should halt based on correctness of prediction.
    Target is 1 if all predicted tokens match ground truth, 0 otherwise.

    Args:
        q_hat: [B, 1] halting logit from Q head
        y_hat: [B, L, vocab_size] prediction logits
        y_true: [B, L] ground truth tokens

    Returns:
        Scalar loss value (summed across batch)

    Implementation:
        - Computes argmax prediction from logits
        - Masks padding tokens (IGNORE_LABEL_ID) to only check valid positions
        - Checks if count of correct predictions equals count of valid tokens
        - Uses binary cross-entropy with logits and reduction="sum"
        - Matches reference implementation lines 70-71, 88
    """
    # Get predicted tokens via argmax
    pred = y_hat.argmax(dim=-1)  # [B, L]

    # Compute mask for valid (non-padding) positions
    mask = (y_true != IGNORE_LABEL_ID)  # [B, L]
    loss_counts = mask.sum(-1)  # [B] - count of valid tokens per sample

    # Check correctness only on valid positions
    is_correct = mask & (pred == y_true)  # [B, L]

    # Sequence is correct if ALL valid positions are correct
    # i.e., sum of correct predictions == count of valid tokens
    seq_is_correct = (is_correct.sum(-1) == loss_counts).float()  # [B]

    # Binary cross-entropy between halting logit and correctness (sum reduction)
    return F.binary_cross_entropy_with_logits(q_hat.squeeze(-1), seq_is_correct, reduction="sum")


def compute_loss(y_hat: torch.Tensor, y_true: torch.Tensor, q_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Combined loss function (Algorithm 3 from paper)

    Total loss = prediction_loss + 0.5 * halting_loss

    Args:
        y_hat: [B, L, vocab_size] prediction logits from output head
        y_true: [B, L] ground truth tokens
        q_hat: [B, 1] halting logit from Q head

    Returns:
        Tuple of (total_loss, prediction_loss, halting_loss) - all scalar tensors

    Implementation:
        - Computes prediction loss (stable-max cross-entropy with sum reduction)
        - Computes halting loss (binary cross-entropy with sum reduction)
        - Weights halting loss by 0.5 (matches reference line 102)
        - Returns weighted sum and individual components
    """
    ploss = prediction_loss(y_hat, y_true)
    hloss = halting_loss(q_hat, y_hat, y_true)
    loss = ploss + 0.5 * hloss
    # print(f'Prediction loss: {ploss:.4f}, Halting loss: {hloss:.4f}, Total loss: {loss.item():.4f}')
    return loss, ploss, hloss
