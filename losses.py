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


def s(x, epsilon=1e-30):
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
    """
    return torch.where(
        x < 0,
        1 / (1 - x + epsilon),
        x + 1
    )


def log_stablemax(x, dim=-1):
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


def stablemax_cross_entropy(logits, labels, ignore_index=-100):
    """
    Stable-max cross-entropy loss.

    Computes cross-entropy loss using stable-max probabilities instead of
    standard softmax. Provides better numerical stability during training.

    Args:
        logits: [N, C] unnormalized logits (C = number of classes)
        labels: [N] target class indices
        ignore_index: Label value to ignore in loss computation

    Returns:
        [N] per-sample cross-entropy losses

    Reference:
        Prieto et al., 2025: "Grokking at the edge of numerical stability"
        Specified in TRM paper (page 11): "stable-max loss for improved stability"
    """
    logprobs = log_stablemax(logits, dim=-1)

    # Mask invalid labels
    valid_mask = labels != ignore_index
    transformed_labels = torch.where(valid_mask, labels, 0)

    # Gather log probabilities for target classes
    prediction_logprobs = torch.gather(
        logprobs,
        index=transformed_labels.to(torch.long).unsqueeze(-1),
        dim=-1
    ).squeeze(-1)

    # Return negative log likelihood (only for valid labels)
    return -torch.where(valid_mask, prediction_logprobs, 0.0)


def prediction_loss(y_hat, y_true):
    """
    Stable-max cross-entropy loss for prediction accuracy

    Args:
        y_hat: [B, L, vocab_size] logits from output head
        y_true: [B, L] target tokens (ground truth)

    Returns:
        Scalar loss value

    Implementation:
        - Reshapes logits to [B*L, vocab_size] and targets to [B*L]
        - Computes stable-max cross-entropy loss across all positions
        - Uses stable-max instead of standard softmax for numerical stability
        - Returns mean loss over batch (same reduction as F.cross_entropy default)
    """
    B, L, V = y_hat.shape
    per_sample_losses = stablemax_cross_entropy(
        y_hat.view(B * L, V),
        y_true.view(B * L).long()
    )
    return per_sample_losses.mean()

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


def halting_loss(q_hat, y_hat, y_true):
    """
    Binary cross-entropy for halting prediction (ACT mechanism)

    Predicts whether the model should halt based on correctness of prediction.
    Target is 1 if all predicted tokens match ground truth, 0 otherwise.

    Args:
        q_hat: [B, 1] halting logit from Q head
        y_hat: [B, L, vocab_size] prediction logits
        y_true: [B, L] ground truth tokens

    Returns:
        Scalar loss value

    Implementation:
        - Computes argmax prediction from logits
        - Checks if all tokens in sequence match ground truth
        - Uses binary cross-entropy with logits (no sigmoid needed)
    """
    # Get predicted tokens via argmax
    pred = y_hat.argmax(dim=-1)  # [B, L]

    # Check if prediction matches truth for all positions in each sample
    # Target is 1.0 if all tokens correct, 0.0 otherwise
    target = (pred == y_true).all(dim=-1).float()  # [B]

    # Binary cross-entropy between halting logit and correctness
    return F.binary_cross_entropy_with_logits(q_hat.squeeze(-1), target)


def compute_loss(y_hat, y_true, q_hat):
    """
    Combined loss function (Algorithm 3 from paper)

    Total loss = prediction_loss + halting_loss

    Args:
        y_hat: [B, L, vocab_size] prediction logits from output head
        y_true: [B, L] ground truth tokens
        q_hat: [B, 1] halting logit from Q head

    Returns:
        Scalar loss value (sum of both losses)

    Implementation:
        - Computes prediction loss (cross-entropy)
        - Computes halting loss (binary cross-entropy)
        - Returns their sum
    """
    ploss = prediction_loss(y_hat, y_true)
    hloss = halting_loss(q_hat, y_hat, y_true)
    loss = ploss + hloss
    print(f'Prediction loss: {ploss:.4f}, Halting loss: {hloss:.4f}, loss: {loss.item():.4f}')
    return loss
