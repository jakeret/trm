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


def prediction_loss(y_hat, y_true):
    """
    Softmax cross-entropy loss for prediction accuracy

    Args:
        y_hat: [B, L, vocab_size] logits from output head
        y_true: [B, L] target tokens (ground truth)

    Returns:
        Scalar loss value

    Implementation:
        - Reshapes logits to [B*L, vocab_size] and targets to [B*L]
        - Computes cross-entropy loss across all positions
    """
    B, L, V = y_hat.shape
    return F.cross_entropy(y_hat.view(B * L, V), y_true.view(B * L).long())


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
    loss = prediction_loss(y_hat, y_true)
    loss += halting_loss(q_hat, y_hat, y_true)
    return loss
