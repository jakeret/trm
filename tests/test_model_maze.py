"""
Tests for the Maze-configured TRM model (TRM-Attention variant).

Scope per `.sdd/maze-hard-model/prd.md` "Testing Decisions":
- Exercise the external behavior of the new attention codepath through
  the full `TRM` forward pass (shapes, finite gradients, state-reuse).
- Provide a regression-guard test that the default-args `TRM()`
  (Sudoku) constructor still works after parameterization.

The deep modules `RotaryEmbedding` and `Attention` are tested only
transitively through `TRM`, matching the PRD's minimal-coverage choice.
"""

import pytest
import torch

from model import TRM, Attention, MLPMixer
from losses import compute_loss


# ---------------------------------------------------------------------------
# Maze-configured TRM tests
# ---------------------------------------------------------------------------


class TestTRMMaze:
    """Tests for `TRM` constructed in Maze (TRM-Attention) configuration."""

    @staticmethod
    def _maze_model() -> TRM:
        return TRM(
            vocab_size=6,
            context_length=900,
            block_type="attention",
            n=6,
            T=3,
        )

    def test_construct_and_forward_shapes(self):
        """Maze TRM constructs and forward returns correctly-shaped outputs."""
        model = self._maze_model()

        batch_size = 2
        x_input = torch.randint(0, 6, (batch_size, 900))

        (y, z), y_hat, q_hat = model(x_input)

        # State tensors include the prepended summary token (901 = 1 + 900).
        assert y.shape == (batch_size, 901, 512), f"y shape: {y.shape}"
        assert z.shape == (batch_size, 901, 512), f"z shape: {z.shape}"

        # Predictions cover only the 900 maze positions; vocab_size=6.
        assert y_hat.shape == (batch_size, 900, 6), f"y_hat shape: {y_hat.shape}"
        assert q_hat.shape == (batch_size, 1), f"q_hat shape: {q_hat.shape}"

    def test_backward_finite_gradients(self):
        """Backward through the attention path yields finite grads everywhere."""
        model = self._maze_model()

        batch_size = 2
        x_input = torch.randint(0, 6, (batch_size, 900))
        # Labels in [0, vocab_size-1]; compute_loss expects token ids.
        labels = torch.randint(0, 6, (batch_size, 900))

        (_, _), y_hat, q_hat = model(x_input)

        total_loss, _ploss, _hloss = compute_loss(y_hat, labels, q_hat)
        assert torch.isfinite(total_loss), f"loss is not finite: {total_loss}"

        total_loss.backward()

        # Every trainable parameter must receive a finite gradient.
        no_grad_params = []
        bad_grad_params = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None:
                no_grad_params.append(name)
                continue
            if not torch.isfinite(p.grad).all():
                bad_grad_params.append(name)

        assert not no_grad_params, f"params without grad: {no_grad_params}"
        assert not bad_grad_params, f"params with non-finite grad: {bad_grad_params}"

    def test_state_reuse_across_supervision_steps(self):
        """Passing y, z back into forward (deep-supervision contract) works."""
        model = self._maze_model()

        batch_size = 2
        x_input = torch.randint(0, 6, (batch_size, 900))

        # First step: initialize fresh states from learnable parameters.
        (y, z), y_hat_1, q_hat_1 = model(x_input)

        # Returned y/z must be detached (state-reuse contract).
        assert not y.requires_grad
        assert not z.requires_grad

        # Second step: reuse the detached states from the previous step.
        (y2, z2), y_hat_2, q_hat_2 = model(x_input, y=y, z=z)

        assert y2.shape == y.shape
        assert z2.shape == z.shape
        assert y_hat_2.shape == (batch_size, 900, 6)
        assert q_hat_2.shape == (batch_size, 1)

    def test_mixer_slot_is_attention(self):
        """Maze TRM puts an `Attention` instance in the token-mixing slot."""
        model = self._maze_model()
        assert isinstance(model.network.layers[0]["mixer"], Attention)
        assert isinstance(model.network.layers[1]["mixer"], Attention)

    def test_parameter_count_within_paper_range(self):
        """Total parameter count is within +/-20% of the paper's 7M target."""
        model = self._maze_model()
        total = sum(p.numel() for p in model.parameters())
        lower = int(7_000_000 * 0.8)
        upper = int(7_000_000 * 1.2)
        assert lower <= total <= upper, (
            f"param count {total} not within [{lower}, {upper}] (7M +/-20%)"
        )

    def test_no_bias_and_no_dropout_in_attention(self):
        """`Attention` honors the paper's no-bias, no-dropout constraints."""
        attn = Attention(seq_len=901)

        # No bias on any of the linear projections.
        assert attn.qkv_proj.bias is None, "qkv_proj must not have bias"
        assert attn.o_proj.bias is None, "o_proj must not have bias"

        # No Dropout module anywhere in the attention submodule tree.
        for module in attn.modules():
            assert not isinstance(module, torch.nn.Dropout), (
                f"Attention must not contain Dropout (found {module})"
            )


# ---------------------------------------------------------------------------
# Sudoku-default regression guard
# ---------------------------------------------------------------------------


class TestTRMSudokuDefault:
    """Regression guard: the default-args `TRM()` (Sudoku) still works."""

    def test_default_mixer_is_mlpmixer(self):
        """Default `TRM()` keeps `MLPMixer` in the token-mixing slot."""
        model = TRM()
        assert isinstance(model.network.layers[0]["mixer"], MLPMixer)
        assert isinstance(model.network.layers[1]["mixer"], MLPMixer)

    def test_default_forward_shapes_unchanged(self):
        """Default `TRM()` forward still returns Sudoku-shaped outputs."""
        model = TRM()

        batch_size = 2
        x_input = torch.randint(0, 10, (batch_size, 81))

        (y, z), y_hat, q_hat = model(x_input)

        assert y.shape == (batch_size, 82, 512)
        assert z.shape == (batch_size, 82, 512)
        assert y_hat.shape == (batch_size, 81, 11)
        assert q_hat.shape == (batch_size, 1)
