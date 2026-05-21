"""
Test suite for Phase 4: TRM Model Implementation

Tests the complete TRM model including:
- Model instantiation
- Forward pass
- Output shapes
- Gradient flow control
- Parameter count
- Deep recursion behavior

All tests follow the paper specifications (arXiv:2510.04871v1).
"""

import pytest
import torch
from model import TRM


class TestTRM:
    """Tests for TRM forward pass."""

    def test_forward_output_shapes(self):
        """Test forward pass output shapes."""
        model = TRM()

        # Create sample input [batch, seq_len] with token indices
        batch_size = 8
        seq_len = 81
        x_input = torch.randint(0, 10, (batch_size, seq_len))

        # Forward pass
        (y, z), y_hat, q_hat = model(x_input)

        # Check output shapes (states include summary token: 82 = 1 + 81)
        assert y.shape == (batch_size, 82, 512), f"y shape should be [8, 82, 512], got {y.shape}"
        assert z.shape == (batch_size, 82, 512), f"z shape should be [8, 82, 512], got {z.shape}"
        # Output predictions are only for Sudoku tokens (summary token excluded)
        assert y_hat.shape == (batch_size, seq_len, 11), f"y_hat shape should be [8, 81, 11], got {y_hat.shape}"
        assert q_hat.shape == (batch_size, 1), f"q_hat shape should be [8, 1], got {q_hat.shape}"


    """Tests for gradient flow through the model."""

    def test_states_detached(self):
        """Test that output states are detached (no gradients)."""
        model = TRM()
        x_input = torch.randint(0, 10, (4, 81))

        (y, z), y_hat, q_hat = model(x_input)

        # Check that states are detached (no gradients)
        assert not y.requires_grad, "y should be detached (no gradients)"
        assert not z.requires_grad, "z should be detached (no gradients)"

        # Check that predictions have gradients
        assert y_hat.requires_grad, "y_hat should require gradients"
        assert q_hat.requires_grad, "q_hat should require gradients"


    """Tests for latent_recursion method."""

    def test_latent_recursion_shapes(self):
        """Test latent recursion output shapes."""
        model = TRM()

        # Create sample inputs (include summary token: 82 = 1 + 81)
        batch_size = 4
        x = torch.randn(batch_size, 82, 512)
        y = torch.randn(batch_size, 82, 512)
        z = torch.randn(batch_size, 82, 512)

        # Call latent_recursion
        y_new, z_new = model.latent_recursion(x, y, z)

        # Check output shapes
        assert y_new.shape == (batch_size, 82, 512), f"y_new shape should be [4, 82, 512], got {y_new.shape}"
        assert z_new.shape == (batch_size, 82, 512), f"z_new shape should be [4, 82, 512], got {z_new.shape}"

    def test_latent_recursion_updates_states(self):
        """Test that latent recursion updates states."""
        model = TRM()

        # Create sample inputs (include summary token: 82 = 1 + 81)
        batch_size = 4
        x = torch.randn(batch_size, 82, 512)
        y = torch.randn(batch_size, 82, 512)
        z = torch.randn(batch_size, 82, 512)

        # Call latent_recursion
        y_new, z_new = model.latent_recursion(x, y, z)

        # Check that outputs are different from inputs (network applied)
        assert not torch.allclose(y_new, y, atol=1e-6), "y should be updated"
        assert not torch.allclose(z_new, z, atol=1e-6), "z should be updated"


    """Tests for deep_recursion method."""

    def test_deep_recursion_shapes(self):
        """Test deep recursion output shapes."""
        model = TRM()

        # Create sample inputs (include summary token: 82 = 1 + 81)
        batch_size = 4
        x = torch.randn(batch_size, 82, 512)
        y = torch.randn(batch_size, 82, 512)
        z = torch.randn(batch_size, 82, 512)

        # Call deep_recursion
        (y_final, z_final), y_hat, q_hat = model.deep_recursion(x, y, z)

        # Check output shapes (states include summary token, outputs don't)
        assert y_final.shape == (batch_size, 82, 512), f"y_final shape incorrect: {y_final.shape}"
        assert z_final.shape == (batch_size, 82, 512), f"z_final shape incorrect: {z_final.shape}"
        assert y_hat.shape == (batch_size, 81, 11), f"y_hat shape incorrect: {y_hat.shape}"
        assert q_hat.shape == (batch_size, 1), f"q_hat shape incorrect: {q_hat.shape}"

    def test_deep_recursion_detaches_states(self):
        """Test that deep recursion detaches states."""
        model = TRM()

        # Create sample inputs (include summary token: 82 = 1 + 81)
        batch_size = 4
        x = torch.randn(batch_size, 82, 512)
        y = torch.randn(batch_size, 82, 512)
        z = torch.randn(batch_size, 82, 512)

        # Call deep_recursion
        (y_final, z_final), y_hat, q_hat = model.deep_recursion(x, y, z)

        # Check that states are detached
        assert not y_final.requires_grad, "y_final should be detached"
        assert not z_final.requires_grad, "z_final should be detached"

        # Check that predictions require gradients
        assert y_hat.requires_grad, "y_hat should require gradients"
        assert q_hat.requires_grad, "q_hat should require gradients"
