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


class TestTRMInstantiation:
    """Tests for TRM model instantiation."""

    def test_trm_instantiation(self):
        """Test that TRM model can be instantiated with correct parameters."""
        model = TRM()

        # Check hardcoded hyperparameters
        assert model.hidden_size == 512, "Hidden size should be 512"
        assert model.n == 6, "Latent recursions should be 6"
        assert model.T == 3, "Deep recursion cycles should be 3"
        assert model.context_length == 81, "Context length should be 81"
        assert model.vocab_size == 11, "Vocab size should be 11"

    def test_components_exist(self):
        """Test that all required components exist."""
        model = TRM()

        # Check components exist
        assert hasattr(model, 'input_embedding'), "Should have input_embedding"
        assert hasattr(model, 'network'), "Should have network"
        assert hasattr(model, 'output_head'), "Should have output_head"
        assert hasattr(model, 'q_head'), "Should have q_head"

    def test_learnable_states(self):
        """Test that fixed initial states are correctly initialized."""
        model = TRM()

        # Check fixed initial states (buffers, not parameters)
        # Position-agnostic initialization: single 1D vector broadcast to all positions
        assert hasattr(model, 'y_init'), "Should have y_init buffer"
        assert hasattr(model, 'z_init'), "Should have z_init buffer"
        assert model.y_init.shape == (512,), f"y_init shape should be [512], got {model.y_init.shape}"
        assert model.z_init.shape == (512,), f"z_init shape should be [512], got {model.z_init.shape}"

        # Verify they are buffers (not learnable parameters)
        param_names = [name for name, _ in model.named_parameters()]
        assert 'y_init' not in param_names, "y_init should be a buffer, not a parameter"
        assert 'z_init' not in param_names, "z_init should be a buffer, not a parameter"


class TestTRMForward:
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

    def test_forward_with_different_batch_sizes(self):
        """Test forward pass works with different batch sizes."""
        model = TRM()

        for batch_size in [1, 4, 16]:
            x_input = torch.randint(0, 11, (batch_size, 81))
            (y, z), y_hat, q_hat = model(x_input)

            # States include summary token (82 = 1 + 81)
            assert y.shape == (batch_size, 82, 512)
            assert z.shape == (batch_size, 82, 512)
            # Outputs are for Sudoku tokens only
            assert y_hat.shape == (batch_size, 81, 11)
            assert q_hat.shape == (batch_size, 1)


class TestGradientFlow:
    """Tests for gradient flow through the model."""

    def test_states_detached(self):
        """Test that output states are detached (no gradients)."""
        model = TRM()
        x_input = torch.randint(0, 10, (4, 81))

        (y, z), y_hat, q_hat = model(x_input)

        # Check that states are detached (no gradients)
        assert not y.requires_grad, "y should be detached (no gradients)"
        assert not z.requires_grad, "z should be detached (no gradients)"

    def test_predictions_require_grad(self):
        """Test that predictions require gradients."""
        model = TRM()
        x_input = torch.randint(0, 10, (4, 81))

        (y, z), y_hat, q_hat = model(x_input)

        # Check that predictions have gradients
        assert y_hat.requires_grad, "y_hat should require gradients"
        assert q_hat.requires_grad, "q_hat should require gradients"

    def test_backward_pass(self):
        """Test that backpropagation works correctly."""
        model = TRM()
        x_input = torch.randint(0, 10, (4, 81))

        (y, z), y_hat, q_hat = model(x_input)

        # Compute a simple loss and backprop to verify gradient flow
        loss = y_hat.mean() + q_hat.mean()
        loss.backward()

        # Check that model parameters have gradients
        params_with_grad = sum(1 for param in model.parameters() if param.grad is not None)
        assert params_with_grad > 0, "At least some parameters should have gradients"


class TestLatentRecursion:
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


class TestDeepRecursion:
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


class TestParameterCount:
    """Tests for model parameter count."""

    def test_parameter_count_in_range(self):
        """Test that model has approximately expected number of parameters."""
        model = TRM()

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Expected: ~5M parameters (Table 1, Page 11)
        # Allow some variation due to projection layers
        expected_params = 5_000_000
        tolerance = 3_000_000  # Allow +/- 3M variation

        assert abs(total_params - expected_params) <= tolerance, \
            f"Parameter count {total_params:,} differs significantly from expected ~{expected_params:,}"

        # All parameters should be trainable
        assert total_params == trainable_params, "All parameters should be trainable"

    def test_parameter_breakdown(self):
        """Test that all expected parameters exist."""
        model = TRM()

        param_names = [name for name, _ in model.named_parameters()]

        # Check that major components have parameters
        assert any('input_embedding' in name for name in param_names), "Should have input_embedding params"
        assert any('network' in name for name in param_names), "Should have network params"
        assert any('output_head' in name for name in param_names), "Should have output_head params"
        assert any('q_head' in name for name in param_names), "Should have q_head params"

        # y_init and z_init are now buffers (not parameters), so should NOT be in param list
        assert 'y_init' not in param_names, "y_init should be a buffer, not a parameter"
        assert 'z_init' not in param_names, "z_init should be a buffer, not a parameter"


class TestMultipleSupervisionSteps:
    """Tests for multiple supervision steps (as in training)."""

    def test_state_propagation(self):
        """Test that states propagate correctly across supervision steps."""
        model = TRM()

        # Create sample input
        batch_size = 4
        x_input = torch.randint(0, 10, (batch_size, 81))

        # First supervision step
        (y1, z1), y_hat1, q_hat1 = model(x_input)

        # Simulate using states for next step (manually call deep_recursion)
        x = model.input_embedding(x_input)
        (y2, z2), y_hat2, q_hat2 = model.deep_recursion(x, y1, z1)

        # Check that states propagate correctly
        assert y2.shape == y1.shape, "State y shape should be consistent"
        assert z2.shape == z1.shape, "State z shape should be consistent"

    def test_states_change_across_steps(self):
        """Test that states change after additional recursion."""
        model = TRM()

        # Create sample input
        batch_size = 4
        x_input = torch.randint(0, 10, (batch_size, 81))

        # First supervision step
        (y1, z1), y_hat1, q_hat1 = model(x_input)

        # Simulate using states for next step
        x = model.input_embedding(x_input)
        (y2, z2), y_hat2, q_hat2 = model.deep_recursion(x, y1, z1)

        # States should be different after another recursion
        assert not torch.allclose(y2, y1, atol=1e-6), "State y should change"
        assert not torch.allclose(z2, z1, atol=1e-6), "State z should change"


# Pytest markers for different test categories
class TestPhase4Integration:
    """Integration test for Phase 4 complete functionality."""

    @pytest.mark.integration
    def test_full_trm_pipeline(self):
        """Test complete TRM pipeline from input to output."""
        model = TRM()

        # Create sample input
        batch_size = 8
        x_input = torch.randint(0, 11, (batch_size, 81))

        # Forward pass
        (y, z), y_hat, q_hat = model(x_input)

        # Verify all outputs (states include summary token: 82 = 1 + 81)
        assert y.shape == (batch_size, 82, 512)
        assert z.shape == (batch_size, 82, 512)
        # Predictions are for Sudoku tokens only
        assert y_hat.shape == (batch_size, 81, 11)
        assert q_hat.shape == (batch_size, 1)

        # Verify gradient properties
        assert not y.requires_grad
        assert not z.requires_grad
        assert y_hat.requires_grad
        assert q_hat.requires_grad

        # Verify can backpropagate
        loss = y_hat.mean() + q_hat.mean()
        loss.backward()

        # Verify some parameters have gradients
        params_with_grad = sum(1 for param in model.parameters() if param.grad is not None)
        assert params_with_grad > 0
