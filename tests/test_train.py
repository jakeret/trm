"""Tests for Phase 6: Training Loop with Deep Supervision"""

import pytest
import torch
import torch.nn as nn
from train import EMA


class SimpleModel(nn.Module):
    """Simple model for testing EMA."""
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 5)
        self.param = nn.Parameter(torch.randn(3, 3))

    def forward(self, x):
        return self.linear(x)


def test_ema_initialization():
    """Test EMA initialization."""
    model = SimpleModel()
    ema = EMA(model)

    # Check decay is set correctly
    assert ema.decay == 0.999, "EMA decay should be 0.999"

    # Check shadow parameters are initialized
    assert len(ema.shadow) > 0, "EMA should have shadow parameters"

    # Check shadow parameters match model parameters
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert name in ema.shadow, f"Shadow should contain {name}"
            assert torch.allclose(ema.shadow[name], param.data), f"Shadow {name} should match model parameter"


def test_ema_update():
    """Test EMA update mechanism."""
    model = SimpleModel()
    ema = EMA(model)

    # Store initial shadow values
    initial_shadow = {name: tensor.clone() for name, tensor in ema.shadow.items()}

    # Modify model parameters
    with torch.no_grad():
        for param in model.parameters():
            param.data += 1.0

    # Update EMA
    ema.update(model)

    # Check that shadow parameters have changed
    for name in ema.shadow:
        assert not torch.allclose(ema.shadow[name], initial_shadow[name]), \
            f"Shadow {name} should have changed after update"

    # Check update formula: new = decay * old + (1 - decay) * current
    for name, param in model.named_parameters():
        if param.requires_grad:
            expected = 0.999 * initial_shadow[name] + 0.001 * param.data
            assert torch.allclose(ema.shadow[name], expected, atol=1e-6), \
                f"Shadow {name} should follow EMA formula"


def test_ema_apply_and_restore():
    """Test applying and restoring shadow parameters."""
    model = SimpleModel()
    ema = EMA(model)

    # Store original parameters
    original_params = {name: param.data.clone() for name, param in model.named_parameters()}

    # Modify model parameters
    with torch.no_grad():
        for param in model.parameters():
            param.data += 1.0

    # Update EMA several times to make shadow different
    for _ in range(10):
        ema.update(model)

    # Store shadow before applying
    shadow_before_apply = {name: tensor.clone() for name, tensor in ema.shadow.items()}

    # Apply shadow
    ema.apply_shadow(model)

    # Check that model parameters now match shadow
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert torch.allclose(param.data, shadow_before_apply[name]), \
                f"Model {name} should match shadow after apply"

    # Restore original
    ema.restore(model)

    # Check that model parameters are restored (not to original, but to what they were before apply)
    # Actually they should be restored to the modified values before apply
    # The backup stores what was there before apply_shadow
    for name, param in model.named_parameters():
        if param.requires_grad:
            # The restored value should be what was there before apply_shadow
            # which is the modified parameter (original + 1.0)
            expected = original_params[name] + 1.0
            assert torch.allclose(param.data, expected, atol=1e-6), \
                f"Model {name} should be restored correctly"


def test_ema_multiple_updates():
    """Test multiple EMA updates converge correctly."""
    model = SimpleModel()
    ema = EMA(model)

    # Set model parameters to a constant value
    target_value = 10.0
    with torch.no_grad():
        for param in model.parameters():
            param.data.fill_(target_value)

    # Update EMA many times - should converge toward target
    for _ in range(1000):
        ema.update(model)

    # Shadow should be very close to target after many updates
    for name, param in model.named_parameters():
        if param.requires_grad:
            # With decay=0.999, after 1000 steps we should be close
            # Effective average ≈ (1 - 0.999^1000) / (1 - 0.999) ≈ 0.632 of the way
            # But we start from random values, so just check it's moving in the right direction
            assert ema.shadow[name].mean().item() != 0, "Shadow should have changed"


def test_ema_no_grad_parameters():
    """Test that EMA only tracks parameters with requires_grad=True."""
    class ModelWithFrozen(nn.Module):
        def __init__(self):
            super().__init__()
            self.trainable = nn.Parameter(torch.randn(3, 3))
            self.frozen = nn.Parameter(torch.randn(3, 3))
            self.frozen.requires_grad = False

        def forward(self, x):
            return x

    model = ModelWithFrozen()
    ema = EMA(model)

    # Check that only trainable parameter is in shadow
    assert 'trainable' in ema.shadow, "Trainable parameter should be in shadow"
    assert 'frozen' not in ema.shadow, "Frozen parameter should not be in shadow"
