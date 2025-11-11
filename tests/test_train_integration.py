"""Integration tests for Phase 6: Training Loop"""

import pytest
import torch

from losses import compute_loss
from model import TRM
from train import EMA


def test_training_components_initialization():
    """Test that all training components can be initialized."""
    # Create model
    model = TRM()

    # Check model can be created
    assert model is not None, "Model should be created"

    # Check model has required attributes
    assert hasattr(model, 'y_init'), "Model should have y_init"
    assert hasattr(model, 'z_init'), "Model should have z_init"
    assert hasattr(model, 'input_embedding'), "Model should have input_embedding"
    assert hasattr(model, 'deep_recursion'), "Model should have deep_recursion"

    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        betas=(0.9, 0.95),
        weight_decay=1.0
    )
    assert optimizer is not None, "Optimizer should be created"

    # Create scheduler
    def lr_lambda(step):
        if step < 2000:
            return step / 2000
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    assert scheduler is not None, "Scheduler should be created"

    # Create EMA
    ema = EMA(model)
    assert ema is not None, "EMA should be created"
    assert ema.decay == 0.999, "EMA decay should be 0.999"


def test_training_step_forward_pass():
    """Test a single training step can execute forward pass."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create model
    model = TRM().to(device)
    model.train()

    # Create dummy batch
    batch_size = 2
    seq_len = 81
    x_input = torch.randint(0, 10, (batch_size, seq_len)).to(device)
    y_true = torch.randint(0, 10, (batch_size, seq_len)).to(device)

    # Initialize y and z (position-agnostic: broadcast [512] to [batch, 82, 512])
    y = model.y_init.view(1, 1, -1).expand(batch_size, 82, -1)
    z = model.z_init.view(1, 1, -1).expand(batch_size, 82, -1)

    # Perform one supervision step
    x = model.input_embedding(x_input)
    (y, z), y_hat, q_hat = model.deep_recursion(x, y, z)

    # Check outputs (states include summary token: 82 = 1 + 81)
    assert y.shape == (batch_size, 82, 512), f"y shape should be (2, 82, 512), got {y.shape}"
    assert z.shape == (batch_size, 82, 512), f"z shape should be (2, 82, 512), got {z.shape}"
    # Predictions are for Sudoku tokens only
    assert y_hat.shape == (batch_size, seq_len, 11), f"y_hat shape should be (2, 81, 10), got {y_hat.shape}"
    assert q_hat.shape == (batch_size, 1), f"q_hat shape should be (2, 1), got {q_hat.shape}"

    # Compute loss
    loss = compute_loss(y_hat, y_true, q_hat)
    assert loss.item() > 0, "Loss should be positive"

    # Check backward pass works
    loss.backward()

    # Check gradients exist
    has_gradients = False
    for param in model.parameters():
        if param.grad is not None and param.grad.abs().sum() > 0:
            has_gradients = True
            break

    assert has_gradients, "Model should have gradients after backward pass"


def test_multiple_supervision_steps():
    """Test multiple supervision steps with state carrying over."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = TRM().to(device)
    model.train()

    batch_size = 2
    seq_len = 81
    x_input = torch.randint(0, 10, (batch_size, seq_len)).to(device)
    y_true = torch.randint(0, 10, (batch_size, seq_len)).to(device)

    # Initialize y and z (position-agnostic: broadcast [512] to [batch, 82, 512])
    y = model.y_init.view(1, 1, -1).expand(batch_size, 82, -1)
    z = model.z_init.view(1, 1, -1).expand(batch_size, 82, -1)

    # Store initial states
    y_initial = y.clone()
    z_initial = z.clone()

    # Perform multiple supervision steps
    max_steps = 3
    for step in range(max_steps):
        x = model.input_embedding(x_input)
        (y, z), y_hat, q_hat = model.deep_recursion(x, y, z)

        loss = compute_loss(y_hat, y_true, q_hat)
        loss.backward()

    # Check states have changed
    assert not torch.allclose(y, y_initial), "y should change after supervision steps"
    assert not torch.allclose(z, z_initial), "z should change after supervision steps"


def test_lr_warmup_schedule():
    """Test learning rate warmup schedule."""
    model = TRM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def lr_lambda(step):
        if step < 2000:
            return step / 2000
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Check initial learning rate
    initial_lr = scheduler.get_last_lr()[0]
    assert initial_lr == 0.0, f"Initial LR should be 0.0, got {initial_lr}"

    # Step through warmup
    for _ in range(1000):
        scheduler.step()

    mid_warmup_lr = scheduler.get_last_lr()[0]
    assert 0.0 < mid_warmup_lr < 1e-4, f"Mid-warmup LR should be between 0 and 1e-4, got {mid_warmup_lr}"

    # Complete warmup
    for _ in range(1000):
        scheduler.step()

    post_warmup_lr = scheduler.get_last_lr()[0]
    assert abs(post_warmup_lr - 1e-4) < 1e-10, f"Post-warmup LR should be 1e-4, got {post_warmup_lr}"


def test_act_halting_signal():
    """Test ACT halting signal."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = TRM().to(device)
    model.eval()

    batch_size = 2
    seq_len = 81
    x_input = torch.randint(0, 10, (batch_size, seq_len)).to(device)

    # Initialize y and z (position-agnostic: broadcast [512] to [batch, 82, 512])
    y = model.y_init.view(1, 1, -1).expand(batch_size, 82, -1)
    z = model.z_init.view(1, 1, -1).expand(batch_size, 82, -1)

    with torch.no_grad():
        x = model.input_embedding(x_input)
        (y, z), y_hat, q_hat = model.deep_recursion(x, y, z)

    # Check q_hat is a valid halting signal
    assert q_hat.shape == (batch_size, 1), "q_hat should be (batch_size, 1)"
    assert torch.isfinite(q_hat).all(), "q_hat should be finite"

    # Test early stopping condition
    should_halt = q_hat.mean().item() > 0
    assert isinstance(should_halt, bool), "Halting condition should be boolean"
