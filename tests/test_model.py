"""
Test suite for Phase 3 model components.

Validates that all architecture components can be instantiated
and perform forward passes with correct shapes.

Run with: pytest tests/test_model.py -v
"""

import torch
import pytest
from model import (
    rms_norm,
    RotaryEmbedding,
    SwiGLU,
    MLPMixer,
    NetworkBlock,
    InputEmbedding,
    OutputHead,
    QHead
)


def test_rmsnorm():
    """Test functional rms_norm."""
    dim = 512
    batch_size = 8
    seq_len = 81

    x = torch.randn(batch_size, seq_len, dim)
    out = rms_norm(x, eps=1e-5)

    assert out.shape == x.shape, f"Expected shape {x.shape}, got {out.shape}"
    # Verify it's properly normalized (variance should be close to 1)
    variance = out.float().square().mean(-1)
    assert torch.allclose(variance, torch.ones_like(variance), rtol=1e-3), \
        f"Expected variance ~1.0, got {variance.mean().item():.4f}"


def test_rotary_embedding():
    """Test RotaryEmbedding layer."""
    dim = 512
    batch_size = 8
    seq_len = 81

    layer = RotaryEmbedding(dim)
    x = torch.randn(batch_size, seq_len, dim)
    out = layer(x)

    assert out.shape == x.shape, f"Expected shape {x.shape}, got {out.shape}"


def test_swiglu():
    """Test SwiGLU activation."""
    dim = 512
    batch_size = 8
    seq_len = 81

    layer = SwiGLU(hidden_size=dim, expansion=4.0)
    x = torch.randn(batch_size, seq_len, dim)
    out = layer(x)

    assert out.shape == x.shape, f"Expected shape {x.shape}, got {out.shape}"


def test_mlpmixer():
    """Test MLPMixer token mixing module."""
    seq_len = 82
    hidden_dim = 512
    batch_size = 8

    layer = MLPMixer(seq_len=seq_len, expansion=4.0)
    x = torch.randn(batch_size, seq_len, hidden_dim)
    out = layer(x)

    assert out.shape == x.shape, f"Expected shape {x.shape}, got {out.shape}"


def test_network_block():
    """Test NetworkBlock (2-layer network)."""
    batch_size = 8

    block = NetworkBlock()
    # NetworkBlock has hardcoded seq_len=82 (1 summary + 81 Sudoku), hidden_size=512
    x = torch.randn(batch_size, 82, 512)
    out = block(x)

    assert out.shape == x.shape, f"Expected shape {x.shape}, got {out.shape}"
    assert block.num_layers == 2, f"Expected 2 layers, got {block.num_layers}"


def test_input_embedding():
    """Test InputEmbedding."""
    batch_size = 8

    embedding = InputEmbedding(vocab_size=11, contenxt_length=81)
    # InputEmbedding expects token indices [batch, 81] and prepends summary token
    x = torch.randint(0, 10, (batch_size, 81))
    out = embedding(x)

    expected_shape = (batch_size, 82, 512)  # 82 = 1 summary + 81 Sudoku
    assert out.shape == expected_shape, f"Expected shape {expected_shape}, got {out.shape}"


def test_output_head():
    """Test OutputHead."""
    batch_size = 8

    head = OutputHead(vocab_size=11)
    # OutputHead expects [batch, seq_len, hidden_size]
    x = torch.randn(batch_size, 81, 512)
    out = head(x)

    expected_shape = (batch_size, 81, 11)
    assert out.shape == expected_shape, f"Expected shape {expected_shape}, got {out.shape}"


def test_qhead():
    """Test QHead (halting prediction)."""
    batch_size = 8

    head = QHead()
    # QHead expects [batch, hidden_size] - summary token vector (not full sequence)
    x = torch.randn(batch_size, 512)
    out = head(x)

    expected_shape = (batch_size, 1)
    assert out.shape == expected_shape, f"Expected shape {expected_shape}, got {out.shape}"


def test_full_pipeline():
    """Test a full forward pass through all components."""
    batch_size = 8

    # Create components
    input_emb = InputEmbedding(vocab_size=11, contenxt_length=81)
    network = NetworkBlock()
    output_head = OutputHead(vocab_size=11)
    q_head = QHead()

    # Create input (Sudoku grid with some cells filled)
    x_input = torch.randint(0, 10, (batch_size, 81))

    # Full forward pass
    x = input_emb(x_input)
    assert x.shape == (batch_size, 82, 512)  # 82 = 1 summary + 81 Sudoku

    x = network(x)
    assert x.shape == (batch_size, 82, 512)

    # Extract summary token and Sudoku states
    summary = x[:, 0]  # [batch, 512]
    sudoku_states = x[:, 1:]  # [batch, 81, 512]

    y_hat = output_head(sudoku_states)
    assert y_hat.shape == (batch_size, 81, 11)

    q_hat = q_head(summary)
    assert q_hat.shape == (batch_size, 1)
