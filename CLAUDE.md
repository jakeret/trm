# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **faithful implementation** of the **Tiny Recursive Model (TRM)** from the research paper "Less is More: Recursive Reasoning with Tiny Networks" (arXiv:2510.04871v1). The project implements a tiny 2-layer recursive neural network that achieves state-of-the-art performance on Sudoku-Extreme puzzles through deep recursive reasoning.

**Key Characteristics**:
- Single 2-layer network shared across all recursions
- Deep recursion: T=3 cycles × n=6 latent steps = 18 recursive applications
- Effective depth: 42 layers (T × (n+1) × num_layers = 3 × 7 × 2)
- MLP-Mixer architecture (no self-attention for Sudoku)
- Target: 87.4% test accuracy with ~5M parameters

**Critical Rule**: This implementation **strictly adheres** to the paper specifications. Do NOT deviate from the paper, add features not in the paper, or make "improvements" without explicit user approval.

## Development Commands

### Setup & Installation
```bash
# Install dependencies (uses uv package manager)
uv sync

# Alternative: Install in current environment
uv pip install -e .
```

### Running Training
```bash
# Main training script
uv run python train.py

# The script implements Algorithm 3 (Figure 3, Page 5) from the paper
```

### Testing
```bash
# Run all tests (30+ tests across 5 test files)
uv run pytest

# Run specific test file with verbose output
uv run pytest tests/test_model.py -v

# Run with markers
pytest -m "not integration"  # Skip integration tests
```

### Dataset Building
```bash
cd dataset
uv run python build_sudoku_dataset.py preprocess-data \
  --source-repo sapientinc/sudoku-extreme \
  --output-dir ../data/sudoku-extreme-1k-aug-1000 \
  --subsample-size 1000 \
  --num-aug 1000
```

Dataset files go in `data/sudoku-extreme-1k-aug-1000/` with train/test splits containing:
- `dataset.json`, `all__inputs.npy`, `all__labels.npy`, `all__puzzle_identifiers.npy`, `all__puzzle_indices.npy`, `all__group_indices.npy`

## Architecture & Code Structure

### Flat Project Structure
This project follows **"flat is better than nested"** philosophy. All core Python modules are at the root level:

- **`model.py`** (587 lines): Complete TRM architecture
  - Component stack: RMSNorm → RotaryEmbedding → SwiGLU → MLPMixer → NetworkBlock
  - Main model: `TRM` class with `InputEmbedding`, `OutputHead`, `QHead`

- **`train.py`** (353 lines): Training script with deep supervision
  - Implements Algorithm 3 (Figure 3, Page 5) exactly
  - `EMA` class for exponential moving average (prevents training collapse)
  - Deep supervision: up to 16 supervision steps per batch

- **`losses.py`** (89 lines): Loss functions
  - `prediction_loss()`: Softmax cross-entropy
  - `halting_loss()`: Binary cross-entropy for Adaptive Computation Time (ACT)
  - `compute_loss()`: Combined loss with weighting

- **`puzzle_dataset.py`** (200 lines): Dataset implementation
  - `PuzzleDataset`: IterableDataset for memory-efficient loading
  - `PuzzleDatasetConfig`: Pydantic configuration

### Recursive Architecture Pattern

The TRM uses two types of recursion:

1. **Latent Recursion** (6 steps updating z, then 1 step updating y):
```python
for i in range(6):
    z = net(x, y, z)  # x present: update latent state
y = net(y, z)         # x absent: update answer state
```

2. **Deep Recursion** (T=3 cycles: 2 without gradients, 1 with):
```python
for j in range(2):  # No-grad cycles
    y, z = latent_recursion(x, y, z)
y, z = latent_recursion(x, y, z)  # Grad cycle (trainable)
```

### Deep Supervision Training

- Up to 16 supervision steps per batch (controlled by `max_supervision_steps=16`)
- State persistence: y, z detached and reused across supervision steps
- ACT early stopping: halts when `q_hat.mean() > 0`
- Supervision gradients: accumulated across all steps before optimizer update

### Training Stability Mechanisms

- **EMA** (decay=0.999): Prevents training collapse, essential for convergence
- **Learning rate warmup**: 2000 iterations from 0 → 1e-4
- **AdamW optimizer**: weight_decay=1.0 (high regularization)
- **Deep supervision**: Gradients from intermediate recursion outputs

## Critical Implementation Principles

### 1. NO Configuration Files
- **All hyperparameters are hardcoded** in the code (no YAML, JSON, or config classes)
- This is intentional to match the paper's specifications exactly
- Values come from **Page 11** of the paper

### 2. Hardcoded Hyperparameters (DO NOT MAKE CONFIGURABLE)

```python
# Architecture (Section 2.1, Page 11)
hidden_size = 512
num_layers = 2
n_recursions = 6          # Latent steps per cycle
T_cycles = 3              # Deep recursion cycles
context_length = 81       # 9×9 Sudoku grid
vocab_size = 11           # PAD + 0-9

# Training (Page 11)
learning_rate = 1e-4
weight_decay = 1.0
batch_size = 768
max_epochs = 60000
max_supervision_steps = 16
ema_decay = 0.999
warmup_iterations = 2000

# Component-specific
num_heads = 8             # For RotaryEmbedding
rope_theta = 10000.0
dropout = 0.0
```

### 3. What NOT to Implement

The following are **explicitly excluded** from this implementation:
- ❌ Config files or config objects
- ❌ Self-attention (TRM-MLP variant only, Section 4.5)
- ❌ HRM comparison models (only TRM)
- ❌ Other datasets (only Sudoku-Extreme)
- ❌ Complex nested directory structures
- ❌ Visualization or plotting tools
- ❌ Experiment tracking (e.g., wandb, tensorboard)

### 4. Testing Requirements

- All components **must have unit tests** before phase completion
- Integration tests for training flow
- Test-driven development (TDD) approach used throughout
- All tests must pass: `uv run pytest`

## Technology Stack

- **Python**: 3.9-3.12 (3.12 recommended)
- **PyTorch**: 2.2.2 (pinned - latest with macOS x86_64 Intel Mac support)
- **Package Manager**: `uv` (modern, fast alternative to pip from Astral)
- **NumPy**: >=1.26.0, <2.0 (compatibility with PyTorch 2.2.2)
- **Dependencies**: tqdm, argdantic, huggingface-hub, pydantic
- **Dev Dependencies**: pytest

## Key References

### Documentation Files
- **`README.md`**: Installation, usage, project structure, architecture details
- **`specs/IMPLEMENTATION_PLAN.md`**: Complete 7-phase implementation plan with detailed specifications
- **`2510.04871v1.pdf`**: Research paper - authoritative source for all decisions

### Important Paper Sections
- **Section 2.1**: Base architecture components (RMSNorm, RoPE, SwiGLU, MLPMixer)
- **Section 4**: TRM improvements over HRM
- **Section 4.5**: Why no self-attention for Sudoku (Table 1)
- **Algorithm 3 (Figure 3, Page 5)**: Training pseudocode with deep supervision
- **Page 11**: Complete hyperparameters table
- **Section 5 (Page 8)**: Dataset specifications and augmentation rules

## Current Implementation Status

**Phase 6 of 7 completed**:
- ✅ Phase 1: Project Setup
- ✅ Phase 2: Dataset Setup
- ✅ Phase 3: Core Architecture Components
- ✅ Phase 4: TRM Model Implementation
- ✅ Phase 5: Loss Functions
- ✅ Phase 6: Training Loop with Deep Supervision
- ⏳ Phase 7: Evaluation script (`eval.py`) - pending

**Model Parameters**: 7.8M (vs 5M target - difference due to projection layers per paper design)

## Development Workflow

1. **Before Making Changes**:
   - Verify the change is specified in the paper
   - If not in paper, get explicit user approval
   - Check `specs/IMPLEMENTATION_PLAN.md` for phase specifications

2. **Adding Features**:
   - Hardcode all parameters (no config files)
   - Write tests first (TDD approach)
   - Ensure all tests pass before completion

3. **Modifying Code**:
   - Only modify what is explicitly requested
   - Do not change unrelated code
   - Verify against paper specifications
   - Run `uv run pytest` after changes

4. **Adding Dependencies**:
   - Update `pyproject.toml` dependencies section
   - Run `uv sync` to update `uv.lock`
   - Commit both files together
