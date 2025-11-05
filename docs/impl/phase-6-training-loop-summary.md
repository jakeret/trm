# Phase 6: Training Loop with Deep Supervision - Implementation Summary

**Date**: 2025-11-05
**Status**: ✅ COMPLETED

---

## Overview

Phase 6 implements the complete training loop with deep supervision as specified in Algorithm 3 (Figure 3, Page 5) of the paper. This includes:
- Exponential Moving Average (EMA) for parameter stability
- Learning rate warmup scheduler
- Deep supervision loop with up to 16 supervision steps per batch
- ACT (Adaptive Computation Time) early stopping
- Periodic checkpointing and evaluation hooks

---

## Implementation Details

### File Modified
- **train.py** - Extended from 85 lines to 385 lines (+300 lines)

### Components Implemented

#### 6.1 EMA Class (lines 68-131)
Exponential Moving Average of model parameters to prevent training collapse (Section 4.7).

**Key Features**:
- Hardcoded decay = 0.999
- Maintains shadow copies of all trainable parameters
- Methods:
  - `__init__(model)`: Initialize shadow parameters
  - `update(model)`: Update shadow with EMA formula: `shadow = 0.999 * shadow + 0.001 * param`
  - `apply_shadow(model)`: Replace model parameters with shadow (for evaluation)
  - `restore(model)`: Restore original parameters after applying shadow

**Code Structure**:
```python
class EMA:
    def __init__(self, model):
        self.decay = 0.999
        self.shadow = {}  # Shadow parameters
        self.backup = {}  # For restore

    def update(self, model):
        # Update shadow parameters with EMA

    def apply_shadow(self, model):
        # Swap model params with shadow

    def restore(self, model):
        # Restore original params
```

#### 6.2 Training Function (lines 134-355)
Main training loop implementing Algorithm 3 exactly as specified.

**Hardcoded Hyperparameters** (Page 11):
```python
learning_rate = 1e-4
weight_decay = 1.0
beta1 = 0.9
beta2 = 0.95
warmup_iterations = 2000
max_epochs = 60000
max_supervision_steps = 16
batch_size = 768  # Handled by dataset
```

**Training Loop Structure**:

1. **Initialization** (lines 171-221):
   - Model creation and device placement
   - AdamW optimizer with specified betas and weight decay
   - Linear warmup scheduler (2000 steps)
   - EMA initialization
   - Dataset loading using existing `create_dataloader` from Phase 2
   - Checkpoint directory creation

2. **Main Training Loop** (lines 231-331):
   - Outer loop: 60,000 epochs
   - Inner loop: Process batches from dataloader
   - Deep supervision loop (up to 16 steps per batch):
     - Initialize y, z from model parameters (broadcast to batch size)
     - For each supervision step:
       - Embed input: `x = model.input_embedding(x_input)`
       - Deep recursion: `(y, z), y_hat, q_hat = model.deep_recursion(x, y, z)`
       - Compute loss: `loss = compute_loss(y_hat, y_true, q_hat)`
       - Backward pass: `loss.backward()`
       - Optimizer step: `optimizer.step()` then `optimizer.zero_grad()`
       - Scheduler step: `scheduler.step()`
       - EMA update: `ema.update(model)`
       - ACT early stopping: break if `q_hat.mean() > 0`
     - State (y, z) carries across supervision steps within a batch

3. **Periodic Operations**:
   - Logging every 100 epochs (line 297-298)
   - Checkpointing every 1000 epochs (lines 301-331):
     - Save standard checkpoint with optimizer and scheduler state
     - Save separate EMA checkpoint with shadow parameters applied
   - Evaluation hook (placeholder for Phase 7)

4. **Final Checkpoints** (lines 336-355):
   - Save final model checkpoint
   - Save final EMA model checkpoint

**Key Implementation Details**:

- **Gradient Control**: Handled by `model.deep_recursion()` (2 no-grad cycles, 1 with grad)
- **State Management**: y and z detached after each deep recursion step (in model)
- **ACT Halting**: Early stop supervision steps when halting signal q_hat > 0
- **Progress Tracking**: tqdm progress bars for batch iteration
- **Loss Accumulation**: Track total loss across supervision steps for logging

---

## Algorithm 3 Implementation

The training loop follows Algorithm 3 (Figure 3, Page 5) exactly:

```
For each batch (x_input, y_true):
    Initialize y ← y_init, z ← z_init

    For step = 1 to max_supervision_steps:
        x ← embed(x_input)

        # Deep recursion (T=3 cycles, n=6 latent steps each)
        (y, z), y_hat, q_hat ← deep_recursion(x, y, z)

        # Compute combined loss
        loss ← prediction_loss(y_hat, y_true) + halting_loss(q_hat, y_hat, y_true)

        # Update parameters
        loss.backward()
        optimizer.step()
        scheduler.step()

        # Update EMA
        ema.update(model)

        # ACT early stopping
        if q_hat.mean() > 0:
            break
```

---

## Testing

### Test Files Created

#### tests/test_train.py (163 lines)
Unit tests for EMA class:
- `test_ema_initialization`: Verify EMA setup with correct decay
- `test_ema_update`: Verify EMA update formula
- `test_ema_apply_and_restore`: Verify shadow application and restoration
- `test_ema_multiple_updates`: Verify convergence over multiple updates
- `test_ema_no_grad_parameters`: Verify only trainable params are tracked

**Results**: 5/5 tests passed in 1.50s ✅

#### tests/test_train_integration.py (200 lines)
Integration tests for training loop:
- `test_training_components_initialization`: All components can be created
- `test_training_step_forward_pass`: Single supervision step executes correctly
- `test_multiple_supervision_steps`: State carries across supervision steps
- `test_lr_warmup_schedule`: Learning rate warms up linearly over 2000 steps
- `test_act_halting_signal`: ACT halting condition works correctly

**Results**: 5/5 tests passed in 7.68s ✅

### Test Coverage Summary
- ✅ EMA initialization and update mechanism
- ✅ Shadow parameter application and restoration
- ✅ Training component initialization (model, optimizer, scheduler, EMA)
- ✅ Forward pass with deep recursion
- ✅ Backward pass and gradient computation
- ✅ Multiple supervision steps with state persistence
- ✅ Learning rate warmup schedule
- ✅ ACT early stopping signal

---

## Key Features

### 1. Deep Supervision
- Up to 16 supervision steps per batch
- State (y, z) carries across steps within a batch
- Each step performs full deep recursion (T=3 cycles × n=6 latent steps)
- Gradient updates after each supervision step

### 2. EMA for Stability
- Tracks exponential moving average of all parameters
- Decay = 0.999 (as specified in Section 4.7)
- Prevents training collapse
- Used for evaluation (Phase 7 will use EMA weights)

### 3. Learning Rate Warmup
- Linear warmup for first 2000 iterations
- Warmup from 0 to 1e-4
- Constant learning rate after warmup
- Implemented via LambdaLR scheduler

### 4. ACT Early Stopping
- Halting signal q_hat predicts when to stop
- Break supervision loop if q_hat.mean() > 0
- Allows model to learn when more steps are needed
- Reduces computation for easier examples

### 5. Checkpointing
- Save every 1000 epochs
- Two checkpoint types:
  - Standard: model + optimizer + scheduler + EMA shadow
  - EMA: model with shadow parameters applied
- Final checkpoints at end of training

---

## Integration with Previous Phases

### Phase 2: Dataset
- Uses `PretrainConfig` dataclass
- Uses `create_dataloader()` function
- Batch format: dict with 'inputs' and 'labels' keys
- Batch size 768 handled by dataset

### Phase 3: Architecture Components
- All components used via TRM model

### Phase 4: TRM Model
- Uses `model.y_init` and `model.z_init` for state initialization
- Uses `model.input_embedding()` for input embedding
- Uses `model.deep_recursion()` for main computation
- Gradient control handled internally by model

### Phase 5: Loss Functions
- Uses `compute_loss(y_hat, y_true, q_hat)`
- Combines prediction loss and halting loss
- Scalar loss for backward pass

---

## File Structure

```
train.py (385 lines)
├── Imports (lines 1-14)
├── PretrainConfig (lines 17-20) [from Phase 2]
├── create_dataloader() (lines 23-65) [from Phase 2]
├── EMA class (lines 68-131) [NEW]
│   ├── __init__()
│   ├── update()
│   ├── apply_shadow()
│   └── restore()
├── train() function (lines 134-355) [NEW]
│   ├── Hyperparameters (lines 161-169)
│   ├── Model initialization (lines 171-181)
│   ├── Optimizer setup (lines 184-189)
│   ├── Scheduler setup (lines 192-198)
│   ├── EMA initialization (lines 200-202)
│   ├── Dataset loading (lines 204-221)
│   ├── Training loop (lines 227-331)
│   │   ├── Epoch loop
│   │   ├── Batch loop
│   │   ├── Deep supervision loop
│   │   └── Periodic checkpointing
│   └── Final checkpoints (lines 336-355)
└── Main entry point (lines 358-359)

tests/test_train.py (163 lines)
└── 5 EMA unit tests

tests/test_train_integration.py (200 lines)
└── 5 training integration tests
```

---

## Adherence to Specification

### Algorithm 3 (Figure 3, Page 5) ✅
- Deep supervision loop: ✅ Up to 16 steps
- State initialization: ✅ y, z from parameters
- Embedding: ✅ x = input_embedding(x_input)
- Deep recursion: ✅ (y, z), y_hat, q_hat = deep_recursion(x, y, z)
- Loss computation: ✅ compute_loss(y_hat, y_true, q_hat)
- Parameter update: ✅ backward + optimizer step
- EMA update: ✅ After each optimization step
- ACT halting: ✅ Break if q_hat.mean() > 0

### Hyperparameters (Page 11) ✅
- Learning rate: ✅ 1e-4
- Weight decay: ✅ 1.0
- Beta parameters: ✅ β1=0.9, β2=0.95
- Warmup iterations: ✅ 2000
- Max epochs: ✅ 60000
- Max supervision steps: ✅ 16
- Batch size: ✅ 768 (in dataset)
- EMA decay: ✅ 0.999

### Section 4.7 (EMA) ✅
- EMA prevents collapse: ✅ Implemented
- Decay 0.999: ✅ Hardcoded
- Used for evaluation: ✅ Checkpoints saved

---

## Parameters

**Model Parameters**: 7.8M (from Phase 4)
- vs 5M in paper (difference due to projection layers)

**Training Parameters**: All hardcoded as specified
- No configuration files
- No command-line arguments
- Following "flat is better than nested" principle

---

## Usage

### Running Training
```bash
# Using uv (recommended)
uv run python train.py

# Or directly
python train.py
```

### Running Tests
```bash
# EMA tests
uv run pytest tests/test_train.py -v

# Integration tests
uv run pytest tests/test_train_integration.py -v

# All Phase 6 tests
uv run pytest tests/test_train*.py -v
```

---

## Checkpoints

Checkpoints are saved to `checkpoints/` directory:

### Periodic Checkpoints (every 1000 epochs)
- `checkpoint_epoch_N.pt`: Model + optimizer + scheduler + EMA shadow
- `checkpoint_ema_epoch_N.pt`: Model with EMA weights applied

### Final Checkpoints
- `checkpoint_final.pt`: Final model state
- `checkpoint_ema_final.pt`: Final EMA model state

**Checkpoint Contents**:
```python
{
    'epoch': int,
    'global_step': int,
    'model_state_dict': OrderedDict,
    'optimizer_state_dict': dict,  # Only in standard checkpoint
    'scheduler_state_dict': dict,  # Only in standard checkpoint
    'ema_shadow': dict,            # Only in standard checkpoint
    'loss': float
}
```

---

## Next Steps

### Phase 7: Evaluation
The training loop includes a placeholder for evaluation:
```python
# TODO: Evaluation will be implemented in Phase 7
print("Evaluation: TODO (Phase 7)")
```

Phase 7 will:
1. Implement `eval.py` with evaluation function
2. Load EMA checkpoint
3. Run full 16 supervision steps (no early stopping)
4. Compute test accuracy (% of exactly correct solutions)
5. Integrate evaluation into training loop checkpoints

---

## Limitations and Notes

### Current Limitations
1. **Evaluation**: Placeholder only - Phase 7 will implement actual evaluation
2. **Single GPU**: No distributed training support (as specified in Phase 2)
3. **No Resume**: Training always starts from scratch (checkpoint loading not implemented)
4. **No Early Stopping**: Trains for full 60K epochs (as per paper)

### Implementation Notes
1. **Batch Format**: Dataset returns dict with 'inputs' and 'labels' keys
2. **State Management**: y, z are detached by model.deep_recursion()
3. **Loss Logging**: Tracks sum of losses across supervision steps per batch
4. **Progress Bars**: tqdm shows per-batch progress (epochs complete quickly with 1K training samples)

### Memory Considerations
- Deep supervision with 16 steps requires significant memory
- Each step performs backward pass and gradient accumulation
- State tensors (y, z) are [B, 81, 512] each
- Batch size 768 may require significant GPU memory

---

## Success Criteria

✅ **All criteria met**:
- [x] EMA class implemented with decay=0.999
- [x] Learning rate warmup scheduler (linear, 2000 steps)
- [x] Deep supervision training loop (up to 16 steps)
- [x] ACT early stopping based on q_hat
- [x] Periodic checkpointing (every 1000 epochs)
- [x] Both standard and EMA checkpoints saved
- [x] All hyperparameters hardcoded from Page 11
- [x] Follows Algorithm 3 exactly
- [x] All tests pass (10/10)
- [x] Integration with previous phases verified

---

## References

**Implementation based on**:
- Algorithm 3 (Figure 3, Page 5): Deep supervision pseudocode
- Section 4.7: EMA for stability
- Page 11: All hyperparameters
- Section 4.6: ACT early stopping

**Dependencies**:
- Phase 2: Dataset loading (PretrainConfig, create_dataloader)
- Phase 3: Architecture components (via TRM model)
- Phase 4: TRM model (y_init, z_init, input_embedding, deep_recursion)
- Phase 5: Loss functions (compute_loss)

---

**Phase 6 Status**: ✅ COMPLETE

**Total Lines Added**: ~300 lines of implementation + 363 lines of tests

**Test Results**: 10/10 tests passed (100%)
