# TRM Implementation Plan - Sudoku-Extreme Focus

## Document Purpose
This document provides a precise implementation plan for the Tiny Recursive Model (TRM) as described in the paper "Less is More: Recursive Reasoning with Tiny Networks" (arXiv:2510.04871v1). This implementation will focus exclusively on the Sudoku-Extreme dataset and will strictly follow the paper's specifications without adding any additional features or modifications.

## Paper Reference
- **Paper**: arXiv:2510.04871v1
- **Title**: Less is More: Recursive Reasoning with Tiny Networks
- **Author**: Alexia Jolicoeur-Martineau
- **Target Dataset**: Sudoku-Extreme (9x9 grids)
- **Target Accuracy**: 87.4% test accuracy (TRM-MLP variant)

---

## TRM Architecture Overview (From Paper)

### Core Components
1. **Input Embedding** (f_I): Maps input from [B, L] to [B, L, D]
2. **Main Network**: Single 2-layer network shared for both z and y updates
3. **Output Head** (f_O): Maps embeddings to output tokens via argmax
4. **Q Head**: Predicts halting probability for ACT

### Key Features (Section 3, Figure 3)
- **Two latent features**:
  - `y`: Current embedded answer/solution (previously called z_H in HRM)
  - `z`: Latent reasoning feature (previously called z_L in HRM)
- **Single tiny network**: One 2-layer network (not two separate networks like HRM)
- **Recursive process**:
  - Latent recursion: `z ← net(x, y, z)` repeated n times
  - Answer update: `y ← net(y, z)` once per cycle
  - Deep recursion: T-1 cycles without gradients, then 1 cycle with gradients

### Architecture Specifications (Section 4.4, 4.5)
- **Layers**: 2 (not 4 like HRM)
- **For Sudoku-Extreme**: MLP-Mixer style (no self-attention) - Section 4.5
- **Activation**: SwiGLU (Section 2.1, from HRM)
- **Normalization**: RMSNorm (Section 2.1, from HRM)
- **No bias** (Section 2.1, from HRM)
- **Rotary embeddings** (Section 2.1, from HRM)

---

## Hyperparameters for Sudoku-Extreme (From Paper)

### Model Parameters (Table 1, Page 11)
- **Number of layers**: 2
- **Hidden size (D)**: 512
- **Recursions**: n = 6, T = 3
- **Context length**: L = 81 (9x9 grid)
- **Vocabulary size**: 10 (tokens 0-9)
- **Total parameters**: 5M (for TRM-MLP variant)
- **Effective depth per supervision step**: T(n+1)n_layers = 3 × 7 × 2 = 42

### Training Parameters (Page 11 - Hyperparameters Section)
- **Optimizer**: AdamW
- **Beta parameters**: β1 = 0.9, β2 = 0.95
- **Learning rate**: 1e-4
- **Weight decay**: 1.0
- **Batch size**: 768
- **Learning rate warmup**: 2K iterations
- **Training epochs**: 60K
- **Max supervision steps**: N_sup = 16
- **EMA decay**: 0.999 (Section 4.7)
- **Stable-max loss**: Yes (Page 11)

### Data Specifications (Page 8, Section 5)
- **Training samples**: 1K
- **Test samples**: 423K
- **Grid size**: 9x9
- **Data augmentation**: 1000 shuffling augmentations per example (rule-preserving)
- **Input embedding**: Additional embedding of shape [0, 1, D] added to input (Page 11)

---

## Project Structure (Flat Design)

```
trm/
├── model.py              # Complete TRM model (embeddings, layers, network)
├── train.py              # Training script with deep supervision
├── eval.py               # Evaluation script
├── dataset.py            # Sudoku dataset loader and augmentation
├── losses.py             # Loss functions
├── requirements.txt      # Dependencies
├── README.md             # Project documentation
├── IMPLEMENTATION_PLAN.md # This file
├── 2510.04871v1.pdf      # Paper (already present)
├── data/                 # Data directory (gitignored)
└── checkpoints/          # Model checkpoints (gitignored)
```

**Design principle**: Flat is better than nested. All core code files at root level. All hyperparameters hardcoded where they are used.

---

## Implementation Phases

### Phase 1: Project Setup
**Goal**: Create the basic project structure and dependencies

**Tasks**:
1. Create `.gitignore` for data/ and checkpoints/
2. Create `requirements.txt` with exact dependencies:
   ```
   torch>=2.0.0
   numpy>=1.24.0
   tqdm>=4.65.0
   ```
3. Create `README.md` with:
   - Paper reference
   - Project description
   - Instructions for data placement
   - How to run training and evaluation

**Deliverables**:
- requirements.txt
- README.md
- .gitignore

**Success Criteria**: Dependencies can be installed via `pip install -r requirements.txt`

---

### Phase 2: Dataset Setup
**Goal**: Implement Sudoku dataset loading and augmentation (user will provide data)

**Tasks**:

#### 2.1: Dataset Implementation (dataset.py)
Implement exactly as specified in Section 5:

1. **Data format assumptions**:
   - Input: 9x9 grid with some cells filled (1-9) and others empty (0)
   - Output: 9x9 grid completely filled (1-9)
   - Flattened to length L=81 for model input
   - Vocabulary: 10 tokens (0-9, where 0 is empty)
   - Data files: user will provide train and test files

2. **SudokuDataset class**:
   ```python
   class SudokuDataset(torch.utils.data.Dataset):
       def __init__(self, data_path, augment=False):
           """
           Load Sudoku puzzles from data_path
           If augment=True: apply 1000 augmentations per sample

           Hardcoded parameters:
           - augmentation_factor = 1000
           - grid_size = 9
           - context_length = 81
           """

       def __getitem__(self, idx):
           """Return (input_grid, target_grid) as tensors of shape [81]"""

       def __len__(self):
           """Return total dataset size (with augmentation if enabled)"""
   ```

3. **Data augmentation functions** (Page 8):
   - **1000 shuffling augmentations per training example**
   - **Rule-preserving transformations**:
     - Row permutations within 3×3 boxes
     - Column permutations within 3×3 boxes
     - Box permutations (swap entire 3×3 boxes)
     - Digit relabeling (permute digits 1-9)
     - Dihedral transformations (rotations, reflections)

   ```python
   def augment_sudoku(puzzle, solution):
       """Apply random rule-preserving augmentation"""
       # Implement one of: row/col/box permutation, digit relabel, dihedral

   def apply_augmentations(puzzle, solution, n_aug=1000):
       """Generate n_aug augmented versions"""
   ```

4. **Data loader helper**:
   ```python
   def get_dataloaders(train_path, test_path):
       """
       Create train and test dataloaders

       Hardcoded parameters:
       - batch_size = 768
       - augment = True for train, False for test
       """
   ```

**Deliverables**:
- dataset.py with SudokuDataset class
- Augmentation functions
- Data loader helper function

**Success Criteria**:
- Dataset can load from provided data files
- Augmentation produces 1000 variants per training sample
- Data loader provides batches of shape [768, 81]

---

### Phase 3: Core Architecture Components
**Goal**: Implement the fundamental building blocks as specified in Section 2.1 and 4

**Tasks**:

#### 3.1: Basic Layers (model.py)
Implement exactly as specified in Section 2.1:

1. **RMSNorm**:
   ```python
   class RMSNorm(nn.Module):
       """Root Mean Square Layer Normalization"""
       def __init__(self, dim, eps=1e-6):
   ```

2. **SwiGLU**:
   ```python
   class SwiGLU(nn.Module):
       """SwiGLU activation function"""
       def __init__(self, dim):
   ```

3. **RotaryEmbedding**:
   ```python
   class RotaryEmbedding(nn.Module):
       """Rotary position embeddings (RoPE)"""
       def __init__(self, dim):
   ```

4. **MLPMixer**:
   ```python
   class MLPMixer(nn.Module):
       """
       MLP applied on sequence dimension (not self-attention)
       For Sudoku: operates on L=81 dimension
       """
       def __init__(self, seq_len, hidden_dim):
           # Hardcoded: seq_len=81 for Sudoku
   ```

#### 3.2: Network Block
Implement 2-layer network as specified:
```python
class NetworkBlock(nn.Module):
    """
    2-layer network block (hardcoded: num_layers=2)
    Each layer:
    1. RMSNorm
    2. MLPMixer (sequence mixing on length dimension)
    3. RMSNorm
    4. SwiGLU MLP (channel mixing)

    No bias anywhere

    Hardcoded parameters:
    - num_layers = 2
    - hidden_size = 512
    - context_length = 81
    """
    def __init__(self):
        # All parameters hardcoded
```

#### 3.3: Embeddings
```python
class InputEmbedding(nn.Module):
    """
    Input embedding: vocab_size -> hidden_size
    Additional position embedding [1, 81, 512] (Page 11)

    Hardcoded:
    - vocab_size = 10
    - hidden_size = 512
    - context_length = 81
    """

class OutputHead(nn.Module):
    """Output head: hidden_size -> vocab_size"""

class QHead(nn.Module):
    """Q head for halting: hidden_size -> 1"""
```

**Deliverables**:
- model.py with all layer implementations

**Success Criteria**: All components can be instantiated and forward pass works

---

### Phase 4: TRM Model Implementation
**Goal**: Implement the complete TRM model as shown in Figure 3 and Algorithm 3

**Tasks**:

#### 4.1: Core TRM Model (model.py)
Following Algorithm 3 (Figure 3, Page 5):

```python
class TRM(nn.Module):
    """
    Tiny Recursive Model for Sudoku

    All hyperparameters hardcoded:
    - hidden_size = 512
    - num_layers = 2
    - n_recursions = 6
    - T_cycles = 3
    - context_length = 81
    - vocab_size = 10
    """

    def __init__(self):
        super().__init__()
        # Hardcoded parameters
        self.hidden_size = 512
        self.n = 6  # latent recursions
        self.T = 3  # deep recursion cycles

        # Initialize embeddings, network, heads
        self.input_embedding = InputEmbedding()
        self.network = NetworkBlock()
        self.output_head = OutputHead()
        self.q_head = QHead()

        # Learnable initial states [1, 81, 512]
        self.y_init = nn.Parameter(torch.randn(1, 81, 512))
        self.z_init = nn.Parameter(torch.randn(1, 81, 512))

    def latent_recursion(self, x, y, z):
        """
        Perform n=6 latent reasoning steps, then update answer

        for i in range(6):
            z = net(x, y, z)  # x present: update z
        y = net(y, z)         # x absent: update y
        return y, z
        """

    def deep_recursion(self, x, y, z):
        """
        Perform T=3 deep recursion cycles

        # T-1=2 times without gradients
        with torch.no_grad():
            for j in range(2):
                y, z = self.latent_recursion(x, y, z)

        # Once with gradients
        y, z = self.latent_recursion(x, y, z)

        # Detach and get predictions
        y_detached = y.detach()
        z_detached = z.detach()
        y_hat = self.output_head(y)
        q_hat = self.q_head(y)

        return (y_detached, z_detached), y_hat, q_hat
        """

    def forward(self, x_input):
        """
        Main forward pass for one supervision step

        1. Embed input: x = input_embedding(x_input)
        2. Initialize: y, z from parameters (broadcast to batch)
        3. Call deep_recursion
        4. Return (y, z), y_hat, q_hat
        """
```

**Key specifications from paper**:
- Single network distinguishes tasks by input: net(x,y,z) vs net(y,z)
- n = 6: latent recursions per cycle
- T = 3: deep recursion cycles (2 no-grad, 1 with grad)
- All hyperparameters hardcoded in __init__

**Deliverables**:
- Complete TRM model in model.py

**Success Criteria**: Model can perform forward pass with correct output shapes

---

### Phase 5: Loss Functions
**Goal**: Implement the exact loss functions used in training

**Tasks**:

#### 5.1: Loss Implementation (losses.py)
Following Algorithm 3 (Figure 3, Page 5):

```python
import torch
import torch.nn.functional as F

def prediction_loss(y_hat, y_true):
    """
    Softmax cross-entropy loss
    y_hat: [B, L, vocab_size] logits
    y_true: [B, L] target tokens
    """
    B, L, V = y_hat.shape
    return F.cross_entropy(y_hat.view(B*L, V), y_true.view(B*L))

def halting_loss(q_hat, y_hat, y_true):
    """
    Binary cross-entropy for halting prediction
    Target: whether prediction equals ground truth

    q_hat: [B, 1] halting logit
    y_hat: [B, L, vocab_size] prediction logits
    y_true: [B, L] ground truth
    """
    # Check if prediction matches truth (all tokens correct)
    pred = y_hat.argmax(dim=-1)  # [B, L]
    target = (pred == y_true).all(dim=-1).float()  # [B]
    return F.binary_cross_entropy_with_logits(q_hat.squeeze(-1), target)

def compute_loss(y_hat, y_true, q_hat):
    """
    Combined loss (Algorithm 3)
    """
    loss = prediction_loss(y_hat, y_true)
    loss += halting_loss(q_hat, y_hat, y_true)
    return loss
```

**Deliverables**:
- losses.py with all loss functions

**Success Criteria**: Loss functions return correct scalar values

---

### Phase 6: Training Loop with Deep Supervision
**Goal**: Implement the training loop as in Algorithm 3

**Tasks**:

#### 6.1: EMA Implementation (train.py)
```python
class EMA:
    """
    Exponential Moving Average of model parameters

    Hardcoded:
    - decay = 0.999
    """
    def __init__(self, model):
        self.decay = 0.999
        self.shadow = {}
        for name, param in model.named_parameters():
            self.shadow[name] = param.data.clone()

    def update(self, model):
        """Update shadow parameters"""
        for name, param in model.named_parameters():
            self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * param.data

    def apply_shadow(self, model):
        """Apply shadow parameters to model"""

    def restore(self, model):
        """Restore original parameters"""
```

#### 6.2: Training Script (train.py)
Following Algorithm 3 exactly (Figure 3, Page 5):

```python
def train():
    """
    Main training function

    Hardcoded hyperparameters:
    - learning_rate = 1e-4
    - weight_decay = 1.0
    - beta1 = 0.9
    - beta2 = 0.95
    - warmup_iterations = 2000
    - max_epochs = 60000
    - max_supervision_steps = 16
    - batch_size = 768 (in dataset)
    """

    # Initialize model
    model = TRM().cuda()

    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        betas=(0.9, 0.95),
        weight_decay=1.0
    )

    # Learning rate warmup scheduler
    def lr_lambda(step):
        if step < 2000:
            return step / 2000
        return 1.0
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Initialize EMA
    ema = EMA(model)

    # Load data
    train_loader, test_loader = get_dataloaders('data/train.txt', 'data/test.txt')

    # Training loop
    for epoch in range(60000):
        for x_input, y_true in train_loader:
            x_input = x_input.cuda()
            y_true = y_true.cuda()

            # Deep supervision loop (Algorithm 3)
            y = model.y_init.expand(x_input.size(0), -1, -1)
            z = model.z_init.expand(x_input.size(0), -1, -1)

            for step in range(16):  # max_supervision_steps
                x = model.input_embedding(x_input)
                (y, z), y_hat, q_hat = model.deep_recursion(x, y, z)

                loss = compute_loss(y_hat, y_true, q_hat)

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()

                # Update EMA
                ema.update(model)

                # ACT early-stopping
                if q_hat.mean() > 0:
                    break

        # Periodic evaluation and checkpointing
        if epoch % 1000 == 0:
            # Save checkpoint
            # Evaluate on test set
```

**Deliverables**:
- train.py with complete training loop
- EMA class
- Learning rate scheduler
- Checkpoint saving

**Success Criteria**: Training runs without errors and loss decreases

---

### Phase 7: Evaluation
**Goal**: Implement test-time evaluation exactly as described

**Tasks**:

#### 7.1: Evaluation Script (eval.py)
```python
def evaluate(model, test_loader):
    """
    Test-time evaluation (Section 2.5, Page 8)

    - Use full N_sup=16 steps (no early stopping)
    - Use EMA weights
    - Compute accuracy: % of exactly correct Sudoku solutions

    Hardcoded:
    - max_supervision_steps = 16
    """
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for x_input, y_true in test_loader:
            x_input = x_input.cuda()
            y_true = y_true.cuda()

            # Initialize
            y = model.y_init.expand(x_input.size(0), -1, -1)
            z = model.z_init.expand(x_input.size(0), -1, -1)

            # Run full 16 supervision steps
            for step in range(16):
                x = model.input_embedding(x_input)
                (y, z), y_hat, q_hat = model.deep_recursion(x, y, z)

            # Check if prediction matches ground truth
            pred = y_hat.argmax(dim=-1)
            correct += (pred == y_true).all(dim=-1).sum().item()
            total += y_true.size(0)

    accuracy = 100.0 * correct / total
    print(f'Test Accuracy: {accuracy:.1f}%')
    return accuracy

if __name__ == '__main__':
    # Load model and EMA weights
    # Load test data
    # Run evaluation
```

**Deliverables**:
- eval.py with evaluation function

**Success Criteria**: Evaluation runs on test set and reports accuracy

---

## Implementation Order Summary

1. **Phase 1**: Project setup (requirements, README, .gitignore)
2. **Phase 2**: Dataset (loading, augmentation) - user provides data files
3. **Phase 3**: Core components (RMSNorm, SwiGLU, RoPE, MLPMixer, NetworkBlock)
4. **Phase 4**: TRM model (latent_recursion, deep_recursion, forward)
5. **Phase 5**: Loss functions (prediction loss, halting loss)
6. **Phase 6**: Training loop (deep supervision, EMA, optimizer)
7. **Phase 7**: Evaluation (test-time inference, metrics)

---

## Key Implementation Rules

### Strict Paper Adherence
1. **No deviations from paper specifications**
2. **No additional features or improvements**
3. **All hyperparameters hardcoded from Page 11**
4. **Follow Algorithm 3 (Figure 3) exactly**
5. **Implement only TRM-MLP variant for Sudoku** (Section 4.5, Table 1)

### What NOT to Implement
- Config files (YAML, JSON, etc.)
- Config classes or objects
- Self-attention (not used for Sudoku per Section 4.5)
- HRM comparison models (only TRM)
- Other datasets (only Sudoku-Extreme)
- Experimental features not in paper
- Complex nested directory structures
- Visualization tools (not mentioned in paper)

### Critical Details from Paper
1. **Single network shared for z and y updates** (Section 4.3)
2. **Back-propagate through full n+1=7 recursions** (Section 4.1)
3. **No 1-step gradient approximation** (Section 4.1)
4. **EMA prevents collapse** (Section 4.7)
5. **ACT uses only halting loss, not continue loss** (Section 4.6)
6. **MLP-Mixer for Sudoku, not self-attention** (Section 4.5)
7. **2 layers, not 4** (Section 4.4, Table 1)
8. **All hyperparameters hardcoded where used** (no config system)

---

## Expected Outcomes

### Target Metrics (From Table 1, Page 5)
- **Test accuracy**: 87.4%
- **Parameters**: 5M
- **Effective depth**: 42 layers
- **Forward passes per optimization step**: 1

### Comparison to HRM (From Table 1)
- HRM: 55.0% accuracy, 27M parameters
- TRM-MLP (Ours): 87.4% accuracy, 5M parameters

---

## File Organization

All code in flat structure:
- **model.py**: All architecture (layers, embeddings, TRM model)
- **dataset.py**: Data loading and augmentation
- **losses.py**: Loss functions
- **train.py**: Training script with EMA and deep supervision
- **eval.py**: Evaluation script
- **requirements.txt**: Dependencies
- **README.md**: Documentation

User provides data files in `data/` directory.

---


## References

All implementation details are derived from:
- **Paper**: arXiv:2510.04871v1 - "Less is More: Recursive Reasoning with Tiny Networks"
- **Key sections**:
  - Section 2.1: Architecture from HRM
  - Section 4: TRM improvements
  - Algorithm 3 (Figure 3, Page 5): Pseudocode
  - Table 1 (Page 5): Ablation study
  - Page 11: Hyperparameters and setup
  - Page 8, Section 5: Dataset specifications

---

## Document Status

**Created**: 2025-11-05
**Status**: Final - flat structure, hardcoded configs, user provides data
**Next Step**: Begin Phase 1 (Project Setup)
