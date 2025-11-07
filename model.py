"""
TRM (Tiny Recursive Model) Core Architecture Components

Implementation of the TRM model as described in:
"Less is More: Recursive Reasoning with Tiny Networks" (arXiv:2510.04871v1)
Author: Alexia Jolicoeur-Martineau

This module implements the fundamental building blocks:
- RMSNorm: Root Mean Square Layer Normalization
- RotaryEmbedding: Rotary Position Embeddings (RoPE)
- SwiGLU: SwiGLU activation function
- MLPMixer: MLP applied on sequence dimension
- NetworkBlock: 2-layer network with sequence and channel mixing
- InputEmbedding: Token + position embedding
- OutputHead: Projection to vocabulary
- QHead: Halting probability prediction

All hyperparameters are hardcoded as specified in the paper (Page 11):
- hidden_size = 512
- context_length = 81 (9x9 Sudoku grid)
- vocab_size = 11 (tokens 0-10: PAD + 0-9)
- num_layers = 2
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.

    As specified in Section 2.1 of the paper (from HRM).
    Normalizes activations using RMS instead of mean and variance.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        """
        Args:
            dim: Feature dimension to normalize
            eps: Small constant for numerical stability
        """
        super().__init__()
        self.eps = eps
        # Learnable scale parameter
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape [..., dim]

        Returns:
            Normalized tensor of same shape as input
        """
        # Compute RMS: sqrt(mean(x^2))
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        # Normalize and scale
        return self.weight * (x / rms)


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embeddings (RoPE).

    As specified in Section 2.1 of the paper (from HRM).
    Encodes position information through rotation in complex plane.
    """

    def __init__(self, dim: int, base: int = 10000):
        """
        Args:
            dim: Feature dimension (must be even)
            base: Base for frequency computation
        """
        super().__init__()
        self.dim = dim

        # Compute frequency for each dimension pair
        # inv_freq shape: [dim // 2]
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply rotary embeddings to input.

        Args:
            x: Input tensor of shape [batch, seq_len, dim]

        Returns:
            Tensor with rotary embeddings applied, same shape as input
        """
        batch_size, seq_len, _ = x.shape

        # Create position indices: [seq_len]
        position = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)

        # Compute frequencies: [seq_len, dim // 2]
        freqs = torch.outer(position, self.inv_freq)

        # Compute cos and sin for each frequency
        # Shape: [seq_len, dim // 2]
        cos_freqs = freqs.cos()
        sin_freqs = freqs.sin()

        # Rotate pairs: for each pair (x[2i], x[2i+1]), apply 2D rotation
        # Split into even and odd indices
        x_even = x[..., 0::2]  # [batch, seq_len, dim//2]
        x_odd = x[..., 1::2]   # [batch, seq_len, dim//2]

        # Apply rotation
        # [cos*x_even - sin*x_odd, sin*x_even + cos*x_odd]
        cos_part = cos_freqs.unsqueeze(0)  # [1, seq_len, dim//2]
        sin_part = sin_freqs.unsqueeze(0)  # [1, seq_len, dim//2]

        rotated_even = x_even * cos_part - x_odd * sin_part
        rotated_odd = x_even * sin_part + x_odd * cos_part

        # Interleave back
        rotated = torch.zeros_like(x)
        rotated[..., 0::2] = rotated_even
        rotated[..., 1::2] = rotated_odd

        return rotated


class SwiGLU(nn.Module):
    """
    SwiGLU activation function.

    As specified in Section 2.1 of the paper (from HRM).
    Combines Swish (SiLU) activation with Gated Linear Unit.

    Formula: SwiGLU(x) = Swish(xW) ⊙ (xV)
    where ⊙ is element-wise multiplication.
    """

    def __init__(self, dim: int, hidden_dim: int = None, bias: bool = False):
        """
        Args:
            dim: Input dimension
            hidden_dim: Hidden dimension (defaults to 4 * dim, standard FFN expansion)
            bias: Whether to use bias (False as specified in paper)
        """
        super().__init__()
        if hidden_dim is None:
            hidden_dim = 4 * dim

        # Two projections: one for gate, one for value
        # No bias as specified in paper Section 2.1
        self.w = nn.Linear(dim, hidden_dim, bias=bias)
        self.v = nn.Linear(dim, hidden_dim, bias=bias)
        self.output = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape [..., dim]

        Returns:
            Activated tensor of same shape as input
        """
        # Apply SiLU (Swish) activation to gate
        gate = F.silu(self.w(x))
        # Element-wise multiply with value projection
        hidden = gate * self.v(x)
        # Project back to input dimension
        return self.output(hidden)


class MLPMixer(nn.Module):
    """
    MLP-Mixer layer for sequence mixing.

    As specified in Section 4.5 for Sudoku-Extreme (no self-attention).
    Applies MLP on the sequence dimension (not the channel dimension).

    For Sudoku: operates on L=81 positions.
    """

    def __init__(self, seq_len: int, expansion_factor: int = 4, bias: bool = False):
        """
        Args:
            seq_len: Sequence length (81 for Sudoku)
            hidden_dim: Hidden dimension (512 for TRM)
            expansion_factor: Expansion factor for hidden layer
            bias: Whether to use bias (False as specified in paper)
        """
        super().__init__()
        expanded_dim = expansion_factor * seq_len

        # MLP that operates on sequence dimension
        # No bias as specified in paper
        self.fc1 = nn.Linear(seq_len, expanded_dim, bias=bias)
        self.fc2 = nn.Linear(expanded_dim, seq_len, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape [batch, seq_len, hidden_dim]

        Returns:
            Mixed tensor of same shape as input
        """
        # Transpose to [batch, hidden_dim, seq_len] to apply MLP on sequence dim
        x = x.transpose(1, 2)

        # Apply MLP with GELU activation
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)

        # Transpose back to [batch, seq_len, hidden_dim]
        return x.transpose(1, 2)


class NetworkBlock(nn.Module):
    """
    2-layer network block for TRM.

    As specified in Section 4.4 and Table 1 (TRM uses 2 layers, not 4 like HRM).

    Each layer consists of:
    1. RMSNorm
    2. MLPMixer (sequence mixing on length dimension)
    3. RMSNorm
    4. SwiGLU MLP (channel mixing)

    All hyperparameters hardcoded as specified in paper:
    - num_layers = 2
    - hidden_size = 512
    - context_length = 81

    No bias anywhere (Section 2.1).
    """

    def __init__(self):
        """
        Initialize 2-layer network block with hardcoded hyperparameters.
        """
        super().__init__()

        # Hardcoded hyperparameters from Table 1, Page 11
        self.hidden_size = 512
        self.num_layers = 2
        self.seq_len = 81  # 9x9 Sudoku grid

        # Create layers
        self.layers = nn.ModuleList([
            self._create_layer() for _ in range(self.num_layers)
        ])

    def _create_layer(self):
        """Create a single layer with sequence and channel mixing."""
        return nn.ModuleDict({
            'norm1': RMSNorm(self.hidden_size),
            'mixer': MLPMixer(self.seq_len),
            'norm2': RMSNorm(self.hidden_size),
            'mlp': SwiGLU(self.hidden_size),
        })

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through 2-layer network.

        Args:
            x: Input tensor of shape [batch, seq_len, hidden_size]

        Returns:
            Output tensor of same shape as input
        """
        for layer in self.layers:
            # Sequence mixing with residual connection
            x = x + layer['mixer'](layer['norm1'](x))

            # Channel mixing with residual connection
            x = x + layer['mlp'](layer['norm2'](x))

        return x


class InputEmbedding(nn.Module):
    """
    Input embedding for TRM.

    Maps input tokens to hidden dimension and adds position embeddings.
    As specified in Page 11: "Additional embedding of shape [0, 1, D] added to input"

    All hyperparameters hardcoded:
    - hidden_size = 512
    - context_length = 81
    """

    def __init__(self, vocab_size):
        """Initialize input embedding with hardcoded hyperparameters.
        :param vocab_size:
        """
        super().__init__()

        # Hardcoded hyperparameters from Page 11
        self.vocab_size = vocab_size
        self.hidden_size = 512
        self.context_length = 81  # 9x9 grid

        # Token embedding with HRM-style scaled initialization
        # std = 1 / sqrt(hidden_size) for numerical stability (matches HRM implementation)
        self.token_embedding = nn.Embedding(self.vocab_size, self.hidden_size)
        embed_init_std = 1.0 / (self.hidden_size ** 0.5)  # ≈ 0.044
        nn.init.trunc_normal_(self.token_embedding.weight, std=embed_init_std)

        # Learnable position embedding [1, 81, 512]
        # "Additional embedding of shape [0, 1, D] added to input" (Page 11)
        # Scaled initialization for numerical stability
        self.position_embedding = nn.Parameter(
            torch.empty(1, self.context_length, self.hidden_size)
        )
        nn.init.trunc_normal_(self.position_embedding, std=embed_init_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Embed input tokens and add position embeddings.

        Args:
            x: Input tokens of shape [batch, seq_len] with values in [0, 10]

        Returns:
            Embedded tensor of shape [batch, seq_len, hidden_size]
        """
        # Embed tokens: [batch, seq_len] -> [batch, seq_len, hidden_size]
        token_emb = self.token_embedding(x)

        # Add position embedding (broadcasted across batch)
        return token_emb + self.position_embedding


class OutputHead(nn.Module):
    """
    Output head for TRM.

    Maps hidden representations to vocabulary logits.

    Hardcoded parameters:
    - hidden_size = 512
    """

    def __init__(self, vocab_size):
        """Initialize output head with hardcoded hyperparameters.
        :param vocab_size:
        """
        super().__init__()

        # Hardcoded hyperparameters
        self.hidden_size = 512
        self.vocab_size = vocab_size

        # No bias as specified in paper Section 2.1
        self.proj = nn.Linear(self.hidden_size, self.vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project hidden states to vocabulary logits.

        Args:
            x: Hidden states of shape [batch, seq_len, hidden_size]

        Returns:
            Logits of shape [batch, seq_len, vocab_size]
        """
        return self.proj(x)


class QHead(nn.Module):
    """
    Q head for halting probability prediction (ACT).

    As specified in Section 4.6 and Algorithm 3.
    Predicts whether the model should halt (solution is correct).

    Hardcoded parameters:
    - hidden_size = 512
    - output_dim = 1 (binary halting decision)
    """

    def __init__(self):
        """Initialize Q head with hardcoded hyperparameters."""
        super().__init__()

        # Hardcoded hyperparameters
        self.hidden_size = 512

        # No bias as specified in paper Section 2.1
        self.proj = nn.Linear(self.hidden_size, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict halting probability from hidden states.

        Args:
            x: Hidden states of shape [batch, seq_len, hidden_size]

        Returns:
            Halting logits of shape [batch, 1]
        """
        # Pool over sequence dimension (mean pooling)
        pooled = x.mean(dim=1)  # [batch, hidden_size]

        # Project to single logit
        return self.proj(pooled)  # [batch, 1]


class TRM(nn.Module):
    """
    Tiny Recursive Model for Sudoku.

    Complete TRM implementation following Algorithm 3 (Figure 3, Page 5) of:
    "Less is More: Recursive Reasoning with Tiny Networks" (arXiv:2510.04871v1)

    Architecture:
    - Input embedding: f_I maps tokens to hidden states
    - Single 2-layer network: shared for both z and y updates
    - Output head: f_O maps hidden states to vocabulary logits
    - Q head: predicts halting probability

    Recursive process:
    - Latent recursion: z ← net(x, y, z) repeated n=6 times, then y ← net(y, z)
    - Deep recursion: T=3 cycles (2 without gradients, 1 with gradients)

    All hyperparameters hardcoded (Table 1, Page 11):
    - hidden_size = 512
    - num_layers = 2
    - n_recursions = 6
    - T_cycles = 3
    - context_length = 81
    - vocab_size = 11
    """

    def __init__(
            self,
            vocab_size=11,  # tokens 0-10 (PAD + 0-9)
            context_length=81  # 9x9 Sudoku grid
    ):
        """Initialize TRM model with hardcoded hyperparameters."""
        super().__init__()
        self.context_length = context_length
        self.vocab_size = vocab_size

        # Hardcoded hyperparameters from Table 1, Page 11
        self.hidden_size = 512
        self.n = 6  # latent recursions per cycle
        self.T = 3  # deep recursion cycles

        # Initialize embeddings, network, heads
        self.input_embedding = InputEmbedding(self.vocab_size)
        self.network = NetworkBlock()
        self.output_head = OutputHead(self.vocab_size)
        self.q_head = QHead()

        # Fixed initial states [1, 81, 512] (non-learnable buffers, HRM-style)
        # Initialized with truncated normal (std=1.0) following HRM implementation
        # These are broadcast to batch size during forward pass
        y_init_tensor = torch.empty(1, self.context_length, self.hidden_size)
        z_init_tensor = torch.empty(1, self.context_length, self.hidden_size)
        nn.init.trunc_normal_(y_init_tensor, std=1.0)
        nn.init.trunc_normal_(z_init_tensor, std=1.0)
        self.register_buffer('y_init', y_init_tensor, persistent=True)
        self.register_buffer('z_init', z_init_tensor, persistent=True)

    def latent_recursion(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Perform n=6 latent reasoning steps, then update answer.

        Following Algorithm 3:
        - For i in range(n): z = net(x + y + z)  # x present: update z
        - y = net(y + z)                          # x absent: update y

        The single network distinguishes between tasks by the input it receives.

        Args:
            x: Input embeddings [batch, 81, 512]
            y: Current answer state [batch, 81, 512]
            z: Latent reasoning state [batch, 81, 512]

        Returns:
            Tuple of (updated_y, updated_z), both [batch, 81, 512]
        """
        # Latent reasoning: update z n=6 times with x present
        for _ in range(self.n):
            # Sum x, y, z element-wise (matching paper's ⊕ symbol)
            z_input = x + y + z  # [batch, 81, 512]
            # Update z through network
            z = self.network(z_input)  # [batch, 81, 512]

        # Answer update: update y once with x absent
        # Sum y, z element-wise (no x)
        y_input = y + z  # [batch, 81, 512]
        # Update y through network
        y = self.network(y_input)  # [batch, 81, 512]

        return y, z

    def deep_recursion(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            z: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Perform T=3 deep recursion cycles.

        Following Algorithm 3:
        - T-1=2 times without gradients
        - 1 time with gradients
        - Detach states after final cycle
        - Get predictions from final states

        Args:
            x: Input embeddings [batch, 81, 512]
            y: Initial answer state [batch, 81, 512]
            z: Initial reasoning state [batch, 81, 512]

        Returns:
            Tuple of:
            - (y_detached, z_detached): Detached states for next step
            - y_hat: Prediction logits [batch, 81, vocab_size]
            - q_hat: Halting logit [batch, 1]
        """
        # T-1=2 cycles without gradients
        with torch.no_grad():
            for _ in range(self.T - 1):
                y, z = self.latent_recursion(x, y, z)

        # Final cycle with gradients
        y, z = self.latent_recursion(x, y, z)

        # Detach states to prevent gradient accumulation across supervision steps
        y_detached = y.detach()
        z_detached = z.detach()

        # Get predictions from final states (before detachment)
        y_hat = self.output_head(y)  # [batch, 81, vocab_size]
        q_hat = self.q_head(y)       # [batch, 1]

        return (y_detached, z_detached), y_hat, q_hat

    def forward(
        self,
        x_input: torch.Tensor,
        y: torch.Tensor | None = None,
        z: torch.Tensor | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Main forward pass for one supervision step.

        Following Algorithm 3:
        1. Embed input tokens
        2. Initialize or reuse states
        3. Perform deep recursion
        4. Return states and predictions

        Supports two modes:
        - **Inference mode** (y=None, z=None): Initializes fresh states from learnable parameters
        - **Training mode** (y, z provided): Reuses states from previous supervision step

        Args:
            x_input: Input token indices [batch, seq_len] with values in [0, 9]
            y: Optional pre-initialized state [batch, 81, 512]. If None, uses learnable y_init
            z: Optional pre-initialized state [batch, 81, 512]. If None, uses learnable z_init

        Returns:
            Tuple of:
            - (y, z): Detached states for next supervision step [batch, 81, 512] each
            - y_hat: Prediction logits [batch, 81, vocab_size]
            - q_hat: Halting logit [batch, 1]
        """
        batch_size = x_input.size(0)

        # Embed input tokens
        x = self.input_embedding(x_input)  # [batch, 81, 512]

        # Initialize states from learnable parameters or reuse provided states
        if y is None:
            y = self.y_init.expand(batch_size, -1, -1)  # [batch, 81, 512]
        if z is None:
            z = self.z_init.expand(batch_size, -1, -1)  # [batch, 81, 512]

        # Perform deep recursion
        (y, z), y_hat, q_hat = self.deep_recursion(x, y, z)

        return (y, z), y_hat, q_hat
