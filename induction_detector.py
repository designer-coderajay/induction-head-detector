"""
Induction Head Detector for GPT-2 Small
========================================

This script detects "induction heads" in GPT-2 Small using TransformerLens.

WHAT ARE INDUCTION HEADS?
-------------------------
Induction heads implement an in-context learning algorithm that completes patterns:
    [A][B]...[A] → predicts [B]

For example: "Harry Potter... Harry" → predicts "Potter"

The mechanism requires TWO attention heads working together:
1. Previous Token Head (Layer L): Writes "what came before me" into the residual stream
2. Induction Head (Layer L+k): Finds previous occurrences of current token by matching
against "previous token" info, then copies what came AFTER that occurrence

HOW WE DETECT THEM:
------------------
1. Create a repeated random sequence: [r1, r2, ..., r50, r1, r2, ..., r50]
2. Run the model and cache attention patterns
3. For each head, measure: at position i in the second half, how much attention
   goes to position (i - seq_len + 1), which is the "induction target"
4. Average this across all positions = "induction score"

High induction score = head exhibits induction behavior

GPT-2 Small Architecture:
- 12 layers (0-11)
- 12 attention heads per layer (0-11)
- 768 hidden dimension
- 64 head dimension (768/12)

Author: Ajay (ML Portfolio Project)
References:
- "In-context Learning and Induction Heads" (Anthropic, 2022)
- TransformerLens documentation
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional
import warnings

# Suppress some common warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)


def load_model():
    """
    Load GPT-2 Small using TransformerLens.

    TransformerLens wraps models in a "HookedTransformer" that lets us:
    - Access any internal activation
    - Cache activations during forward passes
    - Hook into computations for interventions

    Returns:
        HookedTransformer: The loaded GPT-2 Small model
    """
    from transformer_lens import HookedTransformer

    print("Loading GPT-2 Small...")
    model = HookedTransformer.from_pretrained(
        "gpt2-small",
        center_unembed=True,      # Center the unembedding matrix (helps interpretability)
        center_writing_weights=True,  # Center attention output weights
        fold_ln=True,              # Fold LayerNorm into adjacent weights
        refactor_factored_attn_matrices=True,  # Decompose attention into QK and OV circuits
    )

    # Move to appropriate device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    print(f"Model loaded on {device}")
    print(f"Architecture: {model.cfg.n_layers} layers, {model.cfg.n_heads} heads per layer")
    print(f"Hidden dim: {model.cfg.d_model}, Head dim: {model.cfg.d_head}")

    return model


def create_repeated_random_tokens(
    model,
    seq_len: int = 50,
    num_repeats: int = 2,
    num_sequences: int = 10,
    seed: int = 42
) -> torch.Tensor:
    """
    Create synthetic dataset of repeated random token sequences.

    WHY REPEATED SEQUENCES?
    ----------------------
    Induction heads are designed to complete patterns like [A][B]...[A] → [B]

    By creating sequences like [r1, r2, ..., r50, r1, r2, ..., r50], we give
    the induction heads a clear opportunity to exhibit their behavior.

    At position 51 (second r1), a true induction head should attend to position 2
    (what came after the first r1, which was r2) to predict r2.

    Args:
        model: The HookedTransformer model (need tokenizer info)
        seq_len: Length of the base sequence to repeat
        num_repeats: How many times to repeat the sequence
        num_sequences: How many different random sequences to generate
        seed: Random seed for reproducibility

    Returns:
        torch.Tensor: Shape [num_sequences, seq_len * num_repeats]
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Get vocab size, excluding special tokens
    vocab_size = model.cfg.d_vocab

    # Exclude very common and very rare tokens for cleaner signal
    # Common tokens (like punctuation) might have learned patterns
    # Rare tokens might have undertrained embeddings
    # We'll use tokens from index 1000 to vocab_size - 1000
    min_token = 1000
    max_token = vocab_size - 1000

    # Generate random tokens
    random_tokens = torch.randint(
        min_token,
        max_token,
        (num_sequences, seq_len),
        dtype=torch.long
    )

    # Repeat the sequence
    # [r1, r2, ..., r50] → [r1, r2, ..., r50, r1, r2, ..., r50]
    repeated_tokens = random_tokens.repeat(1, num_repeats)

    # Move to model's device
    repeated_tokens = repeated_tokens.to(model.cfg.device)

    print(f"Created {num_sequences} sequences of length {seq_len * num_repeats}")
    print(f"Base sequence length: {seq_len}, repeated {num_repeats}x")

    return repeated_tokens


def compute_induction_scores(
    model,
    tokens: torch.Tensor,
    seq_len: int = 50
) -> np.ndarray:
    """
    Compute induction scores for every attention head.

    THE INDUCTION SCORE CALCULATION:
    --------------------------------
    For a repeated sequence [r1, ..., r50, r1, ..., r50]:

    At position i in the SECOND half of the sequence (i >= seq_len):
        - The current token is the same as token at position (i - seq_len)
        - If this head is an induction head, it should attend to position (i - seq_len + 1)
          because that's what came AFTER the previous occurrence

    The induction score for a head is the average attention it pays to these
    "induction target" positions across all tokens in the repeated section.

    Mathematically:
        induction_score[layer, head] = mean(attention[i, i - seq_len + 1])
        for i in range(seq_len, 2*seq_len)

    Args:
        model: The HookedTransformer model
        tokens: Token sequences, shape [batch, seq_len * 2]
        seq_len: Length of the base (non-repeated) sequence

    Returns:
        np.ndarray: Induction scores, shape [n_layers, n_heads]
    """
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads

    # Initialize scores array
    induction_scores = np.zeros((n_layers, n_heads))

    print("Running model and caching attention patterns...")

    # Run model with cache to store all attention patterns
    # The cache stores activations at various points in the forward pass
    with torch.no_grad():
        _, cache = model.run_with_cache(tokens)

    print("Computing induction scores for each head...")

    # For each layer and head, compute the induction score
    for layer in range(n_layers):
        # Get attention patterns for this layer
        # Shape: [batch, n_heads, seq_len*2, seq_len*2]
        # attention[b, h, dest, src] = attention from position dest to position src
        attn_pattern = cache[f"blocks.{layer}.attn.hook_pattern"]

        for head in range(n_heads):
            # Extract this head's attention pattern
            # Shape: [batch, seq_len*2, seq_len*2]
            head_pattern = attn_pattern[:, head, :, :]

            # Compute induction score:
            # For positions in the second half (seq_len to 2*seq_len - 1),
            # measure attention to the "induction target" position

            scores = []
            for i in range(seq_len, 2 * seq_len):
                # At position i, the induction target is (i - seq_len + 1)
                # This is the token that followed the previous occurrence
                induction_target = i - seq_len + 1

                # Get attention from position i to the induction target
                # Average across batch
                attn_to_target = head_pattern[:, i, induction_target].mean().item()
                scores.append(attn_to_target)

            # Average across all positions in the second half
            induction_scores[layer, head] = np.mean(scores)

    print(f"Computed induction scores for {n_layers * n_heads} heads")

    return induction_scores


def identify_induction_heads(
    scores: np.ndarray,
    threshold: float = 0.4
) -> list:
    """
    Identify heads with high induction scores.

    Empirically, induction heads in GPT-2 Small tend to have scores > 0.4,
    while non-induction heads are typically < 0.2.

    Args:
        scores: Induction scores, shape [n_layers, n_heads]
        threshold: Score threshold for classifying as induction head

    Returns:
        list: List of (layer, head, score) tuples for identified induction heads
    """
    induction_heads = []

    n_layers, n_heads = scores.shape
    for layer in range(n_layers):
        for head in range(n_heads):
            if scores[layer, head] >= threshold:
                induction_heads.append((layer, head, scores[layer, head]))

    # Sort by score descending
    induction_heads.sort(key=lambda x: x[2], reverse=True)

    return induction_heads


def plot_induction_heatmap(
    scores: np.ndarray,
    identified_heads: list,
    save_path: str = "induction_heatmap.png"
) -> None:
    """
    Create a 12x12 heatmap visualization of induction scores.

    This is the "Senior Constraint" visualization that shows at a glance:
    - Which heads have high induction scores
    - Which layers contain induction heads
    - The distribution of induction behavior across the model

    Args:
        scores: Induction scores, shape [n_layers, n_heads]
        identified_heads: List of (layer, head, score) tuples
        save_path: Where to save the plot
    """
    fig, ax = plt.subplots(figsize=(12, 10))

    # Create heatmap
    # Note: We transpose so X=Head, Y=Layer (as specified in requirements)
    im = ax.imshow(scores, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Induction Score', fontsize=12)

    # Set axis labels
    ax.set_xlabel('Head Index', fontsize=14)
    ax.set_ylabel('Layer Index', fontsize=14)
    ax.set_title('Induction Head Detection in GPT-2 Small\n(Higher = More Induction-like)', fontsize=16)

    # Set ticks
    n_layers, n_heads = scores.shape
    ax.set_xticks(range(n_heads))
    ax.set_yticks(range(n_layers))
    ax.set_xticklabels(range(n_heads))
    ax.set_yticklabels(range(n_layers))

    # Add grid
    ax.set_xticks(np.arange(-0.5, n_heads, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_layers, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=0.5)

    # Add score values in each cell
    for layer in range(n_layers):
        for head in range(n_heads):
            score = scores[layer, head]
            # Use white text for high scores (dark background)
            text_color = 'white' if score > 0.5 else 'black'
            ax.text(head, layer, f'{score:.2f}', ha='center', va='center',
                   fontsize=7, color=text_color)

    # Highlight identified induction heads with borders
    for layer, head, score in identified_heads:
        rect = plt.Rectangle((head - 0.5, layer - 0.5), 1, 1,
                             fill=False, edgecolor='blue', linewidth=3)
        ax.add_patch(rect)

    # Add legend for the blue border
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='none', edgecolor='blue', linewidth=3,
                            label=f'Induction Head (score ≥ 0.4)')]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Heatmap saved to {save_path}")

    return fig


def plot_attention_pattern(
    model,
    tokens: torch.Tensor,
    layer: int,
    head: int,
    save_path: str = "attention_pattern.png"
) -> None:
    """
    Visualize the attention pattern of a specific head on a sequence.

    This helps understand what the induction head is actually doing:
    - We expect to see strong diagonal patterns in the second half
    - Specifically, attending to (position - seq_len + 1)

    Args:
        model: The HookedTransformer model
        tokens: Token sequence, shape [1, seq_len*2]
        layer: Layer index
        head: Head index
        save_path: Where to save the plot
    """
    with torch.no_grad():
        _, cache = model.run_with_cache(tokens[:1])  # Just use first sequence

    # Get attention pattern
    attn_pattern = cache[f"blocks.{layer}.attn.hook_pattern"][0, head].cpu().numpy()

    fig, ax = plt.subplots(figsize=(12, 10))

    im = ax.imshow(attn_pattern, cmap='Blues')
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax.set_xlabel('Source Position (Key)', fontsize=12)
    ax.set_ylabel('Destination Position (Query)', fontsize=12)
    ax.set_title(f'Attention Pattern: Layer {layer}, Head {head}', fontsize=14)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Attention pattern saved to {save_path}")


def main():
    """
    Main function to run the induction head detection.

    Steps:
    1. Load GPT-2 Small
    2. Create synthetic repeated token sequences
    3. Run model and cache attention patterns
    4. Compute induction scores for all heads
    5. Identify induction heads
    6. Visualize results as 12x12 heatmap
    """
    print("=" * 60)
    print("INDUCTION HEAD DETECTOR FOR GPT-2 SMALL")
    print("=" * 60)
    print()

    # Step 1: Load model
    model = load_model()
    print()

    # Step 2: Create synthetic dataset
    seq_len = 50  # Base sequence length
    num_sequences = 20  # Number of different sequences to average over
    tokens = create_repeated_random_tokens(
        model,
        seq_len=seq_len,
        num_repeats=2,
        num_sequences=num_sequences,
        seed=42
    )
    print()

    # Step 3 & 4: Run model and compute induction scores
    induction_scores = compute_induction_scores(model, tokens, seq_len)
    print()

    # Step 5: Identify induction heads
    threshold = 0.4
    induction_heads = identify_induction_heads(induction_scores, threshold)

    print(f"Found {len(induction_heads)} induction heads (threshold = {threshold}):")
    print("-" * 40)
    for layer, head, score in induction_heads:
        print(f"  Layer {layer:2d}, Head {head:2d}: score = {score:.4f}")
    print()

    # Print some statistics
    print("Score Statistics:")
    print(f"  Min:  {induction_scores.min():.4f}")
    print(f"  Max:  {induction_scores.max():.4f}")
    print(f"  Mean: {induction_scores.mean():.4f}")
    print(f"  Std:  {induction_scores.std():.4f}")
    print()

    # Step 6: Create visualization
    print("Generating visualizations...")
    fig = plot_induction_heatmap(induction_scores, induction_heads, "induction_heatmap.png")

    # Also plot attention pattern of the top induction head
    if induction_heads:
        top_layer, top_head, top_score = induction_heads[0]
        print(f"\nPlotting attention pattern for top induction head (L{top_layer}H{top_head})...")
        plot_attention_pattern(model, tokens, top_layer, top_head, "top_induction_head_attention.png")

    print()
    print("=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)

    # Return results for further analysis
    return {
        'model': model,
        'tokens': tokens,
        'induction_scores': induction_scores,
        'induction_heads': induction_heads
    }


if __name__ == "__main__":
    results = main()
