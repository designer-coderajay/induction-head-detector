"""
Deeper Analysis of Induction Heads
==================================

Now that we've identified the induction heads, let's:
1. Visualize the attention patterns more clearly
2. Test ablation - what happens when we remove them?
3. Find the previous-token heads they compose with
4. Verify the circuit causally

Run this after running induction_detector.py
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from transformer_lens import HookedTransformer


def load_model():
    """Load GPT-2 Small."""
    print("Loading model...")
    model = HookedTransformer.from_pretrained(
        "gpt2-small",
        center_unembed=True,
        center_writing_weights=True,
        fold_ln=True,
    )
    return model


# =============================================================================
# ANALYSIS 1: Visualize what induction heads actually attend to
# =============================================================================

def visualize_induction_on_real_text(model):
    """
    See how induction heads behave on actual repeated text,
    not just random tokens.
    """
    print("\n" + "="*60)
    print("ANALYSIS 1: Induction on Real Text")
    print("="*60)
    
    # A sentence with repeated names
    text = "The wizard Harry Potter met Ron. Harry"
    
    tokens = model.to_tokens(text)
    str_tokens = model.to_str_tokens(text)
    
    print(f"Input: {text}")
    print(f"Tokens: {str_tokens}")
    
    # Run and cache
    with torch.no_grad():
        _, cache = model.run_with_cache(tokens)
    
    # Get attention pattern for the known induction head (L5H5)
    layer, head = 5, 5
    attn = cache[f"blocks.{layer}.attn.hook_pattern"][0, head].cpu().numpy()
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(attn, cmap='Blues')
    
    # Label with actual tokens
    ax.set_xticks(range(len(str_tokens)))
    ax.set_yticks(range(len(str_tokens)))
    ax.set_xticklabels(str_tokens, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(str_tokens, fontsize=9)
    
    ax.set_xlabel('Source (Key)', fontsize=12)
    ax.set_ylabel('Destination (Query)', fontsize=12)
    ax.set_title(f'Layer {layer} Head {head} Attention\n"{text}"', fontsize=14)
    
    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig('induction_real_text.png', dpi=150)
    print("Saved: induction_real_text.png")
    
    # Find where "Harry" appears
    harry_positions = [i for i, t in enumerate(str_tokens) if 'Harry' in t]
    if len(harry_positions) >= 2:
        second_harry = harry_positions[-1]
        print(f"\nAt the second 'Harry' (position {second_harry}):")
        print(f"Attention distribution: {attn[second_harry]}")
        print(f"Max attention to position: {np.argmax(attn[second_harry])} ({str_tokens[np.argmax(attn[second_harry])]})")


# =============================================================================
# ANALYSIS 2: Ablation Study - Remove induction heads and measure impact
# =============================================================================

def ablation_study(model):
    """
    What happens to the model's predictions when we remove induction heads?
    """
    print("\n" + "="*60)
    print("ANALYSIS 2: Ablation Study")
    print("="*60)
    
    # Test case: repeated pattern
    text = "Harry Potter is a wizard. Harry"
    tokens = model.to_tokens(text)
    
    # Get clean logits
    with torch.no_grad():
        clean_logits = model(tokens)
    
    # What does the model predict after "Harry"?
    last_token_logits = clean_logits[0, -1]
    top_predictions = torch.topk(last_token_logits, 10)
    
    print(f"\nInput: '{text}'")
    print("\nClean model top predictions for next token:")
    for i, (logit, idx) in enumerate(zip(top_predictions.values, top_predictions.indices)):
        token = model.to_string(idx.item())
        print(f"  {i+1}. '{token}' (logit: {logit.item():.2f})")
    
    # Now ablate the top induction head (L5H5)
    def ablate_head_hook(attn_result, hook):
        # attn_result shape: [batch, seq, n_heads, d_head]
        attn_result[:, :, 5, :] = 0  # Zero out head 5
        return attn_result
    
    # Run with ablation
    with torch.no_grad():
        ablated_logits = model.run_with_hooks(
            tokens,
            fwd_hooks=[(f"blocks.5.attn.hook_result", ablate_head_hook)]
        )
    
    last_token_logits_ablated = ablated_logits[0, -1]
    top_predictions_ablated = torch.topk(last_token_logits_ablated, 10)
    
    print("\nAfter ablating L5H5 (top induction head):")
    for i, (logit, idx) in enumerate(zip(top_predictions_ablated.values, top_predictions_ablated.indices)):
        token = model.to_string(idx.item())
        print(f"  {i+1}. '{token}' (logit: {logit.item():.2f})")
    
    # Check if "Potter" dropped in ranking
    potter_token = model.to_tokens(" Potter")[0, 0]
    clean_potter_logit = clean_logits[0, -1, potter_token].item()
    ablated_potter_logit = ablated_logits[0, -1, potter_token].item()
    
    print(f"\n' Potter' logit: {clean_potter_logit:.2f} → {ablated_potter_logit:.2f}")
    print(f"Change: {ablated_potter_logit - clean_potter_logit:.2f}")


# =============================================================================
# ANALYSIS 3: Find Previous-Token Heads (the other half of the circuit)
# =============================================================================

def find_previous_token_heads(model):
    """
    Previous-token heads attend to position i-1.
    Let's find them in the early layers.
    """
    print("\n" + "="*60)
    print("ANALYSIS 3: Finding Previous-Token Heads")
    print("="*60)
    
    # Use a simple sequence
    text = "A B C D E F G H I J"
    tokens = model.to_tokens(text)
    
    with torch.no_grad():
        _, cache = model.run_with_cache(tokens)
    
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    seq_len = tokens.shape[1]
    
    # For each head, measure how much it attends to position i-1
    prev_token_scores = np.zeros((n_layers, n_heads))
    
    for layer in range(n_layers):
        attn = cache[f"blocks.{layer}.attn.hook_pattern"][0].cpu().numpy()
        
        for head in range(n_heads):
            # For positions 1 to seq_len-1, check attention to i-1
            scores = []
            for i in range(1, seq_len):
                scores.append(attn[head, i, i-1])
            prev_token_scores[layer, head] = np.mean(scores)
    
    # Find strong previous-token heads
    print("\nPrevious-Token Heads (attend to position i-1):")
    print("-" * 40)
    
    candidates = []
    for layer in range(n_layers):
        for head in range(n_heads):
            score = prev_token_scores[layer, head]
            if score > 0.3:  # Threshold for prev-token behavior
                candidates.append((layer, head, score))
    
    candidates.sort(key=lambda x: x[2], reverse=True)
    for layer, head, score in candidates[:10]:
        print(f"  Layer {layer:2d}, Head {head:2d}: score = {score:.4f}")
    
    # Plot heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(prev_token_scores, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
    ax.set_xlabel('Head Index')
    ax.set_ylabel('Layer Index')
    ax.set_title('Previous-Token Head Scores\n(Higher = attends more to position i-1)')
    ax.set_xticks(range(n_heads))
    ax.set_yticks(range(n_layers))
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig('previous_token_heads.png', dpi=150)
    print("\nSaved: previous_token_heads.png")
    
    return candidates


# =============================================================================
# ANALYSIS 4: K-Composition Scores
# =============================================================================

def compute_composition_scores(model, prev_token_heads, induction_heads):
    """
    Measure how much induction heads "read from" previous-token heads
    via K-composition.
    """
    print("\n" + "="*60)
    print("ANALYSIS 4: K-Composition Scores")
    print("="*60)
    
    print("\nK-composition: Does the induction head's Key circuit")
    print("read from the previous-token head's Output?")
    print()
    
    results = []
    
    for (pt_layer, pt_head, _) in prev_token_heads[:5]:
        for (ind_layer, ind_head, _) in induction_heads[:5]:
            # Skip if prev-token head is not before induction head
            if pt_layer >= ind_layer:
                continue
            
            # W_O from previous-token head: [d_head, d_model]
            W_O = model.W_O[pt_layer, pt_head]
            
            # W_K from induction head: [d_model, d_head]
            W_K = model.W_K[ind_layer, ind_head]
            
            # Composition: W_K @ W_O gives [d_head, d_head]
            composition = W_K @ W_O
            score = torch.norm(composition).item()
            
            results.append((pt_layer, pt_head, ind_layer, ind_head, score))
    
    # Sort by composition score
    results.sort(key=lambda x: x[4], reverse=True)
    
    print("Top K-composition pairs (prev-token → induction):")
    print("-" * 50)
    for pt_l, pt_h, ind_l, ind_h, score in results[:10]:
        print(f"  L{pt_l}H{pt_h} → L{ind_l}H{ind_h}: {score:.4f}")
    
    return results


# =============================================================================
# MAIN
# =============================================================================

def main():
    model = load_model()
    
    # Analysis 1: Real text visualization
    visualize_induction_on_real_text(model)
    
    # Analysis 2: Ablation
    ablation_study(model)
    
    # Analysis 3: Find previous-token heads
    prev_token_heads = find_previous_token_heads(model)
    
    # Known induction heads from our detection
    induction_heads = [
        (5, 5, 0.93),
        (6, 9, 0.91),
        (7, 10, 0.91),
        (5, 1, 0.91),
        (7, 2, 0.83),
    ]
    
    # Analysis 4: Composition scores
    compute_composition_scores(model, prev_token_heads, induction_heads)
    
    print("\n" + "="*60)
    print("ALL ANALYSES COMPLETE")
    print("="*60)
    print("\nGenerated files:")
    print("  - induction_real_text.png")
    print("  - previous_token_heads.png")


if __name__ == "__main__":
    main()
