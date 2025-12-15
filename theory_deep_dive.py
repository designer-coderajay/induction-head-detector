"""
Induction Heads: A Deep Dive for Thesis Research
=================================================

This script provides a thorough educational walkthrough of induction heads,
going beyond the basic detection to explain WHY the circuit works and
HOW to think about it mathematically.

This is the theory you need for your thesis work with GPT-2 models.

Author: Ajay
Date: December 2025
"""

# =============================================================================
# PART 1: THE ATTENTION MECHANISM REFRESHER
# =============================================================================

"""
Before diving into induction heads, let's be crystal clear about how
attention works, because the induction circuit exploits specific properties.

ATTENTION EQUATION:
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

For a single head in a transformer:
    
    1. Q = X @ W_Q    (Queries: "what am I looking for?")
    2. K = X @ W_K    (Keys: "what do I contain?")  
    3. V = X @ W_V    (Values: "what info do I pass if attended to?")
    4. scores = Q @ K^T / sqrt(d_k)    (How much does each position attend to each other?)
    5. attn = softmax(scores)          (Normalize to probability distribution)
    6. output = attn @ V               (Weighted sum of values)

KEY INSIGHT FOR INDUCTION HEADS:
--------------------------------
The QK circuit determines WHERE attention goes (the pattern).
The OV circuit determines WHAT information gets moved.

These are largely independent! A head can have:
- Strong induction QK pattern (attending to the right place)
- Strong copying OV circuit (copying whatever it attends to)

Induction heads need both.
"""

# =============================================================================
# PART 2: THE RESIDUAL STREAM PICTURE
# =============================================================================

"""
TransformerLens and modern mech interp use the "residual stream" picture.

Instead of thinking about layers sequentially:
    x → Layer1 → h1 → Layer2 → h2 → ...

Think of a continuous stream that heads READ from and WRITE to:

    residual[0] = embed(tokens)
    
    for layer in range(n_layers):
        for head in range(n_heads):
            residual += head[layer, head].forward(residual)  # Read + Write
        residual += mlp[layer].forward(residual)             # Read + Write
    
    output = unembed(residual[-1])

KEY INSIGHT:
Each attention head can read information written by ANY previous component
and write information for ANY future component to read.

This is how the induction circuit works across layers:
- Previous token head writes "previous token info" to stream
- Induction head reads that info to decide where to attend
"""

# =============================================================================
# PART 3: THE INDUCTION CIRCUIT IN DETAIL
# =============================================================================

"""
Let's trace through EXACTLY how induction works for [A][B]...[A] → [B]

Setup: Consider the sequence "Harry Potter is a wizard. Harry"
       We want the model to predict "Potter" after the second "Harry"

Position labels: [0: "Harry"] [1: "Potter"] [2: "is"] ... [n: "Harry"]

STEP 1: Previous Token Head (Layer L, earlier in the model)
---------------------------------------------------------
This head attends to the previous position and copies token identity.

At position 1 ("Potter"):
    - QK circuit: Queries "what's at position-1?"
    - Attends to position 0 ("Harry")  
    - OV circuit: Writes "I follow Harry" into the residual stream at position 1

At position 2 ("is"):
    - Attends to position 1 ("Potter")
    - Writes "I follow Potter" into residual stream at position 2

And so on for every position...

After this head runs, the residual stream at each position contains:
"Here's what token was BEFORE me"

STEP 2: Induction Head (Layer L+k, later in the model)
------------------------------------------------------
This head uses the "previous token" information to find matches.

At position n (the second "Harry"):
    - Current token embedding says "I am Harry"
    - QK circuit: Match current token against "previous token" info in earlier positions
    - Position 1 has "I follow Harry" - MATCH!
    - Attends strongly to position 1
    - OV circuit: Copies whatever is at position 1 ("Potter")
    - Output: Boost "Potter" in predictions

The key mathematical trick:
    Q_induction ∝ embed(current_token)
    K_induction ∝ W_prev_OV @ embed(previous_token)
    
    When current_token = A and the key position followed A before,
    the dot product Q·K is high, so attention is high.

This is called K-COMPOSITION: The induction head's keys attend based on
what a previous head wrote, not just the raw token embedding.
"""

# =============================================================================
# PART 4: MATHEMATICAL FORMALIZATION
# =============================================================================

"""
Let's formalize this with actual equations.

Notation:
- x_i = embedding of token at position i
- h^{(L)}_i = residual stream at position i after layer L
- A^{(L,H)}_{ij} = attention from position i to position j for head H in layer L

PREVIOUS TOKEN HEAD (Layer 0, Head P):
    A^{(0,P)}_{ij} = softmax_j(x_i @ W_Q^P @ (W_K^P)^T @ x_j)
    
    For a previous token head:
    A^{(0,P)}_{i, i-1} ≈ 1  (attend to previous position)
    
    Output at position i:
    o^{(0,P)}_i = A^{(0,P)}_{i,:} @ X @ W_V^P @ W_O^P
                ≈ x_{i-1} @ W_V^P @ W_O^P
                
    So h^{(0)}_i ≈ x_i + x_{i-1} @ W_V^P @ W_O^P
    (Contains both current token AND info about previous token)

INDUCTION HEAD (Layer L, Head I):
    The key insight is that the query-key matching happens in a space
    where tokens are compared with "what came before them":
    
    Q^{(L,I)}_i = h^{(L-1)}_i @ W_Q^I
    K^{(L,I)}_j = h^{(L-1)}_j @ W_K^I
    
    Because h^{(L-1)}_j contains previous-token info:
    K^{(L,I)}_j ∝ (x_j + x_{j-1} @ W_V^P @ W_O^P) @ W_K^I
    
    The induction head's W_Q^I and W_K^I are learned so that:
    Q^I_i · K^I_j is HIGH when x_i matches x_{j-1}
    
    This means: attend to positions j where the PREVIOUS token matches current token!
    If current token is A and position j-1 was A, attend to position j.
    
    Then the OV circuit copies token at position j (which is B) to output.

This is the full circuit: [A][B]...[A] → attend to B → predict B
"""

# =============================================================================
# PART 5: WHY THE INDUCTION SCORE WORKS
# =============================================================================

"""
Now the induction score makes perfect sense!

For a repeated sequence [r1, r2, ..., r50, r1, r2, ..., r50]:

Position 51 is r1 (same as position 0)
    → Induction head should attend to position 1 (what followed position 0)
    → Induction target = 51 - 50 + 1 = 2? NO WAIT

Let me recalculate this properly:
    - Position 50 is r1 (first token of second repetition)
    - The previous occurrence of r1 was at position 0
    - What came after position 0? Position 1 has r2
    - So the induction target for position 50 is position 1
    
Actually, let's be more careful:
    seq_len = 50
    For position i >= seq_len (in second half):
        - Current token = token at position (i - seq_len)
        - Previous occurrence was at position (i - seq_len)
        - What came after? Position (i - seq_len + 1)
        - So induction_target = i - seq_len + 1
    
    Examples with seq_len=50:
        Position 50: induction_target = 50 - 50 + 1 = 1
        Position 51: induction_target = 51 - 50 + 1 = 2
        Position 99: induction_target = 99 - 50 + 1 = 50

The induction score is:
    mean(attention[i, i - seq_len + 1]) for i in [seq_len, 2*seq_len)

A perfect induction head: score = 1.0 (all attention to induction target)
Random attention: score ≈ 1/seq_len ≈ 0.02 (uniform over all positions)
Actual induction heads: score > 0.4 (strong but not perfect)
"""

# =============================================================================
# PART 6: DETECTING VS MECHANISTICALLY VERIFYING
# =============================================================================

"""
IMPORTANT DISTINCTION FOR YOUR THESIS:

DETECTION (what this project does):
- Uses the induction score as a PROXY for induction head behavior
- Fast, scalable, good for surveys across many models
- Limitation: High score doesn't PROVE it's mechanistically an induction head

MECHANISTIC VERIFICATION (what research papers do):
- Trace the actual circuit: Which previous token head composes with which induction head?
- Use activation patching: Does intervening on the previous token head break induction?
- Analyze weight matrices: Do W_Q and W_K have the right structure?
- This is harder but provides ground truth

For your thesis, you might want to:
1. Use detection to identify candidate induction heads (this project)
2. Pick top candidates and mechanistically verify them
3. Study how these heads behave on your specific task

TransformerLens provides tools for all of this:
- cache["blocks.L.attn.hook_q"] - Query vectors
- cache["blocks.L.attn.hook_k"] - Key vectors  
- cache["blocks.L.attn.hook_pattern"] - Attention patterns
- model.W_Q[L, H] - Query weight matrix
- model.W_K[L, H] - Key weight matrix
- model.W_V[L, H] - Value weight matrix
- model.W_O[L, H] - Output weight matrix
"""

# =============================================================================
# PART 7: CODE EXAMPLES FOR DEEPER ANALYSIS
# =============================================================================

def demonstrate_k_composition():
    """
    Example: How to detect if two heads form an induction circuit via K-composition.
    
    K-composition means: Head B's keys depend on Head A's output.
    
    The composition score measures how much Head B's key space
    aligns with Head A's output space.
    """
    code = '''
# K-Composition Score Calculation
# Measures: How much does head B "read" from head A?

import torch
from transformer_lens import HookedTransformer

model = HookedTransformer.from_pretrained("gpt2-small")

# Get weight matrices
# W_O: output projection [d_model, d_head]
# W_K: key projection [d_model, d_head]

layer_a, head_a = 0, 2  # Candidate previous token head
layer_b, head_b = 5, 1  # Candidate induction head

# Head A's output space
W_O_a = model.W_O[layer_a, head_a]  # [d_model, d_head]

# Head B's key space
W_K_b = model.W_K[layer_b, head_b]  # [d_head, d_model]

# K-composition: How much does B's key projection align with A's output?
# Compute the Frobenius norm of the composition
composition = W_K_b @ W_O_a  # [d_head, d_head]
composition_score = torch.norm(composition).item()

# Compare to random baseline
random_baseline = torch.norm(torch.randn_like(composition)).item()

print(f"K-composition score: {composition_score:.4f}")
print(f"Random baseline: {random_baseline:.4f}")
print(f"Ratio: {composition_score / random_baseline:.2f}x")
'''
    print(code)


def demonstrate_activation_patching():
    """
    Example: How to use activation patching to verify causal importance.
    
    If we patch in corrupted previous-token-head outputs,
    does the induction head break?
    """
    code = '''
# Activation Patching for Causal Verification

import torch
from transformer_lens import HookedTransformer

model = HookedTransformer.from_pretrained("gpt2-small")

# Create clean and corrupted inputs
clean_input = "Harry Potter is a wizard. Harry"
corrupt_input = "Sally Potter is a wizard. Sally"  # Different name

# Get clean cache
_, clean_cache = model.run_with_cache(clean_input)

# Get corrupted cache  
_, corrupt_cache = model.run_with_cache(corrupt_input)

# Define a hook that patches in corrupted activations
def patch_hook(activation, hook, layer, head):
    # Replace the clean activation with corrupted one
    return corrupt_cache[hook.name]

# Run model with patch on the previous token head
layer_prev, head_prev = 0, 2

with model.hooks([(f"blocks.{layer_prev}.attn.hook_result", 
                   lambda act, hook: patch_hook(act, hook, layer_prev, head_prev))]):
    patched_logits = model(clean_input)

# Compare to clean logits
clean_logits = model(clean_input)

# If induction circuit is causal, patching should change the prediction
# from "Potter" to something else
'''
    print(code)


def print_theory_summary():
    """Print a concise summary of the theory."""
    summary = """
╔══════════════════════════════════════════════════════════════════╗
║              INDUCTION HEADS: THEORY SUMMARY                     ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  THE PATTERN:  [A][B] ... [A] → predicts [B]                    ║
║                                                                  ║
║  THE CIRCUIT:                                                    ║
║    Layer L:   Previous Token Head                                ║
║               - Attends to position i-1                          ║
║               - Writes "token at i-1" to residual stream         ║
║                                                                  ║
║    Layer L+k: Induction Head                                     ║
║               - QK: Match current token with "previous token"    ║
║               - Finds j where token[j-1] = current token         ║
║               - OV: Copies token[j] to output                    ║
║                                                                  ║
║  KEY CONCEPTS:                                                   ║
║    • K-composition: Induction head keys read prev-token output   ║
║    • QK circuit: Determines WHERE to attend                      ║
║    • OV circuit: Determines WHAT to copy                         ║
║    • Residual stream: Shared memory all heads read/write         ║
║                                                                  ║
║  INDUCTION SCORE:                                                ║
║    For repeated sequence [r1...r50, r1...r50]:                  ║
║    Score = mean attention to position (i - seq_len + 1)          ║
║    for positions i in second half                                ║
║                                                                  ║
║    Score > 0.4: Likely induction head                           ║
║    Score < 0.2: Not an induction head                           ║
║                                                                  ║
║  GPT-2 SMALL KNOWN INDUCTION HEADS:                             ║
║    • Layer 5, Head 1 (strongest)                                 ║
║    • Layer 5, Head 5                                             ║
║    • Layer 6, Head 9                                             ║
║    • Several others in layers 5-8                                ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
"""
    print(summary)


if __name__ == "__main__":
    print_theory_summary()
    
    print("\n" + "="*70)
    print("EXAMPLE: K-Composition Detection Code")
    print("="*70)
    demonstrate_k_composition()
    
    print("\n" + "="*70)
    print("EXAMPLE: Activation Patching for Causal Verification")
    print("="*70)
    demonstrate_activation_patching()
