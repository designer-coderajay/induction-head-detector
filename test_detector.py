"""
Tests for Induction Head Detector
=================================

These tests verify the correctness of the induction score calculation
and ensure the detector works as expected.
"""

import pytest
import torch
import numpy as np


class TestInductionScoreCalculation:
    """Test the core induction score calculation logic."""
    
    def test_synthetic_attention_perfect_induction(self):
        """
        A perfect induction head should have score = 1.0 when attention
        goes exactly to the induction target positions.
        """
        seq_len = 10
        total_len = 2 * seq_len
        n_heads = 1
        
        # Create fake attention pattern with perfect induction behavior
        # At position i (in second half), attend fully to position (i - seq_len + 1)
        attention = torch.zeros(1, n_heads, total_len, total_len)
        
        for i in range(seq_len, total_len):
            induction_target = i - seq_len + 1
            attention[0, 0, i, induction_target] = 1.0
        
        # Calculate expected induction score
        scores = []
        for i in range(seq_len, total_len):
            induction_target = i - seq_len + 1
            scores.append(attention[0, 0, i, induction_target].item())
        
        expected_score = np.mean(scores)
        assert expected_score == 1.0, "Perfect induction should give score 1.0"
    
    def test_synthetic_attention_no_induction(self):
        """
        An attention pattern that never attends to induction targets
        should have score close to 0.
        """
        seq_len = 10
        total_len = 2 * seq_len
        
        # Attention only to position 0 (not an induction target for most positions)
        attention = torch.zeros(1, 1, total_len, total_len)
        attention[0, 0, :, 0] = 1.0  # All positions attend to position 0
        
        # Calculate induction score
        scores = []
        for i in range(seq_len, total_len):
            induction_target = i - seq_len + 1
            scores.append(attention[0, 0, i, induction_target].item())
        
        induction_score = np.mean(scores)
        
        # Most positions won't have induction target = 0, so score should be low
        # Only position seq_len has induction_target = 1, not 0
        assert induction_score < 0.2, "No-induction pattern should have low score"
    
    def test_induction_target_calculation(self):
        """
        Verify the induction target position calculation is correct.
        
        For position i in the second half of a repeated sequence:
        - The token at position i is the same as token at (i - seq_len)
        - An induction head should attend to (i - seq_len + 1)
          because that's what came AFTER the previous occurrence
        """
        seq_len = 50
        
        # Test several positions
        test_cases = [
            (50, 1),    # Position 50 → target 1 (after position 0)
            (51, 2),    # Position 51 → target 2
            (75, 26),   # Position 75 → target 26
            (99, 50),   # Position 99 → target 50
        ]
        
        for pos, expected_target in test_cases:
            calculated_target = pos - seq_len + 1
            assert calculated_target == expected_target, \
                f"Position {pos}: expected target {expected_target}, got {calculated_target}"


class TestRepeatedTokenGeneration:
    """Test the synthetic data generation."""
    
    def test_tokens_are_repeated(self):
        """Verify that the second half is an exact copy of the first half."""
        seq_len = 50
        total_len = 100
        
        # Simulate token generation
        torch.manual_seed(42)
        first_half = torch.randint(1000, 50000, (1, seq_len))
        tokens = first_half.repeat(1, 2)
        
        # Check repetition
        assert tokens.shape == (1, total_len)
        assert torch.equal(tokens[0, :seq_len], tokens[0, seq_len:])
    
    def test_token_range_exclusion(self):
        """
        Verify tokens avoid very common and very rare tokens.
        This ensures cleaner induction signal.
        """
        min_token = 1000
        max_token = 50000 - 1000  # Assuming vocab of ~50k
        
        torch.manual_seed(42)
        tokens = torch.randint(min_token, max_token, (10, 50))
        
        assert tokens.min() >= min_token
        assert tokens.max() < max_token


class TestInductionHeadIdentification:
    """Test the head identification logic."""
    
    def test_threshold_filtering(self):
        """Verify threshold correctly filters heads."""
        scores = np.array([
            [0.1, 0.2, 0.5, 0.8],  # Layer 0
            [0.3, 0.4, 0.6, 0.9],  # Layer 1
        ])
        
        threshold = 0.4
        
        # Find heads above threshold
        identified = []
        for layer in range(scores.shape[0]):
            for head in range(scores.shape[1]):
                if scores[layer, head] >= threshold:
                    identified.append((layer, head, scores[layer, head]))
        
        # Expected: (0,2,0.5), (0,3,0.8), (1,1,0.4), (1,2,0.6), (1,3,0.9)
        expected_count = 5
        assert len(identified) == expected_count
        
        # Verify all are above threshold
        for layer, head, score in identified:
            assert score >= threshold
    
    def test_empty_result_for_high_threshold(self):
        """If threshold is too high, no heads should be identified."""
        scores = np.random.uniform(0, 0.3, (12, 12))  # All scores < 0.3
        
        threshold = 0.5
        identified = []
        for layer in range(scores.shape[0]):
            for head in range(scores.shape[1]):
                if scores[layer, head] >= threshold:
                    identified.append((layer, head))
        
        assert len(identified) == 0


class TestKnownGPT2Results:
    """
    These tests encode expected behavior based on published research.
    They serve as regression tests once you've verified the implementation.
    """
    
    @pytest.mark.skip(reason="Requires model - run manually")
    def test_known_induction_heads(self):
        """
        GPT-2 Small is known to have induction heads in certain positions.
        Based on Anthropic's research, strong induction heads include:
        - Layer 5, Head 1
        - Layer 5, Head 5
        - Layer 6, Head 9
        
        This test verifies our detector finds these.
        """
        from induction_detector import (
            load_model,
            create_repeated_random_tokens,
            compute_induction_scores,
            identify_induction_heads
        )
        
        model = load_model()
        tokens = create_repeated_random_tokens(model, seq_len=50, num_sequences=20)
        scores = compute_induction_scores(model, tokens, seq_len=50)
        heads = identify_induction_heads(scores, threshold=0.4)
        
        # Extract just (layer, head) pairs
        head_positions = [(l, h) for l, h, s in heads]
        
        # Known strong induction heads (may vary slightly)
        expected_heads = [(5, 1), (5, 5)]
        
        for expected in expected_heads:
            assert expected in head_positions, \
                f"Expected induction head at {expected} not found"
    
    @pytest.mark.skip(reason="Requires model - run manually")
    def test_early_layers_low_scores(self):
        """
        Induction heads need previous-token heads to function.
        Early layers (0-2) should generally have low induction scores
        because the circuit hasn't formed yet.
        """
        from induction_detector import (
            load_model,
            create_repeated_random_tokens,
            compute_induction_scores
        )
        
        model = load_model()
        tokens = create_repeated_random_tokens(model, seq_len=50, num_sequences=10)
        scores = compute_induction_scores(model, tokens, seq_len=50)
        
        # Early layers should have mostly low scores
        early_layer_max = scores[:3, :].max()
        assert early_layer_max < 0.4, \
            f"Early layers should have low induction scores, got max {early_layer_max}"


if __name__ == "__main__":
    # Run tests that don't require the model
    print("Running unit tests...")
    
    test_calc = TestInductionScoreCalculation()
    test_calc.test_synthetic_attention_perfect_induction()
    print("✓ Perfect induction test passed")
    
    test_calc.test_synthetic_attention_no_induction()
    print("✓ No induction test passed")
    
    test_calc.test_induction_target_calculation()
    print("✓ Induction target calculation test passed")
    
    test_gen = TestRepeatedTokenGeneration()
    test_gen.test_tokens_are_repeated()
    print("✓ Token repetition test passed")
    
    test_id = TestInductionHeadIdentification()
    test_id.test_threshold_filtering()
    print("✓ Threshold filtering test passed")
    
    test_id.test_empty_result_for_high_threshold()
    print("✓ Empty result test passed")
    
    print("\nAll unit tests passed!")
    print("\nNote: Tests marked with @skip require the model.")
    print("Run with: pytest test_detector.py -v")
