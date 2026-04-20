"""Unit tests for RUBIE hierarchical Beta-Binomial model."""

import pytest
from rubie.model import compute_posterior, prob_above_threshold, apply_antibiogram_decay


class TestConjugatePosterior:
    def test_no_local_data_returns_prior(self):
        result = compute_posterior("E. coli", "ceftriaxone", 10.0, 2.0, 0, 0)
        assert result.posterior_alpha == 10.0
        assert result.posterior_beta == 2.0
        assert abs(result.posterior_mean - 10.0 / 12.0) < 1e-10

    def test_large_local_data_dominates(self):
        result = compute_posterior("E. coli", "ceftriaxone", 5.0, 5.0, 1000, 1000)
        assert result.posterior_mean > 0.99
        assert result.cri_lower > 0.98

    def test_conjugate_update_formula(self):
        result = compute_posterior("S. aureus", "vancomycin", 8.0, 2.0, 20, 15)
        assert result.posterior_alpha == 8.0 + 15
        assert result.posterior_beta == 2.0 + 5

    def test_prior_weight_no_data(self):
        result = compute_posterior("E. coli", "ceftriaxone", 10.0, 2.0, 0, 0)
        assert abs(result.prior_weight - 1.0) < 1e-10

    def test_prior_weight_decreases_with_data(self):
        r10 = compute_posterior("E. coli", "ceftriaxone", 5.0, 5.0, 10, 8)
        r100 = compute_posterior("E. coli", "ceftriaxone", 5.0, 5.0, 100, 80)
        r1000 = compute_posterior("E. coli", "ceftriaxone", 5.0, 5.0, 1000, 800)
        assert r10.prior_weight > r100.prior_weight > r1000.prior_weight
        assert r1000.prior_weight < 0.01

    def test_credible_interval_contains_mean(self):
        result = compute_posterior("E. coli", "ceftriaxone", 5.0, 5.0, 30, 25)
        assert result.cri_lower < result.posterior_mean < result.cri_upper

    def test_credible_interval_narrows_with_data(self):
        r10 = compute_posterior("E. coli", "ceftriaxone", 5.0, 5.0, 10, 8)
        r100 = compute_posterior("E. coli", "ceftriaxone", 5.0, 5.0, 100, 80)
        assert (r100.cri_upper - r100.cri_lower) < (r10.cri_upper - r10.cri_lower)

    def test_shrinkage_toward_prior(self):
        result = compute_posterior("E. coli", "ceftriaxone", 18.0, 2.0, 10, 5)
        assert 0.5 < result.posterior_mean < 0.9

    def test_negative_n_raises(self):
        with pytest.raises(ValueError):
            compute_posterior("E. coli", "ceftriaxone", 5.0, 5.0, -1, 0)

    def test_k_exceeds_n_raises(self):
        with pytest.raises(ValueError):
            compute_posterior("E. coli", "ceftriaxone", 5.0, 5.0, 10, 11)

    def test_zero_prior_raises(self):
        with pytest.raises(ValueError):
            compute_posterior("E. coli", "ceftriaxone", 0.0, 5.0, 10, 5)


class TestProbAboveThreshold:
    def test_high_susceptibility(self):
        post = compute_posterior("E. coli", "ceftriaxone", 90.0, 10.0, 0, 0)
        assert prob_above_threshold(post, 0.80) > 0.95

    def test_low_susceptibility(self):
        post = compute_posterior("E. coli", "ceftriaxone", 3.0, 7.0, 0, 0)
        assert prob_above_threshold(post, 0.80) < 0.05

    def test_threshold_monotonicity(self):
        post = compute_posterior("E. coli", "ceftriaxone", 10.0, 3.0, 0, 0)
        p80 = prob_above_threshold(post, 0.80)
        p90 = prob_above_threshold(post, 0.90)
        p95 = prob_above_threshold(post, 0.95)
        assert p80 > p90 > p95


class TestAntibiogramDecay:
    def test_no_decay_at_zero_age(self):
        assert apply_antibiogram_decay(100, 80, 0) == (100, 80)

    def test_half_at_twelve_months(self):
        n, k = apply_antibiogram_decay(100, 80, 12)
        assert n == 50
        assert k == 40

    def test_quarter_at_twentyfour_months(self):
        n, k = apply_antibiogram_decay(100, 80, 24)
        assert n == 25
        assert k == 20
