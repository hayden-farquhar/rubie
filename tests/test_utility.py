"""Unit tests for RUBIE utility ranking."""

from rubie.model import compute_posterior
from rubie.utility import rank_regimens, load_utility_config, load_syndrome_config, load_priors
from rubie.adjustments import sigmoid_susceptibility_utility


class TestSigmoidUtility:
    def test_above_threshold_high_utility(self):
        assert sigmoid_susceptibility_utility(0.95, threshold=0.80) > 0.95

    def test_below_threshold_low_utility(self):
        assert sigmoid_susceptibility_utility(0.65, threshold=0.80) < 0.05

    def test_at_threshold_half_utility(self):
        u = sigmoid_susceptibility_utility(0.80, threshold=0.80)
        assert abs(u - 0.5) < 0.01

    def test_monotonically_increasing(self):
        u1 = sigmoid_susceptibility_utility(0.70)
        u2 = sigmoid_susceptibility_utility(0.80)
        u3 = sigmoid_susceptibility_utility(0.90)
        assert u1 < u2 < u3


class TestRankRegimens:
    def test_ranking_returns_results(self):
        priors = load_priors()
        posteriors = {}
        syndrome_config = load_syndrome_config()
        syndrome = syndrome_config["syndromes"]["uti_pyelonephritis"]
        pathogens = syndrome["common_pathogens"]

        all_drugs = set()
        for reg in syndrome["candidate_regimens"]:
            all_drugs.update(reg["drugs"])

        for pe in pathogens:
            species = pe["species"]
            for drug in all_drugs:
                key = f"{species}__{drug}"
                if key in priors:
                    p = priors[key]
                    if p["alpha_effective"] > 0 and p["beta_effective"] > 0:
                        posteriors[key] = compute_posterior(
                            species, drug, p["alpha_effective"], p["beta_effective"], 0, 0,
                        )

        ranking = rank_regimens("uti_pyelonephritis", posteriors, [])
        assert len(ranking) > 0
        assert ranking[0].total_utility >= ranking[-1].total_utility

    def test_allergy_exclusion(self):
        priors = load_priors()
        posteriors = {}
        syndrome_config = load_syndrome_config()
        syndrome = syndrome_config["syndromes"]["uti_pyelonephritis"]

        all_drugs = set()
        for reg in syndrome["candidate_regimens"]:
            all_drugs.update(reg["drugs"])

        for pe in syndrome["common_pathogens"]:
            species = pe["species"]
            for drug in all_drugs:
                key = f"{species}__{drug}"
                if key in priors:
                    p = priors[key]
                    if p["alpha_effective"] > 0 and p["beta_effective"] > 0:
                        posteriors[key] = compute_posterior(
                            species, drug, p["alpha_effective"], p["beta_effective"], 0, 0,
                        )

        ranking = rank_regimens("uti_pyelonephritis", posteriors, ["beta-lactam"])
        bl_regimens = [r for r in ranking if r.allergy_penalty > 0]
        assert len(bl_regimens) > 0  # some regimens should be penalised
