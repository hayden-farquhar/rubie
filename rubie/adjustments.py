"""Adjustment factors for the Bayesian decision tool.

Handles co-resistance correlation, severity weighting, sigmoid utility,
Gram stain conditional updates, and OR-based combination coverage.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Co-resistance correlation for combination regimens
# ---------------------------------------------------------------------------

CO_RESISTANCE = {
    ("Escherichia coli", "ceftriaxone", "ciprofloxacin"): 0.35,
    ("Escherichia coli", "ceftriaxone", "gentamicin"): 0.20,
    ("Escherichia coli", "ceftriaxone", "piperacillin_tazobactam"): 0.30,
    ("Escherichia coli", "ciprofloxacin", "gentamicin"): 0.15,
    ("Klebsiella pneumoniae", "ceftriaxone", "ciprofloxacin"): 0.30,
    ("Klebsiella pneumoniae", "ceftriaxone", "gentamicin"): 0.20,
    ("Escherichia coli", "piperacillin_tazobactam", "vancomycin"): 0.0,
    ("Staphylococcus aureus", "piperacillin_tazobactam", "vancomycin"): 0.0,
    ("Escherichia coli", "ceftriaxone", "vancomycin"): 0.0,
    ("Escherichia coli", "meropenem", "vancomycin"): 0.0,
}


def get_co_resistance_rho(pathogen: str, drug_a: str, drug_b: str) -> float:
    """Look up co-resistance correlation between two drugs for a pathogen."""
    rho = CO_RESISTANCE.get((pathogen, drug_a, drug_b))
    if rho is not None:
        return rho
    rho = CO_RESISTANCE.get((pathogen, drug_b, drug_a))
    if rho is not None:
        return rho
    return 0.0


def compute_joint_susceptibility_correlated(
    p_s_a: float, p_s_b: float, rho: float,
) -> float:
    """Compute P(S to A AND S to B) accounting for co-resistance correlation."""
    if rho == 0:
        return p_s_a * p_s_b
    sigma_a = (p_s_a * (1 - p_s_a)) ** 0.5
    sigma_b = (p_s_b * (1 - p_s_b)) ** 0.5
    joint = p_s_a * p_s_b + rho * sigma_a * sigma_b
    return max(0.0, min(1.0, joint))


def compute_or_susceptibility(
    drug_susceptibilities: dict[str, float], pathogen: str,
) -> float:
    """Compute P(at least one drug effective) for a combination regimen."""
    if not drug_susceptibilities:
        return 0.0
    if len(drug_susceptibilities) == 1:
        return list(drug_susceptibilities.values())[0]

    drugs = list(drug_susceptibilities.keys())
    p_a = drug_susceptibilities[drugs[0]]
    p_b = drug_susceptibilities[drugs[1]]
    rho = get_co_resistance_rho(pathogen, drugs[0], drugs[1])

    p_r_a = 1 - p_a
    p_r_b = 1 - p_b
    sigma_ra = (p_r_a * (1 - p_r_a)) ** 0.5
    sigma_rb = (p_r_b * (1 - p_r_b)) ** 0.5
    p_both_r = p_r_a * p_r_b + rho * sigma_ra * sigma_rb
    p_both_r = max(0.0, min(1.0, p_both_r))

    return 1.0 - p_both_r


# ---------------------------------------------------------------------------
# Severity weighting
# ---------------------------------------------------------------------------

SEVERITY_MULTIPLIERS = {
    "stable": 1.0,
    "moderate": 1.5,
    "severe": 2.0,
    "critical": 3.0,
}

SYNDROME_SEVERITY = {
    "cap_moderate": "moderate",
    "cap_severe": "severe",
    "uti_pyelonephritis": "moderate",
    "intra_abdominal": "moderate",
    "ssti_severe": "severe",
    "bacteraemia_unknown": "severe",
    "meningitis": "critical",
}


def get_severity_multiplier(
    syndrome_key: str, override: str | None = None,
) -> float:
    """Get the susceptibility weight multiplier for clinical severity."""
    severity = override or SYNDROME_SEVERITY.get(syndrome_key, "moderate")
    return SEVERITY_MULTIPLIERS.get(severity, 1.0)


# ---------------------------------------------------------------------------
# Sigmoid susceptibility utility
# ---------------------------------------------------------------------------

SEVERITY_THRESHOLDS = {
    "stable": 0.75,
    "moderate": 0.80,
    "severe": 0.85,
    "critical": 0.90,
}


def sigmoid_susceptibility_utility(
    p_susceptible: float,
    threshold: float = 0.80,
    steepness: float = 20.0,
) -> float:
    """Non-linear susceptibility utility using a sigmoid function."""
    exponent = -steepness * (p_susceptible - threshold)
    exponent = max(-500, min(500, exponent))
    return 1.0 / (1.0 + np.exp(exponent))


def get_severity_threshold(
    syndrome_key: str, override: str | None = None,
) -> float:
    """Get the susceptibility threshold for sigmoid utility."""
    severity = override or SYNDROME_SEVERITY.get(syndrome_key, "moderate")
    return SEVERITY_THRESHOLDS.get(severity, 0.80)


# ---------------------------------------------------------------------------
# Gram stain conditional pathogen update
# ---------------------------------------------------------------------------

GRAM_STAIN_LIKELIHOODS = {
    "gpc_clusters": {
        "Staphylococcus aureus": 0.90,
        "Streptococcus pneumoniae": 0.02,
        "Escherichia coli": 0.01,
        "Klebsiella pneumoniae": 0.01,
        "Pseudomonas aeruginosa": 0.01,
    },
    "gpc_chains": {
        "Staphylococcus aureus": 0.05,
        "Streptococcus pneumoniae": 0.85,
        "Escherichia coli": 0.01,
        "Klebsiella pneumoniae": 0.01,
        "Pseudomonas aeruginosa": 0.01,
    },
    "gpc_diplococci": {
        "Staphylococcus aureus": 0.05,
        "Streptococcus pneumoniae": 0.90,
        "Escherichia coli": 0.01,
        "Klebsiella pneumoniae": 0.01,
        "Pseudomonas aeruginosa": 0.01,
    },
    "gnr": {
        "Staphylococcus aureus": 0.01,
        "Streptococcus pneumoniae": 0.01,
        "Escherichia coli": 0.40,
        "Klebsiella pneumoniae": 0.25,
        "Pseudomonas aeruginosa": 0.20,
    },
    "none": {
        "Staphylococcus aureus": 1.0,
        "Streptococcus pneumoniae": 1.0,
        "Escherichia coli": 1.0,
        "Klebsiella pneumoniae": 1.0,
        "Pseudomonas aeruginosa": 1.0,
    },
}

GRAM_STAIN_DISPLAY = {
    "none": "Not done / not available",
    "gpc_clusters": "Gram-positive cocci in clusters (likely Staphylococcus)",
    "gpc_chains": "Gram-positive cocci in chains (likely Streptococcus)",
    "gpc_diplococci": "Gram-positive diplococci (likely S. pneumoniae)",
    "gnr": "Gram-negative rods (likely Enterobacterales / Pseudomonas)",
}


def update_pathogen_probabilities_gram_stain(
    base_probs: list[dict], gram_stain: str,
) -> list[dict]:
    """Update pathogen probabilities using Gram stain via Bayes' rule."""
    if gram_stain == "none" or gram_stain not in GRAM_STAIN_LIKELIHOODS:
        return base_probs

    likelihoods = GRAM_STAIN_LIKELIHOODS[gram_stain]
    original_total = sum(p["probability"] for p in base_probs)

    updated = []
    for entry in base_probs:
        species = entry["species"]
        prior_prob = entry["probability"]
        likelihood = likelihoods.get(species, 0.5)
        posterior_unnorm = prior_prob * likelihood
        updated.append({"species": species, "probability": posterior_unnorm})

    new_total = sum(p["probability"] for p in updated)
    if new_total > 0:
        scale = original_total / new_total
        for p in updated:
            p["probability"] = p["probability"] * scale

    return updated
