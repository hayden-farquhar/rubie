"""RUBIE — Rural Updating Bayesian Infection Engine.

Streamlit application for empirical antibiotic decision support
in rural Australian hospitals.

Usage: streamlit run app.py
"""

import streamlit as st
import altair as alt
import pandas as pd
import numpy as np
from scipy import stats

from rubie.model import (
    compute_posterior,
    prob_above_threshold,
    apply_antibiogram_decay,
    propagate_correlated_updates,
)
from rubie.utility import (
    rank_regimens,
    load_utility_config,
    load_syndrome_config,
    load_priors,
)
from rubie.adjustments import (
    SEVERITY_MULTIPLIERS,
    SYNDROME_SEVERITY,
    GRAM_STAIN_DISPLAY,
)

OSF_DOI = "https://doi.org/10.17605/OSF.IO/GUCZN"
MANUSCRIPT_DOI = ""  # To be updated after publication

ALLERGY_CLASSES = [
    "beta-lactam", "cephalosporin", "carbapenem",
    "aminoglycoside", "fluoroquinolone", "glycopeptide",
]


@st.cache_data
def load_all_config():
    priors = load_priors()
    utility_config = load_utility_config()
    syndrome_config = load_syndrome_config()
    return priors, utility_config, syndrome_config


def get_beta_pdf_data(alpha, beta_param, label):
    x = np.linspace(0.001, 0.999, 200)
    y = stats.beta.pdf(x, alpha, beta_param)
    return pd.DataFrame({"Susceptibility": x, "Density": y, "Distribution": label})


def main():
    st.set_page_config(
        page_title="RUBIE — Empirical Antibiotic Decision Tool",
        page_icon="🔬",
        layout="wide",
    )

    # Tool taken offline 16 December 2026 while its methodology is under review.
    # To restore the interface, delete this block up to and including st.stop().
    st.title("RUBIE is offline")
    st.error(
        "This decision tool has been taken offline while its methodology is "
        "under review. It is not available for use."
    )
    st.markdown(
        "RUBIE was a research prototype. It was never validated for clinical "
        "use and was never intended to guide the care of individual patients. "
        "Do not rely on any recommendation previously obtained from it. Consult "
        "current Therapeutic Guidelines and your local antimicrobial stewardship "
        "service instead."
    )
    st.markdown(
        "The source code remains publicly available for inspection at "
        "https://github.com/hayden-farquhar/rubie and is archived at "
        "https://doi.org/10.5281/zenodo.19657288. The accompanying manuscript is "
        "unpublished; its findings should be treated as provisional."
    )
    st.stop()
    st.title("RUBIE")
    st.caption("Rural Updating Bayesian Infection Engine — empirical antibiotic decision support for rural Australian hospitals")
    st.warning(
        "**Research prototype. Not for clinical use without local "
        "institutional review and prospective validation.** "
        f"[Pre-registration]({OSF_DOI})"
    )

    priors, utility_config, syndrome_config = load_all_config()

    # --- Sidebar ---
    with st.sidebar:
        st.header("Clinical Scenario")
        syndrome_options = {
            v["display_name"]: k for k, v in syndrome_config["syndromes"].items()
        }
        syndrome_display = st.selectbox("Clinical syndrome", list(syndrome_options.keys()))
        syndrome_key = syndrome_options[syndrome_display]

        st.divider()
        st.subheader("Patient Allergies")
        patient_allergies = st.multiselect("Drug allergy classes", ALLERGY_CLASSES)

        st.divider()
        st.subheader("Clinical Severity")
        default_severity = SYNDROME_SEVERITY.get(syndrome_key, "moderate")
        severity_options = list(SEVERITY_MULTIPLIERS.keys())
        severity = st.selectbox(
            "Illness severity",
            severity_options,
            index=severity_options.index(default_severity),
            help="Higher severity increases the weight of susceptibility relative to collateral damage.",
        )
        sev_mult = SEVERITY_MULTIPLIERS[severity]
        if sev_mult > 1.0:
            st.caption(f"Susceptibility weight multiplied by {sev_mult:.1f}x")

        st.divider()
        st.subheader("Gram Stain (if available)")
        gram_stain_options = {v: k for k, v in GRAM_STAIN_DISPLAY.items()}
        gram_stain_display = st.selectbox(
            "Gram stain result",
            list(gram_stain_options.keys()),
            index=0,
            help="Updates pathogen probabilities via Bayes' rule.",
        )
        gram_stain = gram_stain_options[gram_stain_display]

        st.divider()
        st.subheader("Utility Weights")
        weight_set = st.selectbox(
            "Weight set", list(utility_config["weight_sets"].keys()), index=0,
            help="Primary = pre-registered default. A-D = sensitivity sets.",
        )

        st.divider()
        st.subheader("Local Antibiogram")
        st.caption("Enter local isolate data. Leave at 0 to use regional priors only.")

        antibiogram_age = st.slider(
            "Antibiogram age (months)", 0, 24, 0,
            help="Older data is exponentially downweighted (half-life = 12 months).",
        )
        if antibiogram_age > 0:
            decay = 0.5 ** (antibiogram_age / 12)
            st.caption(f"Decay factor: {decay:.0%} — your data counts as {decay:.0%} of its volume.")

        syndrome_data = syndrome_config["syndromes"][syndrome_key]
        syndrome_pathogens = syndrome_data["common_pathogens"]

        if "candidate_regimens" in syndrome_data:
            all_drugs = []
            seen = set()
            for reg in syndrome_data["candidate_regimens"]:
                for d in reg["drugs"]:
                    if d not in seen:
                        all_drugs.append(d)
                        seen.add(d)
        else:
            all_drugs = syndrome_data.get("candidate_drugs", [])

        local_data = {}
        for pathogen_entry in syndrome_pathogens:
            species = pathogen_entry["species"]
            with st.expander(f"*{species}*", expanded=False):
                for drug in all_drugs:
                    key = f"{species}__{drug}"
                    if key not in priors:
                        continue
                    drug_display = utility_config["drugs"].get(drug, {}).get("display_name", drug)
                    col1, col2 = st.columns(2)
                    n = col1.number_input(
                        f"N tested ({drug_display})", min_value=0, value=0, key=f"n_{key}",
                    )
                    k = col2.number_input(
                        f"N susceptible", min_value=0, max_value=max(n, 1), value=0, key=f"k_{key}",
                    )
                    if n > 0:
                        local_data[key] = (n, k)

    # --- Compute posteriors ---
    posteriors = {}
    prior_only_posteriors = {}

    for pathogen_entry in syndrome_pathogens:
        species = pathogen_entry["species"]
        for drug in all_drugs:
            key = f"{species}__{drug}"
            prior_params = priors.get(key)
            if prior_params is None:
                continue
            alpha_eff = prior_params["alpha_effective"]
            beta_eff = prior_params["beta_effective"]
            if alpha_eff <= 0 or beta_eff <= 0:
                continue

            n_local, k_local = local_data.get(key, (0, 0))

            if antibiogram_age > 0 and n_local > 0:
                n_local, k_local = apply_antibiogram_decay(n_local, k_local, antibiogram_age)

            post = compute_posterior(species, drug, alpha_eff, beta_eff, n_local, k_local)
            posteriors[key] = post
            prior_post = compute_posterior(species, drug, alpha_eff, beta_eff, 0, 0)
            prior_only_posteriors[key] = prior_post

    if local_data:
        posteriors = propagate_correlated_updates(posteriors, local_data, priors)

    # --- Rank regimens ---
    ranking = rank_regimens(
        syndrome_key, posteriors, patient_allergies,
        weight_set_name=weight_set,
        severity_override=severity,
        gram_stain=gram_stain,
    )

    # --- Display ---
    st.header(f"Recommendations: {syndrome_display}")

    has_local = len(local_data) > 0
    if has_local:
        mean_pw = np.mean([p.prior_weight for p in posteriors.values()]) if posteriors else 0
        age_note = f" (decayed from {antibiogram_age}-month-old data)" if antibiogram_age > 0 else ""
        st.info(
            f"Bayesian posterior is borrowing **{mean_pw * 100:.0f}%** from "
            f"regional ATLAS data given your local isolates{age_note}."
        )

    etg_first_line = syndrome_data.get("etg_first_line", "")

    for i, r in enumerate(ranking):
        rank_label = ["1st", "2nd", "3rd"][i] if i < 3 else f"{i+1}th"

        if r.allergy_penalty > 0:
            st.markdown(
                f"~~**{rank_label}:** {r.display_name}~~ — "
                f"**excluded** (patient allergy)"
            )
            continue

        col1, col2, col3, col4 = st.columns([3, 2, 2, 2])
        col1.markdown(f"**{rank_label}: {r.display_name}**")
        col2.metric("E[Susceptibility]", f"{r.expected_susceptibility:.1%}")
        col3.metric("Utility", f"{r.total_utility:.3f}")

        penalties = []
        if r.cdiff_penalty > 0:
            penalties.append(f"CDI: -{r.cdiff_penalty:.3f}")
        if r.spectrum_penalty > 0:
            penalties.append(f"Spectrum: -{r.spectrum_penalty:.3f}")
        if r.cost_penalty > 0:
            penalties.append(f"Cost: -{r.cost_penalty:.3f}")
        col4.caption(" | ".join(penalties) if penalties else "No penalties")

    if ranking:
        top = ranking[0]
        if top.is_etg_first_line:
            st.success(f"RUBIE recommendation **matches** eTG first-line ({etg_first_line}).")
        else:
            etg_match = [r for r in ranking if r.is_etg_first_line]
            if etg_match:
                diff = top.total_utility - etg_match[0].total_utility
                st.warning(
                    f"RUBIE recommendation **differs** from eTG first-line "
                    f"({etg_match[0].display_name}). Utility difference: {diff:+.3f}"
                )

    # --- Posterior plots ---
    st.header("Posterior Distributions")

    for drug in all_drugs:
        any_data = any(f"{p['species']}__{drug}" in posteriors for p in syndrome_pathogens)
        if not any_data:
            continue

        drug_display = utility_config["drugs"].get(drug, {}).get("display_name", drug)
        with st.expander(f"{drug_display}", expanded=(drug == all_drugs[0])):
            chart_frames = []
            for pe in syndrome_pathogens:
                species = pe["species"]
                key = f"{species}__{drug}"
                if key not in posteriors:
                    continue

                post = posteriors[key]
                prior_post = prior_only_posteriors.get(key)

                if prior_post:
                    chart_frames.append(get_beta_pdf_data(
                        prior_post.posterior_alpha, prior_post.posterior_beta,
                        f"{species} (prior)"))
                chart_frames.append(get_beta_pdf_data(
                    post.posterior_alpha, post.posterior_beta,
                    f"{species} (posterior)"))

            if chart_frames:
                chart_df = pd.concat(chart_frames, ignore_index=True)
                chart = alt.Chart(chart_df).mark_line().encode(
                    x=alt.X("Susceptibility:Q", title="Susceptibility Probability"),
                    y=alt.Y("Density:Q", title="Density"),
                    color="Distribution:N",
                ).properties(height=250)
                st.altair_chart(chart, use_container_width=True)

            for pe in syndrome_pathogens:
                species = pe["species"]
                key = f"{species}__{drug}"
                if key not in posteriors:
                    continue
                p = posteriors[key]
                p80 = prob_above_threshold(p, 0.80)
                p90 = prob_above_threshold(p, 0.90)
                st.caption(
                    f"*{species}*: E[S] = {p.posterior_mean:.1%} "
                    f"(95% CrI: {p.cri_lower:.1%}\u2013{p.cri_upper:.1%}) | "
                    f"P(>80%) = {p80:.1%} | P(>90%) = {p90:.1%} | "
                    f"Prior weight: {p.prior_weight:.0%}"
                )

    # --- Footer ---
    st.divider()
    st.caption(
        f"RUBIE v1.0.0 | Pre-registration: [{OSF_DOI}]({OSF_DOI}) | "
        "Data: Pfizer ATLAS Oceania 2018\u20132024 + AGAR 2023 | "
        "C. difficile risk: Slimings & Riley 2014 (PMID 24324224) | "
        "Model: Beta-Binomial conjugate with decision-theoretic utility"
    )


if __name__ == "__main__":
    main()
