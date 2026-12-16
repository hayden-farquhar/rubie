# RUBIE — Rural Updating Bayesian Infection Engine

> ## WITHDRAWN
>
> This work was withdrawn by the author on 16 December 2026 and must not be used to guide
> treatment. The preprint it accompanied has been withdrawn; the withdrawal notice at
> [10.5281/zenodo.19674016](https://doi.org/10.5281/zenodo.19674016) sets out the reasons, which
> include a validation that could not fail, incorrect handling of documented allergy, defects in
> 18 of the 36 references, and two quantitative claims that their sources contradict.
>
> This repository is archived for the record only.

A hierarchical Bayesian decision tool for empirical antibiotic selection in rural Australian hospitals. RUBIE combines regional antimicrobial susceptibility surveillance data (ATLAS Oceania + AGAR) with local hospital antibiogram data through conjugate Beta-Binomial updating, integrated with a decision-theoretic utility framework that balances susceptibility against *C. difficile* risk, spectrum pressure, and cost.

**Research prototype — not for clinical use without local institutional review and prospective validation.**

## How it works

1. **Regional priors** — Beta distributions derived from ATLAS Oceania (5,613 isolates, 5 pathogens, 2018–2024) and AGAR 2023 Australian surveillance data
2. **Bayesian updating** — Local antibiogram data shifts the posterior via conjugate updating; the prior is equivalent to ~50 local isolates
3. **Decision-theoretic ranking** — Regimens ranked by expected utility incorporating sigmoid susceptibility, evidence-based *C. difficile* risk (Slimings & Riley 2014), spectrum pressure, cost, and allergy penalties
4. **Uncertainty quantification** — 95% credible intervals, prior weight transparency, and P(susceptibility > threshold) for clinical interpretation

## Live demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://rubie-tool.streamlit.app)

## Quick start

```bash
# Clone and install
git clone https://github.com/hayden-farquhar/rubie.git
cd rubie
pip install -e ".[dev]"

# Run the app
streamlit run app.py

# Run tests
pytest
```

## Clinical syndromes

RUBIE covers seven community-acquired infection syndromes. The guideline first-line comparator
for each syndrome has been removed from this repository: those values came from Therapeutic
Guidelines (eTG complete), whose conditions of use do not permit them to be republished. See
`rubie/config/syndrome_regimens.yaml` to supply them from your own licensed copy.

| Syndrome | Pathogens covered |
|----------|-------------------|
| CAP (severe/ICU) | *S. pneumoniae*, *S. aureus*, *E. coli*, *K. pneumoniae*, *P. aeruginosa* |
| CAP (moderate) | *S. pneumoniae*, *S. aureus*, *K. pneumoniae*, *E. coli* |
| UTI/pyelonephritis | *E. coli*, *K. pneumoniae*, *P. aeruginosa* |
| Intra-abdominal | *E. coli*, *K. pneumoniae*, *P. aeruginosa* |
| SSTI (severe) | *S. aureus*, *S. pneumoniae*, *E. coli*, *K. pneumoniae* |
| Bacteraemia (unknown) | *E. coli*, *S. aureus*, *K. pneumoniae*, *S. pneumoniae*, *P. aeruginosa* |
| Meningitis | *S. pneumoniae*, *S. aureus*, *E. coli*, *K. pneumoniae* |

## Model

**Prior:** Beta(alpha_eff, beta_eff) derived from ATLAS + AGAR with drug-specific variance scaling, Australian upweighting (w=0.6), and convenience-sample downweighting (d=0.5).

**Posterior:** Beta(alpha_eff + k, beta_eff + n - k), where k/n is the local antibiogram.

**Utility:** U(r|s) = f(E[P_susc]) * w_susc * severity - C_cost * w_cost - C_cdiff * w_cdiff - C_spec * w_spec - C_allergy * w_allergy, where f() is a sigmoid with severity-dependent threshold.

See the [pre-registration](https://doi.org/10.17605/OSF.IO/GUCZN) for the complete model specification.

## Repository structure

```
rubie/
├── app.py                      # Streamlit application
├── rubie/
│   ├── model.py                # Beta-Binomial conjugate model
│   ├── utility.py              # Decision-theoretic regimen ranking
│   ├── adjustments.py          # Co-resistance, severity, sigmoid, Gram stain
│   └── config/
│       ├── regional_priors.yaml    # Pre-computed Beta priors (30 combinations)
│       ├── utility_config.yaml     # Drug parameters and utility weights
│       └── syndrome_regimens.yaml  # Syndrome definitions and regimen candidates
├── tests/
│   ├── test_model.py
│   └── test_utility.py
└── pyproject.toml
```

## Related repositories

- **Manuscript reproducibility code:** [Rural-Antibiotic-Bayesian](https://github.com/hayden-farquhar/Rural-Antibiotic-Bayesian) — full analysis pipeline, simulation validation, figures, and tables for the research manuscript. [DOI: 10.5281/zenodo.19650095](https://doi.org/10.5281/zenodo.19650095)

## Data sources

- **ATLAS:** Pfizer Antimicrobial Testing Leadership and Surveillance, Oceania region 2018–2024 ([atlas-surveillance.com](https://atlas-surveillance.com))
- **AGAR:** Australian Group on Antimicrobial Resistance GnSOP and ASSOP 2023 annual reports
- **C. difficile risk:** Slimings C, Riley TV. *J Antimicrob Chemother* 2014;69:881–91 (PMID [24324224](https://pubmed.ncbi.nlm.nih.gov/24324224/))
- **Therapeutic Guidelines:** eTG Complete: Antibiotic. Melbourne: Therapeutic Guidelines Limited; 2024. Cited only; no guideline content is reproduced in this repository.

## Pre-registration

[OSF DOI: 10.17605/OSF.IO/GUCZN](https://doi.org/10.17605/OSF.IO/GUCZN)

## Citation

RUBIE is withdrawn and should not be cited or used. The preprint describing it was withdrawn on
16 December 2026; the withdrawal notice at [10.5281/zenodo.19674016](https://doi.org/10.5281/zenodo.19674016)
sets out why. The hosted application has been taken offline. This repository is archived for the
record only and must not be used to guide treatment.

## License

MIT License. See [LICENSE](LICENSE).

## DOI

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19657288.svg)](https://doi.org/10.5281/zenodo.19657288)

## Author

Hayden Farquhar MBBS MPHTM
ORCID: [0009-0002-6226-440X](https://orcid.org/0009-0002-6226-440X)
