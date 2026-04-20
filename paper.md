---
title: 'RUBIE: A Bayesian Decision Tool for Empirical Antibiotic Selection in Rural Hospitals'
tags:
  - Python
  - Bayesian inference
  - antimicrobial resistance
  - clinical decision support
  - rural health
  - antimicrobial stewardship
authors:
  - name: Hayden Farquhar
    orcid: 0009-0002-6226-440X
    affiliation: 1
affiliations:
  - name: Independent Researcher, Finley, New South Wales, Australia
    index: 1
date: 20 April 2026
bibliography: paper.bib
---

# Summary

RUBIE (Rural Updating Bayesian Infection Engine) is a Python tool that helps clinicians in rural hospitals choose empirical antibiotic therapy when local microbiological data is sparse. It implements a hierarchical Beta-Binomial conjugate model that combines regional antimicrobial susceptibility surveillance data with whatever local antibiogram data a hospital has, producing Bayesian posterior estimates of pathogen susceptibility with calibrated uncertainty. A decision-theoretic utility layer then ranks candidate antibiotic regimens by balancing expected susceptibility against *Clostridioides difficile* infection risk, ecological spectrum pressure, cost, and patient allergies. RUBIE is distributed as an interactive Streamlit web application and as an installable Python package.

# Statement of need

Empirical antibiotic prescribing — initiating antimicrobial therapy before culture results are available — is one of the most common decisions in acute care. It depends on knowing the probability that the causative pathogen is susceptible to each candidate antibiotic. Large hospitals generate enough microbiological data to maintain reliable cumulative antibiograms, but rural and regional hospitals often test fewer than 30 isolates per pathogen per quarter [@aura2023]. At these volumes, local antibiograms have wide confidence intervals that provide limited guidance: a hospital observing 8 of 12 susceptible isolates (67%) has a 95% confidence interval spanning 35–90%.

National and international surveillance programmes such as the Australian Group on Antimicrobial Resistance (AGAR) and the Pfizer Antimicrobial Testing Leadership and Surveillance (ATLAS) programme aggregate data from hundreds of laboratories [@agar_gnsop_2023; @atlas2026], providing robust regional estimates. However, these estimates do not account for between-hospital variation and are not directly usable at the bedside for individual treatment decisions.

Existing computational approaches to this problem include machine learning classifiers trained on ATLAS data [@valavarasu2025], personalised antibiograms requiring electronic health record integration [@tsopra2022], and Bayesian weighted-incidence syndromic combination antibiograms (WISCAs) that borrow strength across time within a single institution [@hepp2021; @sanchez2025]. None of these simultaneously addresses the two key problems facing rural hospitals: borrowing strength from regional surveillance when local data is sparse, and integrating susceptibility estimation with a decision-theoretic framework that accounts for collateral damage factors beyond susceptibility alone.

RUBIE fills this gap by providing a tool that any hospital with basic antibiogram data can use immediately, without requiring patient-level electronic health records, machine learning infrastructure, or infectious diseases specialist support — resources that are disproportionately unavailable in rural settings [@park2023; @james2020].

# Design and functionality

RUBIE's architecture has three layers:

**Regional priors.** For each of 30 pathogen–antibiotic combinations across five organisms (*Escherichia coli*, *Klebsiella pneumoniae*, *Pseudomonas aeruginosa*, *Staphylococcus aureus*, *Streptococcus pneumoniae*), a Beta distribution prior is constructed from ATLAS Oceania aggregate susceptibility data (5,613 isolates, 2018–2024) and AGAR 2023 Australian-specific data. A drug-specific variance scaling ensures that near-certain drugs (e.g., meropenem at 99.8% susceptibility) receive appropriately narrow priors. Australian data is upweighted ($w_{\text{aus}} = 0.6$), and a convenience-sample downweighting factor ($d = 0.5$) adjusts for ATLAS over-representation of tertiary centres. Each prior is equivalent to approximately 50 local isolates.

**Bayesian updating.** Given local antibiogram data ($n$ isolates tested, $k$ susceptible), the conjugate Beta-Binomial posterior is computed analytically. The posterior mean transitions smoothly from the regional prior (when $n$ is small) to the local rate (when $n$ is large), with the crossover at $n \approx 50$. An antibiogram age decay function with 12-month half-life downweights older data, and co-resistance correlations propagate unexpected resistance observations to correlated drugs.

**Decision-theoretic ranking.** Candidate regimens for seven community-acquired infection syndromes are ranked by expected utility:

$$U(r) = f(E[P_{\text{susc}}]) \cdot w_{\text{susc}} \cdot \text{severity} - C_{\text{cost}} \cdot w_{\text{cost}} - C_{\text{cdiff}} \cdot w_{\text{cdiff}} - C_{\text{spec}} \cdot w_{\text{spec}} - C_{\text{allergy}} \cdot w_{\text{allergy}}$$

where $f(\cdot)$ is a sigmoid function with severity-dependent threshold, and *C. difficile* risk scores are derived from pooled odds ratios in the Slimings and Riley meta-analysis [@slimings2014]. This framework operationalises antimicrobial stewardship at the point of care by penalising high-collateral regimens when susceptibility differences are below clinical significance.

The Streamlit interface (\autoref{fig:screenshot}) allows clinicians to select a clinical syndrome, enter local antibiogram data, specify patient allergies and illness severity, and receive a ranked recommendation with full uncertainty quantification (95% credible intervals, prior weight, and probability of exceeding clinical susceptibility thresholds).

![RUBIE Streamlit interface showing regimen ranking for urinary tract infection with local antibiogram data entered. The tool displays expected susceptibility, utility scores, and collateral damage penalties for each candidate regimen.\label{fig:screenshot}](screenshot.png)

# Validation

RUBIE's Bayesian model was validated through Monte Carlo simulation (10,000 synthetic rural hospital scenarios) with 95.7% credible interval calibration coverage (target: 93–97%), decision curve analysis demonstrating equal or higher net clinical benefit versus local-only estimation, and Brier skill scores of 87.5% at $n = 10$ isolates. Full validation methods and results are reported in the companion manuscript [@farquhar2026] and its pre-registration [@farquhar_osf].

# Availability and extensibility

RUBIE is archived on Zenodo (DOI: [10.5281/zenodo.19657288](https://doi.org/10.5281/zenodo.19657288)) and distributed under the MIT licence. The regional priors, utility parameters, and syndrome–regimen mappings are stored as human-readable YAML configuration files, allowing researchers to adapt the tool to other regions by substituting local surveillance data. The model engine (`rubie.model`, `rubie.utility`, `rubie.adjustments`) can be imported as a Python library independently of the Streamlit interface.

# Acknowledgements

This tool uses data from the Pfizer ATLAS programme, obtained through [atlas-surveillance.com](https://atlas-surveillance.com), and published AGAR surveillance reports from the Australian Commission on Safety and Quality in Health Care.

# References
