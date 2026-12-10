<div align="center">

# Pan-Cancer Tumour-Type Classification

### What Near-Perfect Accuracy Does and Does Not Show on the UCI TCGA Pan-Cancer RNA-Seq Dataset: Leakage, Equivalence, Conformal Reliability and Data Efficiency

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-02569B)
![Dataset](https://img.shields.io/badge/data-UCI%20%23401%20(included)-success)
![Git LFS](https://img.shields.io/badge/Git%20LFS-data.csv-F64935?logo=git&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-blue)

[![Live results explorer](https://img.shields.io/badge/Live-results%20explorer-2E4FA8?style=for-the-badge&logo=githubpages&logoColor=white)](https://nishthaakalia.github.io/pan-cancer-classification/)
[![SSRN preprint](https://img.shields.io/badge/Preprint-SSRN%207736178-1F3A8A?style=for-the-badge&logo=readthedocs&logoColor=white)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736178)
[![Portfolio website](https://img.shields.io/badge/Portfolio-nishthaakalia.github.io-E8B04A?style=for-the-badge&logo=googlechrome&logoColor=0F1B3D)](https://nishthaakalia.github.io/)

[![Screenshot of the live Pan-Cancer results explorer](docs/screenshots/site_top.png)](https://nishthaakalia.github.io/pan-cancer-classification/)

</div>

> Research work carried out as part of the **6-Month Industrial Training & Certification Program in Artificial Intelligence and Machine Learning**, jointly offered by [IIT Ropar](https://www.iitrpr.ac.in/) and [NIELIT Ropar](https://www.nielit.gov.in/ropar/), under MeitY, Govt. of India.

---

## What I built
This is my research archive for the Pan-Cancer tumour-type study, published and maintained by me, **Nishtha Kalia**.

- **Co-authored** the preprint [*Leakage Hidden Behind the Ceiling?*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736178) (SSRN, 2026), which reports the leakage audit, equivalence tests, calibration and conformal analyses in this repository.
- **Published** the complete research archive: the 801 × 20,531 TCGA RNA-Seq dataset (Git LFS), the study pipeline (`code/`), manuscripts, supplements, presentation and documentation.
- **Packaged** a reproducible [`quickstart/`](quickstart/) pipeline with `requirements.txt` that re-runs the leakage audit, calibration, split-conformal coverage and data-efficiency analyses end to end in about 15 seconds, and **ran it on the real data** (results below).
- **Built** an [interactive results explorer](https://nishthaakalia.github.io/pan-cancer-classification/) (static site, no backend) with a data-efficiency slider, a leaky-vs-in-fold leakage view, conformal coverage and a PCA tumour map with marker genes, generated from the real data.
- **Documented** the work with an extended `docs/` set and a figure gallery in [`docs/screenshots/`](docs/screenshots/).

## Research highlights
This repository is part of my research portfolio: see **[Research Experience on my profile](https://github.com/nishthaakalia/nishthaakalia#research-experience)** for all my projects and publications.
- Co-authored the preprint [Leakage Hidden Behind the Ceiling? Equivalence, Conformal Reliability and Data Efficiency on the UCI TCGA Pan-Cancer RNA-Seq Dataset](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736178) ([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736178)).
- Published the research archive (Git LFS dataset), a reproducible quickstart and the [live results explorer](https://nishthaakalia.github.io/pan-cancer-classification/).
- Research carried out during the joint IIT Ropar × NIELIT Ropar 6-Month Industrial Training and Certification Program in AI & ML.

## Overview
The UCI *gene expression cancer RNA-Seq* dataset (801 TCGA tumours × 20,531 genes, five cancer types: BRCA, COAD,
KIRC, LUAD, PRAD) is widely used to report near-perfect tumour-type classification. This study asks **what such
accuracies can and cannot support**. It does not propose a new classifier. Instead it audits leakage, compares models
with equivalence statistics, measures calibration and conformal reliability, and studies data efficiency, with code
that regenerates every number and figure.

## Key findings
*(all numbers are taken from `CHANGES.md` and the paper in this repository)*

| Question | Finding |
|---|---|
| Does leaky gene selection inflate accuracy on real labels? | Barely: at most **0.29 point** (≥ 20 genes). Softmax, 100 genes: **99.50%** leaky vs **99.48%** in-fold. |
| When is the leak visible? | With permuted labels and small samples: **68.2% vs 19.9%** at n = 60. |
| Do the seven classifiers differ? | No pair differs significantly (smallest Holm-adjusted p = **0.66**); equivalence within ±1 point for **10 of 15** non-naive-Bayes pairs. |
| Is gene selection stable? | ANOVA top-100 selection: Nogueira **Φ = 0.93**. |
| Calibration | Softmax pooled ECE **0.47%** (95% CI 0.25–0.83); random forest under-confident (ECE **2.7%**). |
| Conformal coverage (softmax) | **89.6 / 94.7 / 99.4%** at 90 / 95 / 99% nominal. |
| Abstention at 99% | Error among accepted predictions falls from **0.51%** to **0.18%**; a max-probability threshold gives **0.26%**. |
| Data efficiency | Linear models reach **99.4%** macro-F1 (±0.2) with **10** training tumours per class. |

See [`docs/results.md`](docs/results.md) for the full list.

## Screenshots and figures
Paper figures and quickstart plots were produced by code; the page screenshots were taken from the deployed site.

| | |
|---|---|
| ![Leaky vs in-fold gene selection, real and permuted labels](docs/screenshots/study_leakage_audit.png) | ![Calibration, conformal coverage and set types](docs/screenshots/study_reliability_conformal.png) |
| ![Learning curves and leakage bias vs sample size](docs/screenshots/study_learning_curves.png) | ![Quickstart: leaky vs in-fold on permuted labels](docs/screenshots/quickstart_leakage_permuted.png) |
| ![Quickstart: conformal coverage](docs/screenshots/quickstart_conformal.png) | ![Quickstart: data efficiency](docs/screenshots/quickstart_data_efficiency.png) |
| ![Explorer: tumour map (PCA)](docs/screenshots/site_explorer_map.png) | ![Explorer: data efficiency](docs/screenshots/site_explorer_efficiency.png) |

## Quickstart
```bash
git lfs install
git clone https://github.com/nishthaakalia/pan-cancer-classification.git
cd pan-cancer-classification/quickstart
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python run_quickstart.py            # about 15 s on 8 CPU cores; writes results/ and figures/
python run_quickstart.py --quick    # smoke test
```
Quickstart results on the real data (see [`quickstart/results/run_log.txt`](quickstart/results/run_log.txt)):

| Check | Quickstart result |
|---|---|
| 5-fold CV, 100 ANOVA genes + logistic regression | accuracy **99.63%**, macro-F1 **0.9969**, ECE 0.0040 |
| Leakage, real labels (100 genes) | leaky 99.50% vs in-fold 99.63% |
| Leakage, permuted labels (100 genes) | leaky 37.08% vs in-fold 27.47% (majority class 37.45%) |
| Split-conformal coverage at 90 / 95 / 99% | 88.76% / 95.42% / 99.20% |
| Macro-F1 with 5 / 10 / 40 training tumours per class | 0.9927 / 0.9922 / 0.9959 |

The quickstart is a compact reproduction of the main ideas; the full pipeline in `code/` uses more models, repeats and statistics, so its numbers (the Key findings above) differ slightly.

Full study pipeline (about 1.5–2 h on 8 vCPUs, about 8 GB RAM):
```bash
cd pan-cancer-classification/code
cp ../data/data.csv ../data/labels.csv data/
pip install -r requirements.txt
python run_all.py --quick     # smoke test
python run_all.py             # full run
```
Details: [`docs/reproducing.md`](docs/reproducing.md).

## Live results explorer
[https://nishthaakalia.github.io/pan-cancer-classification/](https://nishthaakalia.github.io/pan-cancer-classification/) is a static page (HTML, CSS and JavaScript only; no backend, no sign-up). Its data file is built from the real data and quickstart results by [`web/build_data.py`](web/build_data.py).

## Repository structure
```
index.html, web/          static results explorer (GitHub Pages)
quickstart/               reproducible quickstart pipeline, requirements.txt, results and figures
CHANGES.md                reviewer summary: findings, contributions, changes, reproducibility
submission_checklist.md   check against the NIELIT Bio-AI Conclave 2026 guidelines
code/                     study analysis pipeline (run_all.py, src/, requirements.txt)
data/                     data.csv (Git LFS, 206 MB) and labels.csv, INCLUDED
paper/                    anonymised review copy, paper/README.md (link to the published preprint) and paper/IJCRT/ journal-format version
supplementary/            Supplementary Sections S1–S12 and code archive S1
presentation/             conference deck and speaker notes
cover_letter/             cover letter
explainer/                plain-language summary
docs/                     extended documentation and screenshots
```

## Documentation
| Page | Contents |
|---|---|
| [docs/data.md](docs/data.md) | Dataset source, format, checksums, licence |
| [docs/methodology.md](docs/methodology.md) | Pipeline, models, statistics, reliability analyses |
| [docs/results.md](docs/results.md) | All headline results with pointers to result files |
| [docs/reproducing.md](docs/reproducing.md) | Environment, commands, runtime, memory |
| [docs/faq.md](docs/faq.md) | FAQ and limitations |
| [docs/materials-overview.md](docs/materials-overview.md) | Original overview of the manuscript materials |

## Papers

- [Seizure Types or Recording Fingerprints? A Provenance Audit and Leakage-aware Benchmark of Classifiers on the Bangalore EEG Epilepsy Dataset](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736139). [SSRN preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736139), 2026.
- [Memorised, Not Diagnosed? Auditing Near-duplicate Leakage, Calibration and Explanation Faithfulness in Brain Tumour MRI Classification](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736020). [SSRN preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736020), 2026.
- [Seizure Types or Recording Fingerprints? A Provenance Audit and Leakage-aware Benchmark of Classifiers on the Bangalore EEG Epilepsy Dataset](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736139). [SSRN preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736139), 2026.
- [Leakage Hidden Behind the Ceiling? Equivalence, Conformal Reliability and Data Efficiency on the UCI TCGA Pan-Cancer RNA-Seq Dataset](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736178). [SSRN preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736178), 2026. *(this project)*
- [An Integrated Responsible AI Framework for Fairness, Interpretability, and Ethical Governance: A Provenance-Anchored, Auditable Evaluation on the UCI Adult Benchmark](https://zenodo.org/records/23959426). [Zenodo](https://zenodo.org/records/23959426), 2026.
- [From Rule-Based Systems to Retrieval-Augmented LLMs: A Comparative Review of AI Approaches for Maize Pest and Disease Management in Punjab](https://ceapress.org/index.php/cpgdpe/article/view/428). [Cadernos de Pós-Graduação em Direito Político e Econômico](https://ceapress.org/index.php/cpgdpe/article/view/428), 2026.
- [Wind-Aware Multi-Agent UAV Coordination for Targeted Pesticide Application: A Chemical Exposure and Occupational Health Risk Assessment for Fall Armyworm Management in Spring Maize, Punjab](https://jchr.org/index.php/JCHR/article/view/16788). [Journal of Chemical Health Risks](https://jchr.org/index.php/JCHR/article/view/16788), 2026.

## Citation

**Author · Profile:** [Nishtha Kalia](https://github.com/nishthaakalia)
See [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button).

## Licence
Code and documentation: MIT © 2026 Nishtha Kalia. The dataset in `data/` remains under its original UCI licence
(see `docs/data.md`).

## Other repositories by Nishtha Kalia

| Repository | Description | Live |
|---|---|---|
| [nishthaakalia](https://github.com/nishthaakalia/nishthaakalia) | My GitHub profile: Computer Vision & medical imaging AI portfolio, projects, publications and preprints | [profile](https://github.com/nishthaakalia) |
| [nishthaakalia.github.io](https://github.com/nishthaakalia/nishthaakalia.github.io) | Portfolio website: Computer Vision & Deep Learning Engineer (Medical Imaging AI), projects, research and publications | [Open](https://nishthaakalia.github.io/) |
| [brain-tumor-mri-classification](https://github.com/nishthaakalia/brain-tumor-mri-classification) | Brain tumour MRI classification (glioma, meningioma, pituitary, no tumour): near-duplicate leakage audit, calibrated EfficientNet-B0, 6 sanity-checked XAI methods, in-browser ONNX demo | [Open](https://nishthaakalia.github.io/brain-tumor-mri-classification/) |
| [beed-ml-study](https://github.com/nishthaakalia/beed-ml-study) | Bangalore EEG Epilepsy Dataset (BEED): provenance audit, temporal-leakage analysis and leakage-aware benchmark of seizure-type classifiers, with an interactive results explorer | [Open](https://nishthaakalia.github.io/beed-ml-study/) |
| [pan-cancer-classification](https://github.com/nishthaakalia/pan-cancer-classification) | Pan-cancer tumour-type classification on UCI TCGA RNA-Seq: leakage, equivalence, calibration, conformal reliability and data efficiency, with an interactive results explorer | [Open](https://nishthaakalia.github.io/pan-cancer-classification/) |
| [potato-leaf-disease-yolo11](https://github.com/nishthaakalia/potato-leaf-disease-yolo11) | Potato leaf disease classification (early blight, late blight, healthy) with YOLO11n-cls on PlantVillage: leakage-checked group split, 99.69% held-out test top-1, Grad-CAM explanations and an interactive explorer | [Open](https://nishthaakalia.github.io/potato-leaf-disease-yolo11/) |
| [responsible-ai-uci-adult](https://github.com/nishthaakalia/responsible-ai-uci-adult) | Responsible AI audit on UCI Adult: fairness with bootstrap CIs, SHAP/LIME/permutation explanation audit, governance crosswalk | — |
| [Agentic-Engineering-Ebook](https://github.com/nishthaakalia/Agentic-Engineering-Ebook) | *Agentic Engineering*: a practical notebook-book on building secure, human-centred multi-tenant SaaS with AI coding agents (my role: contributor) | — |
