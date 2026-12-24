<div align="center">
  <h1><img src="assets/xmark_logo.png" alt="" height="44" align="absmiddle" />&nbsp;&nbsp;XMARK</h1>
  <p><strong>An agentic virtual laboratory for programmable spatial biomarker discovery from histopathology in precision oncology</strong></p>
  <p>
    <a href="https://xmark-lab.pages.dev/"><strong>Interactive Demo</strong></a>
    &nbsp;&middot;&nbsp;
    <a href="https://xmark-lab.pages.dev/#film"><strong>2-min Film</strong></a>
    &nbsp;&middot;&nbsp;
    <a href="https://colab.research.google.com/github/HKU-MedAI/XMARK/blob/main/colab/XMARK_colab.ipynb"><strong>Colab</strong></a>
  </p>
</div>

<p align="center">
  <img src="assets/overview.webp" alt="Overview of the XMARK workflow: paired multiplex proteomics and H&amp;E reference cohorts, five-step agentic spatial biomarker discovery loop, and H&amp;E-only deployment" width="100%" />
  <br />
  <sub><em>Distillation fits linear ridge readouts on the paired reference cohorts; CODEX-CRC is an independent held-out validation cohort not used for training or discovery.</em></sub>
</p>

XMARK is an agentic virtual laboratory for programmable spatial biomarker discovery and
direct cross-modal inference. A language-model agent proposes executable biomarker
specifications over molecularly defined cell populations, spatial relationships and
tissue contexts. XMARK computes each specification on paired spatial-proteomics and H&E
reference data, learns a lightweight readout that infers it directly from H&E patch
features, and feeds histological recoverability and outcome relevance in the development
cohort back to the agent.

Experiments are driven by a JSON configuration file specifying the paired reference cohort,
target H&E cohort, marker/phenotype vocabulary and cross-validation splits.

## Interactive demo

Browse the TCGA-CRC discovery run interactively at **[xmark-lab.pages.dev](https://xmark-lab.pages.dev/)**:

<p align="center">
  <a href="https://xmark-lab.pages.dev/">
    <img src="assets/demo_preview.webp" alt="XMARK interactive web demo: H&amp;E section stacked with inferred spatial-proteomics biomarker layers" width="100%" />
  </a>
</p>

## Colab: your own slide

<a href="https://colab.research.google.com/github/HKU-MedAI/XMARK/blob/main/colab/XMARK_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" /></a>

`colab/XMARK_colab.ipynb` applies the paper's ORION-CRC → TCGA-CRC model to a colorectal cancer H&E
whole-slide image in a Colab GPU runtime. It maps the tissue regions, reads the 25 spatial biomarkers that
recur across the cross-validation folds (slide maps, an interactive viewer, per-patch tables for QuPath),
and scores disease-specific survival risk as a percentile among TCGA-CRC patients. The notebook downloads
the frozen model bundle automatically and requires Hugging Face access to CONCH v1.5 and H-optimus-1.

The bundle holds the ten frozen cross-validation models and the out-of-fold risk of all 515 TCGA-CRC patients
(`TCGA_OOF.csv`), which reproduce the mean outer-test C-index of 0.741.

## Pipeline

Each outer fold runs independently; outcomes of the outer-test patients are never seen
before the fold's panel and model are frozen.

| stage | what happens | code |
|---|---|---|
| `prepare` | reference design (reference cell tables + H&E patch features), ridge plan, target patch cache and tissue regions (tumour core, tumour–stroma interface, infiltrating edge, whole slide) for the target cohort | `reference.py`, `distill.py`, `regions.py` |
| `folds` | iterative discovery per outer fold (e.g. 5 rounds × 10 candidates): the agent writes biomarker specifications in the XMARK grammar; each is computed on the reference cell tables, distilled into an H&E readout by grouped ridge regression (fidelity-gated), deployed as declared regional statistics, and screened by Cox regression on the fold's training patients; the agent receives aggregate feedback only | `grammar/`, `distill.py`, `readouts.py`, `survival.py`, `workflows/discovery.py`, `workflows/bank.py`, `workflows/agent.py` |
| `panel` | per outer fold: slide-level principal components of training slides are projected out of the readout coefficients (k = 0…8), the readouts are redeployed, and an elastic-net Cox model is fitted with (k, l1-ratio, λ) chosen jointly on site-grouped inner folds; the outer-test patients are scored once; cross-fold summary | `workflows/panel.py`, `survival.py` |

Paths are relative to `src/xmark/`.

The agent is driven through the Codex CLI using the skill in `skills/biomarker-round-propose/`.
Each session runs in a dedicated temporary workspace provisioned with only the round's
`DESIGN_INPUT.json` (checked to forbid patient-level and outcome keys), the skill files,
and an isolated copy of the helper package (never exposing the repository root via
`PYTHONPATH`), runs under Codex `workspace-write` sandboxing (restricting writes and
network), and audits and records full session output in `AGENT_PROCESS.json`. The agent
interacts with XMARK through two helper commands (`python -m xmark.workflows.agent`) to list
grammar primitives and validate proposed specifications, and validated proposals are evaluated
exclusively through the declarative grammar interpreter.

**Scope & configuration.** This repository implements the survival-discovery
(`task_type: "survival"`) and Codex CLI (`backend: "codex"`) workflow demonstrated on
`ORION-CRC → TCGA-CRC DSS`. Slide-level PC projection (`panel.max_components`, explicitly
set to `8` in `experiments/tcga_crc_dss/config.json` to attenuate multi-site batch effects)
should be set to `0` on cohorts without site confounding.

## Installation

```bash
conda create -n xmark python=3.10 -y && conda activate xmark
pip install -e ".[test]"
pytest            # 23 tests, CPU only, under a minute
```

Running the `folds` stage (live proposal agent) also requires the Codex CLI on `PATH` (or
configured via `XMARK_CODEX`; see `scripts/codex_round.sh`).

## Data format and layout

Each run reads a paired reference cohort (per-section cell tables, alignment transforms and H&E
patch features), a target cohort (aligned H&E patch features, case–slide mapping, survival table
and cross-validation `splits.json`), and a frozen linear tissue-region classifier checkpoint:

```
data/
  <source_cohort>/
    cell_tables/  alignment/  features/  FEATURE_MANIFEST.json  case_slide_mapping.csv
  region_classifier/model.pt
  <target_cohort>/
    clinical.csv  case_slide_mapping.csv  splits.json
    features/                 target patch features (matching the source encoder and field of view)
    classifier_features/      aligned patch features for the region classifier
```

To apply XMARK to a new paired spatial-proteomics and H&E setting, create a JSON config pointing
to the corresponding paths, survival columns and `agent.primitive_tool_parameters` vocabulary
(markers, phenotypes and phenotype groups), using `experiments/tcga_crc_dss/config.json` as a
template. The built-in composition controls `tumor_fraction` and `stromal_fraction` use
phenotypes named `Tumor` and `Fibroblast`.

### Included example (`ORION-CRC → TCGA-CRC DSS`)

`data/tcga_crc/` provides the TCGA-CRC DSS labels (515 patients, 66 events; TCGA PanCancer Atlas
via cBioPortal), case–slide mapping (523 diagnostic slides) and tissue-source-site-grouped 2 × 5
splits (`scripts/data/` rebuilds these from public sources). The remaining files for this example
are not included in this repository due to file size and third-party licensing:

- **ORION-CRC reference** (`data/orion_crc/`, 41 sections: cell tables covering 16 protein
  markers from the 18-plex immunofluorescence panel, phenotypes, coordinates, H&E–mIF alignment
  and CONCH v1.5 patch features; `scripts/data/FEATURES.md`), prepared from the public release of
  Lin et al. (*Nature Cancer*, 2023);
- **region classifier** (`data/region_classifier/model.pt`, linear head on H-optimus-1 features
  trained on NCT-CRC-HE-100K; training recipe in `scripts/data/REGION_CLASSIFIER.md`). Its weights
  are distributed with the Colab bundle under CC BY-NC-ND 4.0;
- **TCGA-CRC patch features** (`data/tcga_crc/features_conch_v15/` and
  `data/tcga_crc/features_hoptimus1_224/`), extracted from GDC diagnostic slides with TRIDENT
  (`scripts/data/FEATURES.md`).

## Running

Pass any experiment configuration JSON to `python -m xmark` (shown below with the included
TCGA-CRC DSS configuration):

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XMARK_AGENT_SLOTS=3            # concurrent agent sessions
python -m xmark experiments/tcga_crc_dss/config.json --stage prepare
python -m xmark experiments/tcga_crc_dss/config.json --stage folds --workers 5
python -m xmark experiments/tcga_crc_dss/config.json --stage panel
```

Use `--stage all` to run all three stages sequentially, or `--only-fold R:F` to run selected outer
folds.

Outputs are written under `experiments/<run>/output/`: `aggregate/PANEL_SUMMARY.json` (mean
outer-test Harrell C-index across outer folds), `aggregate/PANEL_FOLDS.csv`, and per-fold
artifacts under `repetitions/repetition_r/fold_f/` (proposals, fidelity, bank, frozen panel,
panel model and predictions).

Tested on CPU with numpy 2.0, pandas 2.3, scikit-learn 1.7, scikit-survival 0.25.0 and lifelines
0.30.0.

## License

MIT (see `LICENSE`). Third-party foundation-model weights and datasets are subject to their own
licences. The Colab model bundle is released under CC BY-NC-ND 4.0 for non-commercial research only
(attributions in its `NOTICE.md`).

## Citation

If you find XMARK useful in your research, please cite:

```bibtex
@misc{huang2026xmark,
  title  = {An agentic virtual laboratory for programmable spatial biomarker discovery from histopathology in precision oncology},
  author = {Huang, Yanyan and Ma, Tao and Zhao, Weiqin and Huang, Peixiang and Zhang, Xinfeng and Zhang, Zhengyu and Han, Zhen and He, Anfang and Chen, Jianning and Fu, Yu and Wu, Zhenqin and Li, Joshua Jing Xi and Wong, Alice Sze Tsai and Hu, Yanfeng and Lu, Le and Kather, Jakob Nikolas and Liang, Li and Xing, Lei and Wang, Shujun and Yu, Lequan},
  year   = {2026},
  url    = {https://github.com/HKU-MedAI/XMARK}
}
```
