# RASE: Relation-Aware Sequential Editing for Large Language Models

Official code and datasets for **RASE** (*Relation-Aware Sequential Editing*), containing the exact algorithm (Section 3.2, Algorithm 1), frozen hyperparameters (Table 5), all eleven supervision-matched baselines (Table 8), and both cross-domain counterfactual datasets (**Law-KU** and **Med-KU**).

## Repository Layout

```text
RASE/
├── configs/
│   ├── rase/                  # Frozen Table 5 configs (Meta-Llama-3-8B, Qwen2-7B)
│   └── baselines/             # All 11 baseline configs
├── data/
│   ├── law_ku/                # 400 Chinese criminal-law counterfactual cases (244 graph edges)
│   ├── med_ku/                # 190 English biomedical counterfactual cases (77 graph edges)
│   ├── validation/            # Disjoint validation sets (100 Law-KU, 25 Med-KU)
│   └── orders/                # Exact fixed edit orders (seeds 42, 43, 44)
├── knowledgeedit/
│   ├── editors/rase/          # CascResidual + SeqConsensus (Algorithm 1, Eqs. 1–10)
│   ├── editors/               # FT, ROME, MEMIT, AlphaEdit, LyapLock
│   ├── wrappers/              # PRUNE, LyapLock
│   ├── adapters/              # GRACE, ICE, IKE*, ChainEdit*, SGR-Edit*
│   ├── dataset/               # Typed loader with SHA-256 MANIFEST verification
│   ├── evaluation/            # Candidate NLL ranking (Eq. 11) and Table 2 metrics
│   └── models/                # LLaMA3-8B and Qwen2-7B loaders and templates
├── scripts/
│   ├── run_experiment.py      # Unified evaluation runner
│   └── summarize_results.py   # Metric table & paired McNemar significance test
└── tests/
    └── test_release_integrity.py
```

## Installation

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

Base models (`Meta-Llama-3-8B` and `Qwen2-7B`) can be placed under `models/<model_name>` (or pointed to via `RASE_MODELS_DIR`), otherwise `transformers` downloads them from HuggingFace Hub.

## Datasets

| Dataset | Language | Cases | `C_train` / case | `C_eval` / case | Paraphrases | Locality (G/D/R/M) | Graph Edges |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| **Law-KU** (`data/law_ku`) | Chinese | 400 | 4.00 (1,600) | 2 (800) | 3 (1,200) | 6 (1/2/2/1) | 244 (268 connected) |
| **Med-KU** (`data/med_ku`) | English | 190 | 2.03 (386) | 1 (190) | 2 (380) | 5 (1/2/2/0) | 77 (99 connected) |

Both datasets pass SHA-256 manifest verification via `knowledgeedit.dataset.loaders.load(..., verify_manifest=True)` and have strictly zero prompt overlap between `C_eval` and any primary or training prompt.

## Reproducing Experiments

### Main Results (Table 3) and Three-Order Robustness (Table 14)

```bash
# RASE (canonical order seed=42; repeat with 43 and 44 for Table 14)
python scripts/run_experiment.py \
  --model Meta-Llama-3-8B --dataset med_ku --method rase --seed 42 \
  --out-dir results/lmed_rase_s42

# Baselines: unedited | ft | rome | memit | prune | alphaedit | lyaplock | chainedit | sgr_memit | grace | ice | ike
python scripts/run_experiment.py \
  --model Meta-Llama-3-8B --dataset med_ku --method alphaedit --seed 42 \
  --out-dir results/lmed_alphaedit_s42

# Print Table 2 metrics and paired McNemar test (Table 13)
python scripts/summarize_results.py results/lmed_rase_s42 \
  --compare-baseline results/lmed_alphaedit_s42
```

### Ablations and Controls (Tables 4, 15, 16, 17, 18)

```bash
# Module ablations (Table 4)
python scripts/run_experiment.py --model Meta-Llama-3-8B --dataset law_ku --method rase --no-cascade --out-dir results/llaw_seqconsensus
python scripts/run_experiment.py --model Meta-Llama-3-8B --dataset law_ku --method rase --no-consensus --no-history-key --out-dir results/llaw_cascresidual

# Uniform vs. cosine gradient weighting (Table 15)
python scripts/run_experiment.py --model Meta-Llama-3-8B --dataset med_ku --method rase --weighting uniform --out-dir results/lmed_uniform

# Cascade step sensitivity s_casc in {3, 5, 8, 12} (Table 16)
python scripts/run_experiment.py --model Meta-Llama-3-8B --dataset med_ku --method rase --s-casc 5 --out-dir results/lmed_scasc5

# Zero-init neighbor EMA ablation (Table 17)
python scripts/run_experiment.py --model Meta-Llama-3-8B --dataset med_ku --method rase --no-consensus --out-dir results/lmed_zero_init

# Single-edit control (Table 18)
python scripts/run_experiment.py --model Qwen2-7B --dataset med_ku --method rase --protocol single --out-dir results/qmed_single
```

## Verification Tests (CPU)

```bash
pytest tests/test_release_integrity.py -v
```

## License and Ethical Use

- **Code**: MIT License.
- **Datasets**: CC-BY-4.0 (research use only; upstream Med-KU sources such as DrugMechDB follow CC0 1.0).
- **Disclaimer**: Edited checkpoints intentionally contain counterfactual legal rules and drug–target associations for evaluation. They must **never** be deployed for legal advice, judicial decision-making, or clinical care.
