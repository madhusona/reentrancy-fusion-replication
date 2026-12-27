# Replication package (version 1.2)

**Multi-Embedding Fusion for Bytecode-Level Reentrancy Detection: A Controlled Study of Learned Embeddings, an Expert Pattern Feature and Its External Validity**

This package contains the code, the precomputed embeddings and all results reported in the paper. Every table and figure in Section 6 and Appendix A can be checked against the files in `results/` without rerunning anything, and the whole study can be reproduced with the notebook.

**Changes from version 1.1.** Version 1.2 adds an external test of the reentrancy-pattern flag on an independent, manually labelled corpus with safe and vulnerable contracts, the Consolidated Ground Truth (CGT; Section 6.7 of the paper):
- `scripts/external_flag_test.py` applies the paper's flag, copied verbatim from Stage 3 of the notebook, to CGT and to Messi-Q;
- its outputs are in `results/external_flag/`.

The notebook, embeddings and all other results are unchanged from version 1.1.

**Changes from version 1.0.** Version 1.1 followed a second round of internal review:
- the validation split inside each fold is group-aware;
- PCA is fitted inside each fold;
- a CodeBERT-only and a Combined + flag configuration were added, and "Bytecode" was renamed **Base**;
- the MLP baseline works on one vector per contract;
- an edge ablation was added;
- 21 comparisons were defined in the analysis code before the final run, with p-values under two Nadeau–Bengio ratios;
- the whole study is repeated on a deduplicated set;
- library versions and input checksums are recorded.

## Contents

| Path | What it is | Used for |
|---|---|---|
| `notebook/multi-embedding-fusion-revision-v5.ipynb` | Complete pipeline (Stages 0–15), saved with the outputs of the reported run | All experiments |
| `embeddings/llm_embeddings.pkl` | CodeBERT embedding of each contract's creation bytecode (contract ID → 768-D vector) | Bytecode view |
| `embeddings/llm_cfg.pkl` | CodeBERT embedding of each contract's CFG in DOT text (contract ID → 768-D vector) | CFG (CodeBERT) view |
| `embeddings/deepwalk_embeddings (1).pkl` | DeepWalk node embeddings of each CFG (contract ID → {block name → 64-D vector}) | DeepWalk view |
| `results/cv_folds_v5_main.csv`, `results/cv_folds_v5_dedup.csv` | Per-fold test metrics of all 16 detectors, 10 × 5 repeated stratified group cross-validation (800 rows each; every row carries a version tag and a fold fingerprint) | Table 2, Figs. 2–3 |
| `results/cv_summary_v5_*.csv` | Mean ± standard deviation over the 50 folds, including precision and recall | Table 2 |
| `results/comparisons_{auroc,f1}_v5_*.csv` | The 21 planned comparisons: differences, Nadeau–Bengio p-values at ratios 0.25 and 0.3125, Holm-adjusted p-values for both, a `robust` flag, TOST equivalence p-values, and the per-fold minimum, maximum and share of folds in which A is better | Tables 3–4, Fig. 3 |
| `results/edge_ablation_v5_*.csv`, `results/edge_ablation_summary_v5_*.csv` | Each trained Full GCN/GAT re-evaluated on its CFG, on the graph without edges and on a rewired graph | Section 6.3 (RQ3) |
| `results/single_split_results_cpu.csv`, `results/single_split_results_gpu.csv` | The original 64/16/20 split, same code and seed, on a CPU and on a GPU | Section 6.4 |
| `results/smartbugs_predictions_30.csv`, `results/smartbugs_predictions_20_distinct.csv` | Single-split model predictions on SmartBugs-curated reentrancy contracts (supplementary diagnostic) | Table 6, Table A1 |
| `data/duplicate_bytecode_groups.csv` | The 27 groups of identical metadata-stripped bytecode, including the two groups with conflicting labels | Sections 5.1 and 6.1 |
| `data/dedup_subset.csv` | The 235 contracts of the deduplicated set | Sections 5.1 and 6.2 |
| `data/smartbugs_inputs/` | Compiled (runtime) bytecode of the SmartBugs-curated reentrancy contracts | Section 6.6 |
| `environment/requirements_used.txt` | Exact library versions of the reported run | Reproduction |
| `environment/input_checksums.csv` | SHA-256 of every input file (labels, names, embeddings, 273 bytecode and 273 CFG files) | Checking that the same data is used |
| `scripts/make_embeddings.py` | Regenerates the three embedding files | Section 5.2 |
| `scripts/fig1.py`, `scripts/fig23.py` | Plotting scripts for Fig. 1 and Figs. 2–3 (`fig23.py` reads `results/cv_folds_v5_main.csv`) | Figs. 1–3 |
| `scripts/external_flag_test.py` | External test of the flag on CGT (needs only numpy and pandas; runs in under a minute) | Section 6.7, Table 7 |
| `results/external_flag/external_flag_metrics.csv` | Recall, false-positive rate, precision (Wilson 95% CIs), balanced accuracy and MCC (stratified bootstrap 95% CI) of the flag on Messi-Q, on CGT and in every sensitivity analysis | Table 7, Section 6.7 |
| `results/external_flag/external_flag_contracts.csv` | One row per distinct CGT reentrancy contract: labels of each source, agreed label (−1 = sources disagree), flag on creation and runtime bytecode, compiler version from the pragma, metadata format, size, overlap with Messi-Q | Section 6.7 |
| `results/external_flag/messiq_flag_contracts.csv` | The same per-contract fields for the 273 Messi-Q contracts | Section 6.7 |
| `results/external_flag/flag_rate_by_size.csv`, `flag_rate_with_call.csv`, `compiler_versions.csv` | Why the flag behaves differently on the two corpora: flag rate by contract size and among contracts with an external call; compiler versions | Section 6.7, Section 7 |

## Data that is not included

The contracts, labels and control-flow graphs come from **Resource 2 of the Messi-Q Smart-Contract-Dataset**: https://github.com/Messi-Q/Smart-Contract-Dataset. They are not redistributed here; please download them from that repository and cite the dataset authors (Qian et al., WWW 2023, as requested in the repository). From its reentrancy folder the notebook uses:

- `final_reentrancy_name_fixed.txt` and `final_reentrancy_label_fixed.txt`: the 273 contracts (200 safe, 73 vulnerable) that remain after the dataset authors removed 28 erroneous contracts from the original 301;
- `bytecode/`: the **creation** bytecode of each contract (`<id>.sol`, one `Binary:` block per file);
- `binarycode/`: the control-flow graph of each contract's **runtime** code in Graphviz DOT format (`<id>.txt`), extracted by the dataset authors with BinaryCFGExtractor.

`environment/input_checksums.csv` lets you confirm that your copy matches the files used here. The SmartBugs-curated benchmark is available at https://github.com/smartbugs/smartbugs-curated.

## How the embeddings were made

- **Bytecode (CodeBERT).** `microsoft/codebert-base`, not fine-tuned. The input is the creation bytecode as a hexadecimal string, truncated to 512 tokens; the output is the mean of the last-layer token vectors (768-D). No labels were used.
- **CFG (CodeBERT).** The same model on the DOT text of each CFG, truncated to 512 tokens and mean-pooled. Because of the truncation, the embedding covers the file header and the first basic blocks and in practice none of the edge list.
  - The original code for this file was not preserved. `scripts/make_embeddings.py` contains a reconstruction. The notebook's provenance check (cell after Stage 1) recomputes it for six contracts and reproduces the stored vectors exactly (cosine 1.000), and it does the same for the bytecode embeddings.
- **DeepWalk.** node2vec with p = q = 1 (equivalent to DeepWalk), 64 dimensions, walk length 10, 80 walks per node, window 10, trained separately on each contract's CFG. Its node keys are the DOT block names, and they match the notebook's CFG reader for 273 of 273 contracts. The notebook prints this coverage in Stage 1.
- **DFG (Node2Vec) and the reentrancy-pattern flag.** These are not stored. The notebook computes them in Stage 3 from the metadata-stripped creation bytecode. The "DFG" is a heuristic opcode-dependency graph (SLOAD → CALL/DELEGATECALL/SSTORE edges), not a stack-aware data-flow graph.

Within cross-validation, the notebook reduces both CodeBERT views from 768 to 128 dimensions with a PCA fitted on each fold's training and validation contracts only.

## How to reproduce

1. **Environment.** Use a Kaggle notebook or any Python 3.10+ environment with PyTorch. The first cell installs `torch-geometric`, `gensim>=4.4` and `node2vec==0.5.0`; `environment/requirements_used.txt` lists the exact versions of the reported run. A GPU is optional (the reported run used a CPU).
2. **Paths.** Edit the `PATHS` dictionary in Stage 0 so that it points to:
   - `labels`, `names`: the two `*_fixed.txt` files from Resource 2;
   - `bytecode`, `graphs`: the `bytecode/` and `binarycode/` folders from Resource 2;
   - `deepwalk`, `llm_byte`, `llm_cfg`: the three files in `embeddings/`;
   - `smartbugs`: `data/smartbugs_inputs/`;
   - `work`: an output folder.
3. **Run all cells in order.**
   - The provenance-check cell after Stage 1 is optional and read-only; it needs internet access to download CodeBERT.
   - Stage 11 runs both cross-validation runs and the edge ablation. It writes `cv_folds_v5_<run>.csv` and `edge_ablation_v5_<run>.csv`. If interrupted, it resumes, and it refuses rows from another notebook version or from different folds.
   - Stage 12 writes the summaries and comparison tables.
   - Stage 15 writes Figs. 4–6.
4. **Figures 2–3.** Run `python scripts/fig23.py results/cv_folds_v5_main.csv <output folder>`.
5. **External test of the flag (Section 6.7).** This needs no GPU, no CodeBERT and no notebook:
   ```
   git clone https://github.com/gsalzer/cgt.git
   git -C cgt checkout f8cd72cf7fbbfebc809c454667eee271706a4b2b
   python scripts/external_flag_test.py --cgt cgt --messiq <Resource 2>/reentrancy \
       --dedup data/dedup_subset.csv --out results/external_flag
   ```
   `<Resource 2>/reentrancy` is the Messi-Q folder that contains `final_reentrancy_name_fixed.txt`, `final_reentrancy_label_fixed.txt`, `bytecode/` and `sourcecode/`. The flag is a fixed rule, so the outputs are identical on every machine. The script uses CGT's 2,428 reentrancy (SWC-107) assessments; contracts whose sources disagree are excluded from the main analysis and handled in the sensitivity rows.

All randomness is seeded (`SEED = 42`; each cross-validation repetition uses its own seed). Training is not bit-for-bit reproducible across hardware and library versions, so a rerun gives slightly different per-fold values. This is one reason the paper reports repeated cross-validation instead of a single split (Section 6.4).

## Licence

The code (notebook and scripts) is released under the MIT licence (see `LICENSE`). The results and embeddings are released under CC BY 4.0. The Messi-Q, SmartBugs and CGT datasets remain under their original licences. CGT is not redistributed here; it is available at https://github.com/gsalzer/cgt (di Angelo and Salzer, FC 2023 Workshops, https://doi.org/10.1007/978-3-031-48806-1_28).
