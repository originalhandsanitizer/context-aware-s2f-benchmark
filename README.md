# Benchmarking recent context-aware sequence-to-function models

Code for a benchmark of Scooby, Bolero and AlphaGenome 2 on the held-out DNA of NeurIPS BMMC, and for tests of Bolero on unseen cell states.

The repository has the scripts on the path to each figure of the post, the task lists that were run, and the small tables needed to redraw the figures. It has no raw data, model weights or model predictions.

## Setup

```bash
git clone https://github.com/originalhandsanitizer/context-aware-s2f-benchmark
cd context-aware-s2f-benchmark
bash configure.sh
```

`configure.sh` replaces the placeholder `__BENCH_ROOT__` in every script, SLURM header and task list with the path of your clone. The scripts expect data, weights and Python environments under the same root (see "Inputs you must download").

## Redraw the figures from the tables in this repository

This needs only Python with numpy, pandas, matplotlib and Pillow. It takes a few minutes and no GPU.

```bash
# Figures 1 to 3. Three models on held-out DNA, and the reference signal in Bolero
cd fold4 && python blog_figures.py
# writes figures/blog_fig1.png (Figure 1), blog_fig2.png (Figure 2), blog_fig4.png (Figure 3)

# Figure 4. Stimulated cell states on KA, Fear and MS
cd ../stim_de
MOD=ATAC PANELS=all SLIDE=1 YMIN=0.5 OUTTAG=_blog5 TITLE="ATAC" python ablation_figure.py
MOD=RNA  PANELS=all SLIDE=1 YMIN=0.5 OUTTAG=_blog5 TITLE="RNA"  python ablation_figure.py
python ablation_blog_combine.py
# writes figures/ablation_blog_fig5.png

# Figures 5 and 6. Cell embedding and condition vector e of the fear engram dataset
cd ../stim_ap1/repro2/full
python fear_page_scatter.py page_data/mvi_data.json   # fear_page_embedding.png, fear_page_e.png, fear_page_dial.png
python fear_dist_mean.py                              # fear_dist_mean.png
python exp_dist_mean.py page_data/exp_dist_data.json  # shift / distance ratio on KA, Fear and MS
```

The tables these commands read are listed below.

| File | What it holds | Written by |
|---|---|---|
| `fold4/cache/scores_atac.pkl`, `scores_rna.pkl` | Predictions, observations and scores of every model on folds 3 and 4 | `fold4/compare_folds.py` |
| `stim_de/ablation/*.tsv`, `stim_de/ablation_RNA/*.tsv` | r of each stimulated pseudobulk in each setting | `stim_de/ablation_metrics.py` |
| `stim_de/obs_ceiling/*.tsv`, `stim_de/obs_ceiling_RNA/*.tsv` | Split-half ceiling | `stim_de/obs_ceiling.py` |
| `stim_ap1/repro2/full/page_data/mvi_data.json` | First two principal components of the embedding and of e | `mvi_export.py` |
| `stim_ap1/repro2/full/e_Fear.npz`, `Fear/spec_groups.json` | e of the fear engram metacells and their groups | `e_compute.py`, `e_mid.py`, `spec_prep.py` |
| `stim_ap1/repro2/full/page_data/exp_dist_data.json` | Centroid distances on KA, Fear and MS | `exp_dist_export.py` |

## Run the whole pipeline

The full pipeline needs a SLURM cluster with GPUs. The steps below are in the order they were run. Scripts ending in `.sh` or `.sbatch` are submitted with `sbatch`. Task lists (`tasks*.txt`) are run by `scooby_bench/worker.sh <task list>`, or by the worker script in the same folder.

### Environments

- `scooby_venv`, built by `scooby_bench/install_venv.sh` and loaded by `scooby_bench/env_scooby.sh` (`$SPY`).
- `venv`, with the Bolero package (version 0.0.36) and `bolerodata`, loaded by `bench/env.sh` (`$PY`).
- `ag2_bench/venv`, with `alphagenome` 2.0.0.
- `de_venv`, with `pydeseq2`.

### Inputs you must download

| Input | Where the scripts look for it |
|---|---|
| Scooby training data, Zenodo records 15517072 and 15517764 | `scooby_bench/data/` (run `scooby_bench/fetch_zenodo.py` and `fetch_zenodo_train.py`) |
| Scooby weights, `johahi/neurips-scooby` on Hugging Face | `hf/hub/` |
| Bolero data, `arcinstitute/bolero-data` on Hugging Face | `bolerodata/hf/` (`scooby_bench/fetch_bolero.py` and `stim_ap1/fetch_all.py` fetch part of it, the rest with `bolerodata`) |
| Bolero weights, `arcinstitute/bolero-models` (Borzoi10M, Borzoi10M-Gene, Bolero10M+AP1, Bolero10M+AP1-Gene) | `bolerodata/hf/` |
| Flashzoi replicate 0 trunk | `wmb/model/Borzoi/flashzoi_checkpoints/fold_0.renamed.pt` |
| hg38 and mm10 FASTA | `ref_ucsc/hg38.fa`, `external/zemke_train/ref/hg38.analysisSet.fa`, `external/genome/mm10.fa` |
| Borzoi fold file `sequences_human.bed.gz` | `external/zemke_train/splits/` |
| NeurIPS BMMC multiome, GEO GSE194122 | `ag2_bench/cells/GSE194122_multiome.h5ad` |
| AlphaGenome API key | `$ALPHAGENOME_API_KEY` or `~/.alphagenome_api_key` |

### A. Seen cell type, unseen DNA (Figures 1 to 3)

1. Benchmark sets of fold 3. `scooby_bench/prep.py`.
2. Published Scooby. `scooby_bench/run_scooby.py` (task list `tasks_scooby.txt`) for ATAC, and `scooby_wholegene/run_scooby_wholegene.py` (`infer.sbatch`) for the whole-gene RNA readout.
3. Bolero pseudobulks with one cell type each and no shared metacell. `bmmc_fold3/make_records.py`.
4. Retrain Bolero with test fold 3 and validation fold 4. `bmmc_fold3/train.sbatch clean 0` for the model trained with the reference signal, and `train.sbatch clean 0 --no-signal` for the ablation. `bmmc_fold3/watch.py` copies the best checkpoint and writes the inference task list.
5. Retrain the gene head. `bmmc_fold3/gene/make_gene_table.py`, then `gene/train_gene.sbatch --arm signal|nosignal --max-epochs 20`.
6. Reference signal of the retrained Bolero. `scooby_ref/refcheck/build_p0_track.py`.
7. Inference on fold 3. `bmmc_fold3/infer_worker.sh` for ATAC (then `bmmc_fold3/refp0_rerun.sbatch` for the signal-aware mode on both folds), `bmmc_fold3/gene/gene_worker.sbatch` for RNA, `bmmc_fold3/infer_b10m.sbatch` and `scooby_bench/tasks_bolero*.txt` for Bolero-10M.
8. Fold 4. `fold4/prep_fold4.py`, then `fold4/worker.sbatch` runs `fold4/tasks.txt` for every model.
9. AlphaGenome 2. In `ag2_bench/`, run `ag2_conditions.py`, `make_windows.py`, `make_cells.py`, then `run_ag2.py --arm ref` and `run_ag2.py --arm cells`. For fold 4, repeat `make_windows.py` and `run_ag2.py` with `AG2_ROOT=fold4/ag2 BENCH_SETS=fold4/sets BENCH_FOLD=4`.
10. Scores. `RESCORE=1 python fold4/compare_folds.py` writes `fold4/cache/scores_*.pkl`.
11. Figures. `python fold4/blog_figures.py`.

### B. Unseen cell state (Figure 4)

1. Peaks and windows of the training folds. `bench/regions.py`, `bench/prep_train.py`.
2. Pseudobulks. `bench/find_mixed.py` drops pseudobulks that mix control and stimulated metacells. `stim_rna/prep.py` and `bench/make_canonical_units.py` keep pseudobulks that share no metacell and match each to its controls.
3. Observed profiles and counts. `stim_atac/prep.py`, `stim_rna/prep_train_genes.py`, `stim_de/atac_counts.py`, `stim_de/rna_counts.py`.
4. Reconstructed AP-1 score. `stim_ap1/ap1_raw.py` (`run_raw.sh`) averages the per-cell chromVAR score of motif MA0478.2 in each pseudobulk, and `stim_ap1/ap1_scale.py` converts it to a z-score.
5. Model inputs. `stim_ap1/prep_ours.py pooled z_pooled` and `stim_ap1/prep_dnaonly.py`. The shuffled and random AP-1 values are in `stim_ap1/ap1_shuffled.tsv` and `ap1_random_draws.tsv`, with their model inputs in `stim_ap1/states/`.
6. Bolero inference. Task lists `stim_atac/atac_tasks.txt`, `stim_rna/stim_train_tasks.txt`, `stim_ap1/tasks_*.txt` and `stim_ap1/rna/tasks_rna_*.txt`.
7. Scores. `stim_ap1/post.sh`, `post_dna.sh`, `stim_de/ablation/run.sh`, `post_random.sh`, `post_shuffle.sh`, and `stim_de/ablation_RNA/run.sh`, `post_noref.sh` convert the predictions and run `stim_de/hicov.py` and `stim_de/ablation_metrics.py`. `stim_de/obs_ceiling.sh <dataset>` computes the split-half ceiling (`MOD=ATAC` or `MOD=RNA`, `UNITS=_canon`).
8. Figure. See the commands above.

### C. Cell embedding and condition vector (Figures 5 and 6)

In `stim_ap1/repro2/full/`.

1. `spec_prep.py` defines the 24 h Trap− and Trap+ groups of each cell type.
2. `e_compute.sh`, then `e_mid.sh`, compute the condition vector e of every metacell. `e_mid.sh` must run after `e_compute.sh`.
3. `mvi_export.py page_data/mvi_data.json`, then `fear_page_scatter.py` and `fear_dist_mean.py`.
4. For KA, Fear and MS, `stim_de/export.py`, `e_exp.sh`, `exp_dist_export.py page_data/exp_dist_data.json`, then `exp_dist_mean.py`.

## Scores

All scores are computed on log2(CPM + 1), with CPM normalised within each cell type.

- Across-peak r and across-gene r. Pearson r over the held-out peaks or genes of one cell type, averaged over the 21 cell types.
- Deviation r. Pearson r after subtracting the peak or gene mean and the cell-type mean from predictions and observations.

Scores are computed inside each fold and then averaged over folds 3 and 4.

## Things to know before you rerun

- Some inputs were made by hand or by one-off commands, so no script here rewrites them. They are included as files. These are the task lists, `bmmc_fold3/cells.pkl` (cell to metacell and cell type), `bmmc_fold3/b10m_states_disjoint.joblib`, `scooby_bench/sets/` (pseudobulk purity, model inputs of Bolero-10M, the list of genes used), `ag2_bench/celltype_map.tsv`, and the shuffled and random AP-1 tables and model inputs in `stim_ap1/`.
- The task lists are the ones that were run. They also contain runs that the figures do not use (for example earlier checkpoints, and the EE and Stress datasets).
- For the RNA shuffled and random AP-1 settings with the control embedding, the AP-1 value was drawn once per cell type and group. In every other setting it is one value per stimulated pseudobulk.
- For the retrained Bolero, the reference signal is summed over the 861 metacells of the retraining pseudobulks. The track is built by `scooby_ref/refcheck/build_p0_track.py`. The RNA predictions use it by default. The ATAC predictions use it through `bmmc_fold3/refp0_rerun.sbatch`, which reruns the signal-aware tasks of `bmmc_fold3/tasks.txt` and `fold4/tasks.txt` with this track. Bolero-10M uses the `reference.bw` released by the authors.
- Some helper scripts are imported only for a constant or one function, and import heavy packages (`state_viz/`, `scooby2/compare_scooby2.py`). They are kept so that the code runs as it was run.
- `bench/env.sh` has one library path of the cluster the work was done on. Change it for your system.
- AlphaGenome 2 is run through its API. The responses may change if the service changes.

## Acknowledgement

This benchmark was possible only because the authors of Scooby, Bolero and AlphaGenome 2 released their code, model weights, data and tutorials.

## Licence

MIT. See `LICENSE`. The licence covers the code in this repository. The small tables derived from the released Scooby, Bolero and NeurIPS BMMC data stay under the terms of those releases.
