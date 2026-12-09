"""Bolero gene-count stage on NeurIPS BMMC, Scooby's split (test fold 3, valid fold 4, train 0,1,2,5,6,7), single dataset.
Follows Bolero's tutorial 08 (gene stage) on top of the single-dataset recipe (tutorial 06 defaults): continue from our
retrained BMMC ATAC model (lora_checkpoint_path), output_head_type="gene_count", use_regions="borzoi_gene",
deg_list = Bolero's released NeurIPSBMMC top-15000 HVG list, gene_data_path = log1p-CPM table of our clean pseudobulks
(make_gene_table.py; same recipe as Bolero's released table, verified to 0.004). Everything else = shipped defaults.
usage: train_gene.py --arm signal|nosignal --max-epochs N [--smoke]
"""
import argparse, os, sys
from pathlib import Path
B = "__BENCH_ROOT__"; R = f"{B}/bmmc_fold3"
ap = argparse.ArgumentParser()
ap.add_argument("--arm", choices=["signal", "nosignal"], required=True)
ap.add_argument("--max-epochs", type=int, required=True)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--bench", type=int, default=0, help="speed test: train this many batches, 10 val batches, separate run name")
ap.add_argument("--num-cpus", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 16)))
a = ap.parse_args()
os.environ.setdefault("WANDB_MODE", "offline")
from bolero.tl.model.borzoi import utils as bz_utils
SCOOBY_SPLIT = {"train": [0, 1, 2, 5, 6, 7], "valid": [4], "test": [3]}
if SCOOBY_SPLIT not in bz_utils.FOLD_SPLITS:
    bz_utils.FOLD_SPLITS.append(SCOOBY_SPLIT)
SPLIT_ID = bz_utils.FOLD_SPLITS.index(SCOOBY_SPLIT)
assert bz_utils.BorzoiGeneRegions.fold_splits[SPLIT_ID] == SCOOBY_SPLIT
from bolero import init
from bolero.tl.model.borzoi.train import BorzoiLoRATrainer
from bolero.tl.pseudobulk.paired_pseudobulk import EnsemblePairedPseudobulker
init(num_cpus=a.num_cpus, object_store_memory_gb=48)
SNAP = f"{B}/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
PARQUET = f"{B}/bolerodata/store/standard/metacell_dataset/parquet/NeurIPSBMMC/NeurIPSBMMC-MetaCell-32bp"
RECORDS = f"{R}/records_clean.cov5000000.joblib"
BASE = f"{B}/wmb/model/Borzoi/flashzoi_checkpoints/fold_0.renamed.pt"
atac = f"NeurIPSBMMC-atac-{a.arm}-scoobysplit-clean-rep0"
ATAC_CKPT = f"{R}/runs/{atac}/model/{atac}.lora.best_checkpoint.pt"; assert os.path.exists(ATAC_CKPT)
name = f"NeurIPSBMMC-gene-{a.arm}-scoobysplit-clean-rep0" + ("" if a.max_epochs == 12 else f"-e{a.max_epochs}") + ("-smoke" if a.smoke else "") + (f"-bench{a.bench}-{os.environ.get('SLURM_GPUS_ON_NODE', 'x')}gpu" if a.bench else "")
outdir = Path(f"{R}/gene/runs/{name}"); outdir.mkdir(parents=True, exist_ok=True); os.chdir(outdir)
pb = EnsemblePairedPseudobulker(RECORDS)
config = {
    "output_dir": "model", "savename": name, "wandb_project": "BorzoiGene-NeurIPSBMMC-fold3", "wandb_job_type": "lora", "wandb_name": name,
    "dataset_path": PARQUET, "fold_split_id": SPLIT_ID, "pseudobulk_records": RECORDS,
    "base_checkpoint_path": BASE, "emb_input_features": pb.meta_cell_emb.shape[1] * 2,
    "cond_emb_dim": dict(pb.cond_emb_dims), "signal_model": True,
    # gene stage (tutorial 08)
    "output_head_type": "gene_count", "use_regions": "borzoi_gene", "lora_checkpoint_path": ATAC_CKPT,
    "deg_list": f"{SNAP}/gene_data/NeurIPSBMMC+None.top15000_hvg.joblib",
    "gene_data_path": f"{R}/gene/NeurIPSBMMC.clean.cond_pseudobulk.log1pCPM.feather",
    "max_epochs": a.max_epochs,
}
if a.arm == "nosignal":
    config["nosignal_prob"] = 1.0
if a.smoke:
    config.update({"max_epochs": 1, "warmup_steps": 10, "train_batches": 40, "val_batches": 10})
if a.bench:
    config.update({"max_epochs": 1, "train_batches": a.bench, "val_batches": 10})
config = BorzoiLoRATrainer.make_config(**config)
for k in ["fold_split_id", "output_head_type", "use_regions", "lr", "batch_size", "accumulate_grad", "max_epochs", "warmup_steps",
          "train_batches", "val_batches", "nosignal_prob", "lora_checkpoint_path", "gene_data_path", "deg_list", "_gene_loss_weight"]:
    print(f"{k:22s} {config.get(k)}", flush=True)
trainer = BorzoiLoRATrainer(config)
print("test folds", trainer.test_folds, "valid folds", trainer.valid_folds, "train folds", trainer.train_folds,
      "| gene regions train/valid/test", len(trainer.train_regions), len(trainer.valid_regions), len(trainer.test_regions), flush=True)
trainer.train()
print("DONE", name, flush=True)
