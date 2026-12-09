"""Single-dataset Bolero on NeurIPSBMMC, ATAC, author's production single-dataset config (tutorial 06:
defaults + max_epochs 20), with the genomic split changed to Scooby's: test fold 3, valid fold 4, train 0,1,2,5,6,7.
The split is appended to bolero's FOLD_SPLITS at runtime (no edit of the installed package); everything else is the
shipped default (lr 5e-5, warmup 500, 5000 train / 300 val batches per epoch, batch 4, grad accumulation 2,
signal_model True, no early stopping, best checkpoint kept).

usage: train_bmmc.py --records {clean,author} --rep N [--max-epochs 20] [--smoke]
"""
import argparse, os, sys
from pathlib import Path

B = "__BENCH_ROOT__"
ap = argparse.ArgumentParser()
ap.add_argument("--records", choices=["clean", "author"], required=True)
ap.add_argument("--rep", type=int, required=True)
ap.add_argument("--max-epochs", type=int, default=20)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--no-signal", action="store_true", help="train without the reference-signal encoder (pure DNA model)")
ap.add_argument("--num-cpus", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 16)))
a = ap.parse_args()

os.environ.setdefault("WANDB_MODE", "offline")
from bolero.tl.model.borzoi import utils as bz_utils
SCOOBY_SPLIT = {"train": [0, 1, 2, 5, 6, 7], "valid": [4], "test": [3]}
if SCOOBY_SPLIT not in bz_utils.FOLD_SPLITS:
    bz_utils.FOLD_SPLITS.append(SCOOBY_SPLIT)
SPLIT_ID = bz_utils.FOLD_SPLITS.index(SCOOBY_SPLIT)
assert bz_utils.BorzoiRegions.fold_splits[SPLIT_ID] == SCOOBY_SPLIT

from bolero import init
from bolero.tl.model.borzoi.train import BorzoiLoRATrainer
from bolero.tl.pseudobulk.paired_pseudobulk import EnsemblePairedPseudobulker

init(num_cpus=a.num_cpus, object_store_memory_gb=48)

PARQUET = f"{B}/bolerodata/store/standard/metacell_dataset/parquet/NeurIPSBMMC/NeurIPSBMMC-MetaCell-32bp"
RECORDS = f"{B}/bmmc_fold3/records_{a.records}.cov5000000.joblib"
BASE = f"{B}/wmb/model/Borzoi/flashzoi_checkpoints/fold_0.renamed.pt"
name = f"NeurIPSBMMC-atac-{'nosignal' if a.no_signal else 'signal'}-scoobysplit-{a.records}-rep{a.rep}" + ("-smoke" if a.smoke else "")
outdir = Path(f"{B}/bmmc_fold3/runs/{name}"); outdir.mkdir(parents=True, exist_ok=True)
os.chdir(outdir)

pb = EnsemblePairedPseudobulker(RECORDS)
config = {
    "output_dir": "model", "savename": name, "wandb_project": "BorzoiSignal-NeurIPSBMMC-fold3",
    "wandb_job_type": "lora", "wandb_name": name,
    "dataset_path": PARQUET, "fold_split_id": SPLIT_ID, "pseudobulk_records": RECORDS,
    "base_checkpoint_path": BASE, "emb_input_features": pb.meta_cell_emb.shape[1] * 2,
    "cond_emb_dim": dict(pb.cond_emb_dims), "signal_model": True,
    "max_epochs": a.max_epochs,
}
if a.no_signal:
    config["nosignal_prob"] = 1.0                 # reference signal dropped on every step = pure DNA model (signal_model=False crashes in bolero)
if a.smoke:
    config.update({"max_epochs": 1, "warmup_steps": 10, "train_batches": 60, "val_batches": 10})
config = BorzoiLoRATrainer.make_config(**config)
for k in ["fold_split_id", "lr", "batch_size", "accumulate_grad", "max_epochs", "warmup_steps", "train_batches", "val_batches",
          "signal_model", "emb_input_features", "cond_emb_dim", "lora_preset", "lora_scale", "nosignal_prob"]:
    print(f"{k:20s} {config.get(k)}", flush=True)
print("split", bz_utils.FOLD_SPLITS[SPLIT_ID], "| records", RECORDS, "| n pseudobulks", len(pb.pseudobulk_records), flush=True)
trainer = BorzoiLoRATrainer(config)
print("test folds", trainer.test_folds, "valid folds", trainer.valid_folds, "train folds", trainer.train_folds,
      "| regions train/valid/test", len(trainer.train_regions), len(trainer.valid_regions), len(trainer.test_regions), flush=True)
trainer.train()
print("DONE", name, flush=True)
