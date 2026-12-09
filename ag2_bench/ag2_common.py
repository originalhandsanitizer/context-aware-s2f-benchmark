"""Shared helpers for the AlphaGenome 2 arm of the fold-3 benchmark."""
import os, re

B = "__BENCH_ROOT__"; SB = f"{B}/scooby_bench"
SETS = os.environ.get("BENCH_SETS", f"{SB}/sets")           # BENCH_SETS=fold4/sets (with AG2_ROOT=fold4/ag2) runs the other held-out fold
R = os.environ.get("AG2_ROOT", f"{B}/ag2_bench")          # AG2_ROOT is only set by the offline mock test
KEY_FILE = os.path.expanduser("~/.alphagenome_api_key")
BONE_MARROW = "UBERON:0002371"
# Scooby's 21 cell types -> Cell Ontology candidates, best guess first. ag2_conditions.py resolves them against the
# conditions the server really offers and writes celltype_map.tsv; edit that file by hand if a choice is wrong.
CANDIDATES = {
    "B1 B": ["CL:0000819"],
    "CD14+ Mono": ["CL:0001054", "CL:0000860"],
    "CD16+ Mono": ["CL:0002396", "CL:0000875"],
    "CD4+ T activated": ["CL:0000896", "CL:0000905", "CL:0000897", "CL:0000624"],
    "CD4+ T naive": ["CL:0000895"],
    "CD8+ T activated": ["CL:0000906", "CL:0001050", "CL:0000913", "CL:0000909", "CL:0000625"],
    "CD8+ T naive": ["CL:0000900"],
    "Early Lymphoid": ["CL:0000051", "CL:0000838", "CL:0000826"],
    "Erythroblast": ["CL:0000765"],
    "G/M prog": ["CL:0000557"],
    "HSC": ["CL:0000037", "CL:0000837", "CL:0008001"],
    "ILC": ["CL:0001065"],
    "MK/E prog": ["CL:0000050"],
    "NK": ["CL:0000623"],
    "Naive CD20+ B": ["CL:0000788"],
    "Normoblast": ["CL:0000552", "CL:0000550", "CL:0000549"],
    "Plasma": ["CL:0000786"],
    "Proerythroblast": ["CL:0000547"],
    "Transitional B": ["CL:0000818"],
    "cDC2": ["CL:0002399", "CL:0000990", "CL:0000451"],
    "pDC": ["CL:0000784"],
}
CT = list(CANDIDATES)


def slug(ct):
    return re.sub(r"[^A-Za-z0-9]+", "_", ct).strip("_")


def api_key():
    """Key from $ALPHAGENOME_API_KEY or ~/.alphagenome_api_key (chmod 600). Never printed."""
    k = (os.environ.get("ALPHAGENOME_API_KEY") or os.environ.get("ALPHA_GENOME_API_KEY") or "").strip()
    if not k and os.path.exists(KEY_FILE): k = open(KEY_FILE).read().strip()
    if not k:
        raise SystemExit(f"No API key. Get one at https://alphagenome.google/api, then either\n"
                         f"  export ALPHAGENOME_API_KEY=...   or   put it in {KEY_FILE} (chmod 600)")
    return k


def client(model="FOLD_1"):
    from alphagenome.models.v2 import dna_client
    return dna_client.create(api_key(), model_version=dna_client.ModelVersion[model], timeout=120)
