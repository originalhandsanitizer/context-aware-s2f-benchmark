"""Download what the pooled AP-1 scaling needs, for every record of Borzoi10M/Bolero10M+AP1:
cross-dataset chromVAR (per dataset), cell/metacell maps and the full pseudobulk records (per record)."""
import json, sys
from bolerodata._sync import localize
M = sys.argv[1]
recs = json.load(open(f"{M}/Bolero10M+AP1/config.json"))["dataset_records"]
names = sorted({r.split("+")[0] if r.split("+")[-1] == "Control" else r for r in recs})
dsets = sorted({n.split("+")[0] for n in names})
for n in names:
    for p in (f"standard/metacell_dataset/adata/metadata_and_coords/{n}.cell.h5ad", f"standard/metacell_dataset/adata/metadata_and_coords/{n}.metacell.h5ad",
              f"standard/embedding/coverage_pseudobulk_with_condition/{n}/pseudobulk_records_and_cond.cov5000000.joblib"):
        try: print(localize(p), flush=True)
        except Exception as e: print("FAIL", p, e, flush=True)
for d in sorted(dsets, key=lambda d: d.startswith(("Zu2023", "Li2023"))):
    try: print(localize(f"standard/embedding/cross_dataset_chromvar/{d}.h5ad"), flush=True)
    except Exception as e: print("FAIL", d, e, flush=True)
print("ALL DONE", flush=True)
