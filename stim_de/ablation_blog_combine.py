"""Blog Figure 5: the ATAC and RNA ablation panels (ablation_figure.py, OUTTAG=_blog5) stacked into one image.
The legend is kept once (top, from the ATAC panel); the RNA panel is cut below its legend.
usage: $SPY stim_de/ablation_blog_combine.py -> stim_de/figures/ablation_blog_fig5.png"""
import numpy as np
from PIL import Image
FIG = "__BENCH_ROOT__/stim_de/figures"
a = Image.open(f"{FIG}/ablation_metrics_blog5_light.png").convert("RGB"); r = Image.open(f"{FIG}/ablation_metrics_RNA_blog5_light.png").convert("RGB")
ink = (np.asarray(r).min(2) < 250).any(1); rows = np.flatnonzero(ink)                 # rows with any ink
gaps = np.flatnonzero(np.diff(rows) > 40); cut = (rows[gaps[0]] + rows[gaps[0] + 1]) // 2   # first wide white band = below the legend
r = r.crop((0, cut, r.width, r.height)); w = max(a.width, r.width)
out = Image.new("RGB", (w, a.height + r.height), "white"); out.paste(a, (0, 0)); out.paste(r, (0, a.height))
out.save(f"{FIG}/ablation_blog_fig5.png", dpi=(250, 250)); print(out.size, "cut at", cut)
