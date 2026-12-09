"""Watcher (CPU SLURM job). Every POLL s:
  1. for each training run (not smoke) whose epoch counter advanced by >= EVERY since its last snapshot (or that just
     finished training): save the best checkpoint's state_dict to ckpt_snap/<tag>/model and append its inference shards
     to tasks.txt (2 modes x 4 shards; DNA-only arm: 1 mode)
  2. keep an overlap inference loop (infer_overlap.sh, 0.3 of GPU memory) running inside every live training job, and
     release claims whose owner job is gone (the bio_ai 4-GPU infer_worker.sh claims from the same list)
  3. when a snapshot's shards are all present, score the newest complete snapshot of every run (score_fold3.py) here,
     write results/score_<time>.tsv and refresh the progress figure
State in watch_state.json; log in logs/watch.log.
"""
import os, json, time, glob, shutil, subprocess, torch

R = "__BENCH_ROOT__/bmmc_fold3"
POLL, EVERY, KEEP = 600, 2, 2
STATE = f"{R}/watch_state.json"; TASKS = f"{R}/tasks.txt"; CLAIMS = f"{R}/claims"
PY = "__BENCH_ROOT__/venv/bin/python"
ENV = "source __BENCH_ROOT__/bench/env.sh"


def log(*a):
    with open(f"{R}/logs/watch.log", "a") as f:
        print(time.strftime("%m-%d %H:%M:%S"), *a, file=f, flush=True)


def short(run):
    p = run.split("-"); return f"{p[2]}-{p[4]}-{p[5]}"


def modes(run):
    return ["none"] if "nosignal" in run else ["none", "ref"]


def complete(tag, run):
    return all(os.path.exists(f"{R}/preds/{tag}-{s}_{k}.npz") for s in modes(run) for k in range(4))


def my_jobs():
    out = subprocess.run(["squeue", "-u", os.environ["USER"], "-h", "-o", "%i %j"], capture_output=True, text=True).stdout.split("\n")
    return {l.split()[0]: l.split()[1] for l in out if l.strip()}


def run_job_ids(jobs):
    """training run name -> job id, from the job names bmmc_<records>[_nosig]_rep<k>"""
    m = {}
    for jid, name in jobs.items():
        if not name.startswith("bmmc_") or name in ("bmmc_watch", "bmmc_infer_worker"): continue
        parts = name.split("_"); rec = parts[1]; nos = "nosig" in parts; rep = parts[-1].replace("rep", "")
        m[f"NeurIPSBMMC-atac-{'nosignal' if nos else 'signal'}-scoobysplit-{rec}-rep{rep}"] = jid
    return m


def ensure_overlap(jobs, procs):
    live = set(run_job_ids(jobs).values())
    for jid in list(procs):
        if procs[jid].poll() is not None or jid not in live:
            procs.pop(jid, None)
    for jid in live:
        if jid not in procs:
            procs[jid] = subprocess.Popen(["srun", f"--jobid={jid}", "--overlap", "-n", "1", "-c", "2", "bash", f"{R}/infer_overlap.sh"],
                                          stdout=open(f"{R}/logs/overlap_{jid}.out", "a"), stderr=subprocess.STDOUT)
            log("overlap loop started in job", jid)


def release_stale(jobs):
    for c in glob.glob(f"{CLAIMS}/*.claim/owner"):
        try:
            owner = open(c).read().strip()
        except OSError:
            continue
        if owner not in jobs:
            shutil.rmtree(os.path.dirname(c), ignore_errors=True); log("released stale claim", c)


def score(state):
    args = [f"Bolero-10M (published, with reference signal)={R}/preds/b10m_bin_*.npz", f"Bolero-10M (published, DNA-only)={R}/preds/b10m_none_*.npz"]
    for run, st in sorted(state.items()):
        done = [t for t in st.get("snaps", []) if complete(t, run)]
        if not done: continue
        tag = done[-1]
        for sig, lab in (("ref", "with reference signal"), ("none", "DNA-only")):
            if sig in modes(run):
                args.append(f"retrained {short(run)} {tag.split('-')[-1]}, {lab}={R}/preds/{tag}-{sig}_*.npz")
    cmd = f"{ENV} && cd {R} && $PY score_fold3.py " + " ".join(f"'{a}'" for a in args) + \
          f" > logs/score_latest.txt 2>&1 && cp score_fold3.tsv results/score_$(date +%m%d_%H%M).tsv && $PY plot_progress.py > /dev/null 2>&1"
    r = subprocess.run(["bash", "-c", cmd]); log("scored, exit", r.returncode)


def main():
    os.makedirs(f"{R}/results", exist_ok=True); os.makedirs(CLAIMS, exist_ok=True)
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    scored = set(); procs = {}
    while True:
        jobs = my_jobs(); rj = run_job_ids(jobs)
        release_stale(jobs); ensure_overlap(jobs, procs)
        for rd in sorted(glob.glob(f"{R}/runs/NeurIPSBMMC-*-rep[0-9]")):
            run = os.path.basename(rd); st = state.setdefault(run, {"last_epoch": 0, "snaps": []})
            ei = glob.glob(f"{rd}/model/*.epoch_info.pt"); ck = glob.glob(f"{rd}/model/*.best_checkpoint.pt")
            if not ei or not ck: continue
            try:
                ep = int(torch.load(ei[0], weights_only=False)["epoch"])
            except Exception as e:
                log("epoch read failed", run, e); continue
            finished = run not in rj
            if ep - st["last_epoch"] < EVERY and not (finished and ep > st["last_epoch"]): continue
            s1 = os.path.getsize(ck[0]); time.sleep(30)
            if os.path.getsize(ck[0]) != s1: continue
            tag = f"{short(run)}-e{ep}"; snap = f"{R}/ckpt_snap/{tag}"
            os.makedirs(f"{snap}/model", exist_ok=True)
            try:
                sd = torch.load(ck[0], map_location="cpu", weights_only=False)["state_dict"]
                torch.save({"state_dict": sd}, f"{snap}/model/snap.best_checkpoint.pt"); del sd
                for c in glob.glob(f"{rd}/model/*.config.json"): shutil.copy(c, f"{snap}/model/")
            except Exception as e:
                log("snapshot failed", run, e); shutil.rmtree(snap, ignore_errors=True); continue
            rec = f"{R}/records_{'author' if '-author-' in run else 'clean'}.cov5000000.joblib"
            with open(TASKS, "a") as f:
                for s in modes(run):
                    for k in range(4):
                        f.write(f"{snap}|{rec}|{R}/preds/{tag}-{s}_{k}.npz|{s}|{k}|4\n")
            st["last_epoch"] = ep; st["snaps"].append(tag)
            for old in st["snaps"][:-KEEP]:
                if complete(old, run) or len(st["snaps"]) > KEEP + 1:
                    shutil.rmtree(f"{R}/ckpt_snap/{old}", ignore_errors=True)
            log("snapshot", tag, "finished" if finished else "", "-> tasks")
            json.dump(state, open(STATE, "w"), indent=1)
        newly = {t for run, st in state.items() for t in st.get("snaps", []) if complete(t, run)} - scored
        if newly:
            score(state); scored |= newly
        time.sleep(POLL)


if __name__ == "__main__":
    main()
