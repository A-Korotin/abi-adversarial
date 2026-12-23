"""Run experiment phases. Outputs are local; no changes to production code."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from abi.sales import synthetic_market
from abi.sales.calibration import encode, NAMES
from abi.simformer.data import RADIUS
from .design import (ExperimentConfig, POLICY_NAMES, POLICIES, K, P, panel, prior_markets,
                     single_dataset, flatten_panel, single_conditions, panel_conditions, sensitivity, repeated_premium)
from .geometry import analyze


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def prepare(out, cfg):
    if (out / "dataset.npz").exists():
        print("Dataset already exists; use a different output for another design", flush=True)
        return
    start = time.perf_counter()
    train_phi = prior_markets(cfg.train_markets, cfg.seed)
    test_phi = prior_markets(cfg.test_markets, cfg.seed + 10)
    train_panel = panel(train_phi, cfg.seed + 2, cfg.workers)
    print("Training panel generated", train_panel.shape, time.perf_counter()-start, flush=True)
    test_panel = panel(test_phi, cfg.seed + 12, cfg.workers)
    print("Heldout panels generated", test_panel.shape, time.perf_counter()-start, flush=True)
    ind_phi, ind_policy, ind_obs = single_dataset(cfg.train_markets * K, cfg.seed + 4, cfg.workers)
    np.savez_compressed(out / "dataset.npz", train_phi=train_phi, train_panel=train_panel,
                        test_phi=test_phi, test_panel=test_panel,
                        ind_phi=ind_phi, ind_policy=ind_policy, ind_obs=ind_obs)
    print("Independent single-policy data generated", ind_obs.shape, time.perf_counter()-start, flush=True)


def repeat_phase(out, cfg):
    """Inference-budget control; repeat one policy five times for same phi."""
    if (out / "repeat_premium.npz").exists():
        print("Repeated-policy dataset already exists", flush=True)
        return
    data = np.load(out / "dataset.npz")
    started = time.perf_counter()
    train = repeated_premium(data["train_phi"], cfg.seed + 30, cfg.workers)
    test = repeated_premium(data["test_phi"], cfg.seed + 31, cfg.workers)
    np.savez_compressed(out / "repeat_premium.npz", train=train, test=test)
    print("Repeated premium panels generated", train.shape, test.shape, time.perf_counter()-started, flush=True)


def sensitivity_phase(out, cfg):
    if (out / "sensitivity.npz").exists():
        data=np.load(out / "sensitivity.npz")["data"]
    else:
        start=time.perf_counter()
        data=sensitivity(cfg)
        np.savez_compressed(out / "sensitivity.npz", data=data)
        print("Sensitivity data", data.shape, time.perf_counter()-start, flush=True)
    write_json(out / "geometry.json", analyze(data, cfg.radius_fraction))


def metric_table(samples, truth):
    center = encode(synthetic_market())
    scale = RADIUS / np.sqrt(3)
    prior = np.sqrt(np.mean(((truth - center) / scale)**2, axis=0))
    posterior = np.sqrt(np.mean(((samples.mean(1) - truth) / scale)**2, axis=0))
    lo, hi = np.quantile(samples, (0.05, 0.95), axis=1)
    coverage = ((lo <= truth) & (truth <= hi)).mean(0)
    sd_ratio = (samples.std(1, ddof=1) / scale).mean(0)
    return {n: dict(prior_nrmse=float(prior[j]), posterior_nrmse=float(posterior[j]),
                    coverage90=float(coverage[j]), posterior_sd_ratio=float(sd_ratio[j]))
            for j, n in enumerate(NAMES)}


def train_phase(out, arm, steps, draws, seed):
    from .estimator import Estimator, fit
    data = np.load(out / "dataset.npz")
    test_phi, test_panel = data["test_phi"], data["test_panel"]
    if arm in ("panel", "repeat"):
        if arm == "repeat":
            repeats = np.load(out / "repeat_premium.npz")
            train_panel, test_panel = repeats["train"], repeats["test"]
        else:
            train_panel = data["train_panel"]
        phi, condition = data["train_phi"], panel_conditions(train_panel)
        truth, test_c = test_phi, panel_conditions(test_panel)
    else:
        if arm == "pooled":
            phi, ids, obs = flatten_panel(data["train_phi"], data["train_panel"])
        else:
            phi, ids, obs = data["ind_phi"], data["ind_policy"], data["ind_obs"]
        condition = single_conditions(ids, obs)
        truth, test_ids, test_obs = flatten_panel(test_phi, test_panel)
        test_c = single_conditions(test_ids, test_obs)
    path=out / f"{arm}_{seed}.msgpack"
    report=out / f"{arm}_{seed}.json"
    if report.exists():
        print("Already completed", arm, flush=True)
        return
    started=time.perf_counter()
    model=Estimator.load(path) if path.exists() else fit(phi,condition,steps=steps,seed=seed)
    if not path.exists():
        model.save(path)
    print("Training done", arm, time.perf_counter()-started, flush=True)
    samples = model.posterior(test_c, draws=draws, steps=50)
    np.savez_compressed(out / f"{arm}_{seed}_posterior.npz", samples=samples)
    metrics=metric_table(samples, truth)
    per_policy={}
    if arm in ("pooled","independent"):
        for j,name in enumerate(POLICY_NAMES):
            per_policy[name]=metric_table(samples[test_ids==j], truth[test_ids==j])
    write_json(report, dict(arm=arm, train_rows=len(phi), test_rows=len(truth),
                            steps=steps, draws=draws, seed=seed, metrics=metrics,
                            per_policy=per_policy, seconds=time.perf_counter()-started))
    print("Evaluation done",arm,time.perf_counter()-started,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["prepare","repeat","sensitivity","train"])
    parser.add_argument("--out",type=Path,default=Path("resources/multi_policy"))
    parser.add_argument("--train-markets",type=int,default=2048)
    parser.add_argument("--test-markets",type=int,default=256)
    parser.add_argument("--sensitivity-replicates",type=int,default=512)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--arm",choices=["pooled","independent","panel","repeat"],default="panel")
    parser.add_argument("--steps",type=int,default=6000)
    parser.add_argument("--draws",type=int,default=32)
    parser.add_argument("--seed",type=int,default=0)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cfg=ExperimentConfig(args.train_markets,args.test_markets,args.sensitivity_replicates,workers=args.workers)
    if args.phase in ("prepare","sensitivity"):
        meta=dict(config=cfg.__dict__,policies=POLICIES.tolist(),policy_names=list(POLICY_NAMES))
        config_path=args.out/"config.json"
        if config_path.exists() and json.loads(config_path.read_text()) != meta:
            raise ValueError("Output directory contains a different experiment design")
        write_json(config_path,meta)
    if args.phase=="prepare":
        prepare(args.out,cfg)
    elif args.phase=="sensitivity":
        sensitivity_phase(args.out,cfg)
    elif args.phase=="repeat":
        repeat_phase(args.out,cfg)
    else:
        train_phase(args.out,args.arm,args.steps,args.draws,args.seed)

if __name__=="__main__":
    main()
