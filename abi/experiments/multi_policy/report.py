"""Summarize geometry and held-out comparisons; optionally render plots."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from abi.sales import synthetic_market
from abi.sales.calibration import encode, NAMES
from abi.simformer.data import RADIUS
from .design import POLICY_NAMES, K, P

ARMS = ("pooled", "independent", "repeat", "panel")


def paired_comparison(out, seed=0, bootstrap=2000):
    """Resample independent test markets (not five correlated single rows)."""
    dataset = np.load(out / "dataset.npz")
    truth = dataset["test_phi"]
    n = len(truth)
    scale = RADIUS / np.sqrt(3)
    panel_samples = np.load(out / f"panel_{seed}_posterior.npz")["samples"]
    if panel_samples.ndim != 3 or panel_samples.shape[0] != n or panel_samples.shape[2] != P:
        raise ValueError("Panel posterior rows do not match test markets")
    panel_errors = ((panel_samples.mean(1) - truth) / scale)**2
    rng = np.random.default_rng(13099)
    idx = rng.integers(n, size=(bootstrap, n))
    result = {}
    for arm in ARMS[:-1]:
        raw = np.load(out / f"{arm}_{seed}_posterior.npz")["samples"]
        expected = n if arm == "repeat" else n * K
        if raw.ndim != 3 or raw.shape[0] != expected or raw.shape[2] != P:
            raise ValueError("Posterior rows do not match the test design")
        if arm == "repeat":
            errors = ((raw.mean(1) - truth) / scale)**2
        else:
            samples = raw.reshape(n, K, -1, P)
            errors = (((samples.mean(2) - truth[:, None, :]) / scale)**2).mean(1)
        gain = np.sqrt(errors[idx].mean(1)) - np.sqrt(panel_errors[idx].mean(1))
        lo, hi = np.quantile(gain, [.025, .975], axis=0)
        result[arm] = {name: {"gain_nrmse": float(np.sqrt(errors[:, i].mean()) - np.sqrt(panel_errors[:, i].mean())),
                              "ci95": [float(lo[i]), float(hi[i])]} for i, name in enumerate(NAMES)}
    return result


def summarize(out, seed=0):
    reports = {a: json.loads((out / f"{a}_{seed}.json").read_text()) for a in ARMS}
    geometry = json.loads((out / "geometry.json").read_text())
    gains = paired_comparison(out, seed)
    result = {"reports": reports, "geometry": geometry, "paired_gains": gains}
    (out / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    with (out / "metrics.csv").open("w", newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["parameter","prior_nrmse",*[f"{a}_{m}" for a in ARMS for m in
                        ("posterior_nrmse","coverage90","posterior_sd_ratio")],
                        "pooled_gain_ci95_lower","pooled_gain_ci95_upper",
                        "independent_gain_ci95_lower","independent_gain_ci95_upper",
                        "repeat_gain_ci95_lower","repeat_gain_ci95_upper"])
        for n in NAMES:
            writer.writerow([n,reports["panel"]["metrics"][n]["prior_nrmse"],
                             *[reports[a]["metrics"][n][m] for a in ARMS for m in
                               ("posterior_nrmse","coverage90","posterior_sd_ratio")],
                             *gains["pooled"][n]["ci95"],*gains["independent"][n]["ci95"],*gains["repeat"][n]["ci95"]])
    return result


def plot(out, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.2,"svg.fonttype":"none"})
    reports=result["reports"]; geometry=result["geometry"]; gains=result["paired_gains"]
    y=np.arange(P)
    def save(fig,name):
        for ext in ("png","svg","pdf"):fig.savefig(out/f"{name}.{ext}",dpi=165,bbox_inches="tight")
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,7),layout="constrained")
    prior=np.array([reports["panel"]["metrics"][n]["prior_nrmse"] for n in NAMES])
    for a,c,off in zip(ARMS,("#888888","#ef8c31","#29966a","#287cb2"),(-.24,-.08,.08,.24)):
        vals=np.array([reports[a]["metrics"][n]["posterior_nrmse"] for n in NAMES])
        ax.scatter(vals/prior,y+off,label=a,color=c,s=35)
    ax.axvline(1,color="#555",ls="--",label="prior");ax.set_yticks(y,NAMES);ax.invert_yaxis()
    ax.set_xlabel("NRMSE / NRMSE априорного среднего");ax.grid(axis="x",alpha=.22)
    ax.set_title("Simformer: одна и пять известных ценовых политик (равный бюджет обучения)")
    ax.legend(loc="lower left");save(fig,"nrmse_panel")
    fig,axs=plt.subplots(1,2,figsize=(13,5.5),layout="constrained")
    for ax,(label,g) in zip(axs,geometry.items()):
        for p in POLICY_NAMES:
            ax.plot(np.arange(1,len(g["policies"][p]["singular_values"])+1),
                    g["policies"][p]["singular_values"],marker=".",alpha=.65,label=p)
        a=np.array(g["combined"]["singular_values"])
        ax.plot(np.arange(1,len(a)+1),a,marker="o",color="#242d38",lw=2.2,label="Пять вместе")
        ax.axhline(1,color="#ef8c31",ls="--",label="SNR = 1")
        ax.set_yscale("log");ax.set_title(label+" KPI");ax.set_xlabel("Номер сингулярного значения")
        ax.set_ylabel("Сингулярное значение (шум-норм.)");ax.grid(alpha=.2)
    axs[1].legend(fontsize=8,loc="best");save(fig,"singular_spectrum")
    # Full matrix, common colour scale across old/new observation schemas.
    matrices = {label: np.asarray(g["combined"]["whitened"]) for label, g in geometry.items()}
    limit = max(abs(m).max() for m in matrices.values())
    fig, axs = plt.subplots(1, 2, figsize=(18, 12), layout="constrained")
    for ax, (label, matrix) in zip(axs, matrices.items()):
        g = geometry[label]
        labels = [f"{p}/{x}" for p in POLICY_NAMES for x in g["observations"]]
        im = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_yticks(np.arange(len(labels)), labels, fontsize=6.5)
        ax.set_xticks(np.arange(P), NAMES, rotation=65, ha="right", fontsize=8)
        ax.set_title(label+" KPI")
        for i in range(1, len(POLICY_NAMES)):
            ax.axhline(i*len(g["observations"])-.5,color="#444",lw=.8)
    fig.colorbar(im,ax=axs,label="Шум-нормированная чувствительность",shrink=.8)
    fig.suptitle("Матрицы центральных разностей по пяти политикам (общая цветовая шкала)")
    save(fig,"sensitivity_matrices")
    fig,axs=plt.subplots(1,2,figsize=(13,7),layout="constrained",sharey=True)
    for ax,m,title in [(axs[0],"coverage90","Покрытие 90%-интервалов"),(axs[1],"posterior_sd_ratio","SD posterior / SD prior")]:
        for a,c,off in zip(ARMS,("#888888","#ef8c31","#29966a","#287cb2"),(-.24,-.08,.08,.24)):
            ax.scatter([reports[a]["metrics"][n][m] for n in NAMES],y+off,color=c,label=a,s=35)
        ax.axvline(.9 if m=="coverage90" else 1,color="#555",ls="--");ax.set_yticks(y,NAMES);ax.grid(axis="x",alpha=.22);ax.set_title(title)
    axs[0].invert_yaxis();axs[1].legend(loc="lower left");save(fig,"calibration_uncertainty")
    fig,ax=plt.subplots(figsize=(12,7),layout="constrained")
    for a,c,off in [("pooled","#555555",-.22),("independent","#ef8c31",0),("repeat","#29966a",.22)]:
        vals=np.array([gains[a][n]["gain_nrmse"] for n in NAMES]);ci=np.array([gains[a][n]["ci95"] for n in NAMES])
        ax.errorbar(vals,y+off,xerr=np.maximum(0,np.stack([vals-ci[:,0],ci[:,1]-vals])),fmt="o",label=a+" → panel",color=c,capsize=2)
    ax.axvline(0,color="#777");ax.set_yticks(y,NAMES);ax.invert_yaxis();ax.grid(axis="x",alpha=.22)
    ax.set_xlabel("Выигрыш NRMSE (контроль минус панель), 95% парный bootstrap ДИ")
    ax.legend();ax.set_title("Улучшение восстановления параметров на общих тестовых рынках")
    save(fig,"paired_gain")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("resources/multi_policy"));p.add_argument("--seed",type=int,default=0);p.add_argument("--plot",action="store_true")
    args=p.parse_args()
    result=summarize(args.out,args.seed)
    if args.plot:plot(args.out,result)
