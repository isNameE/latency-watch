"""Compare a global MAD baseline with a one-sided load-adjusted detector."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

SEED = 408
ALPHA = .02


def make_data(seed=SEED, n=1800):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    load = np.clip(.52 + .31 * np.sin(2 * np.pi * t / 288) + rng.normal(0, .05, n), .01, .99)
    normal = 42 + 76 * load + 12 * load ** 2 + rng.normal(0, 3.5, n)
    spikes = rng.random(n) < .045
    latency = np.maximum(normal + spikes * rng.uniform(8, 41, n), 1)
    return pd.DataFrame({"timestamp": pd.date_range("2025-01-06", periods=n, freq="5min", tz="UTC"),
                         "load": load, "latency_ms": latency, "is_spike": spikes})


def split(data):
    a, b = int(.5 * len(data)), int(.75 * len(data))
    return data.iloc[:a].copy(), data.iloc[a:b].copy(), data.iloc[b:].copy()


def features(frame):
    load = frame.load.to_numpy()
    return np.column_stack((load, load * load))


def _calibration_and_test_scores(reference, cal, test):
    """Fit on known normal training points; do not read labels of the test set."""
    ref = reference.loc[~reference.is_spike]
    val = cal.loc[~cal.is_spike]
    if min(len(ref), len(val)) < 20:
        raise ValueError("need at least twenty known-normal rows in train and calibration")
    center = ref.latency_ms.median()
    spread = max(1.0, float(median_abs_deviation(ref.latency_ms, scale="normal")))
    regressor = HuberRegressor().fit(features(ref), ref.latency_ms)

    def global_mad(frame):
        return (frame.latency_ms.to_numpy() - center) / spread

    def residual(frame):
        return frame.latency_ms.to_numpy() - regressor.predict(features(frame))

    funcs = {"global_mad": global_mad, "load_residual": residual}
    return ({k: f(val) for k, f in funcs.items()}, {k: f(test) for k, f in funcs.items()})


def _threshold(values, budget):
    if not np.isfinite(budget) or not 0 < budget < 1:
        raise ValueError("budget must be finite and strictly between zero and one")
    return float(np.quantile(values, 1 - budget, method="higher"))


def normal_scores(reference, cal, test):
    calibration_scores, test_scores = _calibration_and_test_scores(reference, cal, test)
    return {k: _threshold(v, ALPHA) for k, v in calibration_scores.items()}, test_scores


def budget_curve(reference, cal, test, budgets=(.005, .01, .02, .05)):
    """Audit prespecified alert budgets; thresholds never use test observations.

    The test labels are used only for the retrospective counts, not for choosing
    an operating point. Each detector is fitted once for the whole grid.
    """
    calibration_scores, test_scores = _calibration_and_test_scores(reference, cal, test)
    actual = test.is_spike.to_numpy(dtype=bool)
    rows = []
    for budget in budgets:
        for method, scores in test_scores.items():
            cut = _threshold(calibration_scores[method], budget)
            flag = scores > cut
            tp = int(np.sum(actual & flag))
            fp = int(np.sum(~actual & flag))
            fn = int(np.sum(actual & ~flag))
            rows.append({"method": method, "budget": float(budget), "threshold": cut,
                         "true_alerts": tp, "false_alerts": fp, "missed": fn,
                         "normal_count": int((~actual).sum()),
                         "false_alarm_rate": fp / (~actual).sum() if (~actual).any() else np.nan,
                         "recall": tp / (tp + fn) if tp + fn else np.nan})
    return pd.DataFrame.from_records(rows)


def evaluate(reference, cal, test):
    thresholds, scores = normal_scores(reference, cal, test)
    out = test.copy()
    rows = []
    for model, score in scores.items():
        estimate = score > thresholds[model]
        out[model + "_score"] = score
        out[model + "_flag"] = estimate
        actual = test.is_spike.to_numpy()
        normal = ~actual
        rows.append((model, thresholds[model],
                     precision_score(actual, estimate, zero_division=0),
                     recall_score(actual, estimate, zero_division=0),
                     f1_score(actual, estimate, zero_division=0),
                     average_precision_score(actual, score),
                     float(estimate[normal].mean())))
    metrics = pd.DataFrame(rows, columns=["method", "threshold", "precision",
                                         "recall", "f1", "avg_precision", "false_alarm_rate"])
    return metrics.set_index("method"), out


def draw(out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    truth = out.loc[out.is_spike]
    for ax, method in zip(axes, ("global_mad", "load_residual")):
        alerts = out.loc[out[method + "_flag"]]
        ax.plot(out.timestamp, out.latency_ms, label="Задержка", lw=.9, color="#51606b")
        ax.scatter(truth.timestamp, truth.latency_ms, s=35, marker="o",
                   facecolors="none", edgecolors="#0b6665", label="Внесённый всплеск")
        ax.scatter(alerts.timestamp, alerts.latency_ms, s=20, marker="x",
                   color="#c43b1d", label="Тревога")
        ax.set(title={"global_mad": "Общий порог", "load_residual": "Порог с учётом нагрузки"}[method], ylabel="Задержка, мс")
        ax.legend(loc="upper left")
    axes[-1].set_xlabel("Время, UTC")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = make_data()
    train, cal, test = split(data)
    metrics, out = evaluate(train, cal, test)
    data.to_csv(args.out / "synthetic_latency.csv", index=False)
    out.to_csv(args.out / "holdout_predictions.csv", index=False)
    metrics.to_csv(args.out / "metrics.csv")
    budget_curve(train, cal, test).to_csv(args.out / "alert_budgets.csv", index=False)
    print(f"train={len(train)}, calibration={len(cal)}, test={len(test)}, holdout spikes={test.is_spike.sum()}")
    print(metrics.round(4).to_string())
    draw(out).savefig(args.out / "alarms.png", dpi=150)


if __name__ == "__main__":
    main()
