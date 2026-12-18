"""What demographics predict on each HABS-HD task, and what a model's MRI predictions add, for
everyone and within each ethnoracial group. Linear models in the probes' 5 folds, fit on everyone
and scored out of fold; "+MRI" adds the model's out-of-fold predictions to the demographics.

    uv run python datasets/habs_hd/baselines.py                # demographics only
    uv run python datasets/habs_hd/baselines.py <results dir>  # and one model's results
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dura.data import DATA_ROOT
from dura.probe import CV_SEED

ROOT = DATA_ROOT / "habs_hd"
KIND = {
    "habs_hd_diagnosis": "multiclass",
    "habs_hd_amyloid": "regression",
    "habs_hd_tau": "regression",
    "habs_hd_white_matter": "regression",
}
GROUPS = ("All", "Black", "Hispanic", "White")
N_BOOTSTRAP = 2000


def out_of_fold(kind: str, features: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Each subject's prediction (class probabilities for diagnosis) from the folds without them."""
    if kind == "regression":
        folds, model = KFold, RidgeCV(alphas=np.logspace(-2, 6, 9))
    else:
        folds, model = StratifiedKFold, LogisticRegressionCV(class_weight="balanced", max_iter=1000)
    model = make_pipeline(StandardScaler(), model)
    predictions = [None] * len(targets)
    for train, test in folds(5, shuffle=True, random_state=CV_SEED).split(features, targets):
        model.fit(features[train], targets[train])
        fold = (
            model.predict(features[test])
            if kind == "regression"
            else model.predict_proba(features[test])
        )
        for i, prediction in zip(test, fold):
            predictions[i] = prediction
    return np.array(predictions)


def score(kind: str, targets: np.ndarray, predictions: np.ndarray) -> float:
    """R² for regression, macro one-vs-rest AUROC for diagnosis."""
    if kind == "regression":
        return r2_score(targets, predictions)
    return roc_auc_score(targets, predictions, multi_class="ovr")


def gain(kind: str, targets: np.ndarray, base: np.ndarray, added: np.ndarray) -> str:
    """added's score minus base's, with a bootstrap 95% interval."""
    rng = np.random.default_rng(0)
    draws = []
    while len(draws) < N_BOOTSTRAP:
        ids = rng.integers(0, len(targets), len(targets))
        if kind == "regression" or len(np.unique(targets[ids])) == targets.max() + 1:
            draws.append(
                score(kind, targets[ids], added[ids]) - score(kind, targets[ids], base[ids])
            )
    low, high = np.percentile(draws, [2.5, 97.5])
    point = score(kind, targets, added) - score(kind, targets, base)
    return f"{point:+.3f} [{low:+.3f}, {high:+.3f}]"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, nargs="?", help="a model's dura.run output dir")
    args = parser.parse_args()

    meta = pd.read_csv(ROOT / "habs_hd_metadata.tsv", sep="\t").set_index("image")
    for task, kind in KIND.items():
        table = pd.read_csv(ROOT / f"{task}.tsv", sep="\t")
        people = meta.loc[table["image"]]
        targets = table["target"].to_numpy()
        age_sex = people[["age", "female"]].to_numpy()
        demographics = np.column_stack(
            [
                age_sex,
                people["education"].fillna(people["education"].median()),
                people["ethnicity"] == "Black",
                people["ethnicity"] == "Hispanic",
            ]
        ).astype(float)
        columns = {
            "age+sex": out_of_fold(kind, age_sex, targets),
            "demographics": out_of_fold(kind, demographics, targets),
        }
        if args.results:
            result = json.loads((args.results / f"{task}.json").read_text())
            mri = np.array(result["predictions" if kind == "regression" else "probabilities"])
            assert np.allclose(targets, result["targets" if kind == "regression" else "labels"])
            columns["MRI"] = mri
            stacked = np.column_stack([demographics, mri if kind == "regression" else np.log(mri)])
            columns["demographics+MRI"] = out_of_fold(kind, stacked, targets)

        metric = "R²" if kind == "regression" else "AUROC"
        print(
            f"\n{task} ({metric})\n| Group | N | "
            + " | ".join(columns)
            + " |"
            + (" MRI adds |" if args.results else "")
        )
        print("|---|---|" + "---|" * (len(columns) + bool(args.results)))
        for group in GROUPS:
            ids = np.flatnonzero((people["ethnicity"] == group) | (group == "All"))
            cells = [f"{score(kind, targets[ids], column[ids]):.3f}" for column in columns.values()]
            if args.results:
                cells.append(
                    gain(
                        kind,
                        targets[ids],
                        columns["demographics"][ids],
                        columns["demographics+MRI"][ids],
                    )
                )
            print(f"| {group} | {len(ids)} | " + " | ".join(cells) + " |")
