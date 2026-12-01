"""Part 1 Task 7: Naive Bayes versus a linear SVM on labelled reviews.

Settings follow the student guide (TF-IDF with min_df=3, MultinomialNB,
LinearSVC). Both models are fit on the training split only. The five
reported reviews come from the held-out split, where the two models
predict different rating labels.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
REVIEW_CANDIDATES = [
    ROOT / "reviews" / "reviews_labelled.csv",
    Path(r"B:\Projects\ML\Team\CairoGo_common\reviews\reviews_labelled.csv"),
]
# Function words skipped only when choosing which token to quote.
# Negation and contrast words stay eligible because they explain disagreements.
SKIP_TOKENS = {
    "the", "a", "an", "of", "to", "and", "in", "is", "it", "for", "on", "with",
    "my", "this", "that", "was", "were", "be", "at", "as", "from", "or", "we",
    "they", "our", "their", "you", "your", "i", "me", "he", "she", "his", "her",
    "had", "have", "has", "are", "but",
}
NEGATION_HINTS = ("not", "no", "never", "n't", "however", "although")


def find_reviews() -> Path:
    for path in REVIEW_CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "reviews_labelled.csv was not found. Place it at reviews/reviews_labelled.csv."
    )


def load_results() -> dict:
    path = ROOT / "results.json"
    source = path if path.is_file() else ROOT / "results_template.json"
    with source.open(encoding="utf-8") as handle:
        return json.load(handle)


def save_results(payload: dict) -> None:
    with (ROOT / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1)
        handle.write("\n")


def _class_index(classes: np.ndarray, label: str) -> int:
    matches = np.where(classes == label)[0]
    if len(matches) != 1:
        raise RuntimeError(f"Label {label!r} is missing from the fitted classes.")
    return int(matches[0])


def _prefer_token(candidate: dict, best: dict | None) -> bool:
    """Prefer a real opposing content word, then the stronger signal."""
    if best is None:
        return True
    rank = (
        candidate["opposes"],
        not candidate["skipped"],
        candidate["signal"],
    )
    best_rank = (
        best["opposes"],
        not best["skipped"],
        best["signal"],
    )
    return rank > best_rank


def opposing_token(vector, names: np.ndarray, nb: MultinomialNB, svm: LinearSVC, nb_label: str, svm_label: str) -> dict:
    """Token in this review that the two models use in opposite directions."""
    nb_i = _class_index(nb.classes_, nb_label)
    svm_i = _class_index(svm.classes_, svm_label)
    indices = vector.indices
    values = vector.data
    best = None
    for position, feature_index in enumerate(indices):
        weight = float(values[position])
        token = str(names[feature_index])
        svm_gap = float(svm.coef_[svm_i, feature_index] - svm.coef_[nb_i, feature_index]) * weight
        nb_gap = float(nb.feature_log_prob_[nb_i, feature_index] - nb.feature_log_prob_[svm_i, feature_index]) * weight
        # Both gaps positive: SVM evidence for its label, NB evidence for its label.
        signal = svm_gap + nb_gap
        candidate = {
            "token": token,
            "svm_gap": svm_gap,
            "nb_gap": nb_gap,
            "signal": signal,
            "opposes": svm_gap > 0 and nb_gap > 0,
            "nb_log_prob": float(nb.feature_log_prob_[nb_i, feature_index]),
            "svm_class_log_prob": float(nb.feature_log_prob_[svm_i, feature_index]),
            "skipped": token.lower() in SKIP_TOKENS,
        }
        if _prefer_token(candidate, best):
            best = candidate
    if best is None:
        raise RuntimeError("A disagreement review has no TF-IDF tokens.")
    return best


def explain(token_info: dict, text: str, nb_label: str, svm_label: str) -> str:
    token = token_info["token"]
    lowered = text.lower()
    negation = next((hint for hint in NEGATION_HINTS if re.search(rf"\b{re.escape(hint)}\b", lowered)), None)
    if token_info["opposes"] and negation and negation != token.lower():
        why = (
            f"Negation '{negation}' sits in the review, and '{token}' still pushes the linear SVM "
            f"toward {svm_label} (score gap {token_info['svm_gap']:.2f}) while Naive Bayes gives that "
            f"token a higher log-probability under {nb_label} "
            f"({token_info['nb_log_prob']:.2f} versus {token_info['svm_class_log_prob']:.2f})."
        )
    elif token_info["opposes"]:
        why = (
            f"The token '{token}' raises the linear SVM score for {svm_label} "
            f"(gap {token_info['svm_gap']:.2f}) while Naive Bayes assigns it a higher log-probability "
            f"under {nb_label} ({token_info['nb_log_prob']:.2f} versus {token_info['svm_class_log_prob']:.2f}), "
            f"so the models split on that cue."
        )
    else:
        why = (
            f"No single token supports both labels at once, but '{token}' is the strongest cue in the review: "
            f"its SVM gap toward {svm_label} is {token_info['svm_gap']:.2f} and its Naive Bayes gap toward "
            f"{nb_label} is {token_info['nb_gap']:.2f}, which leaves the two models on different labels."
        )
    if len(why.split()) < 8:
        raise RuntimeError("Disagreement explanation is shorter than 8 words.")
    if nb_label.strip().lower() == svm_label.strip().lower():
        raise RuntimeError("Explanation was built for a case where the labels match.")
    return why


def select_five(frame: pd.DataFrame) -> pd.DataFrame:
    """Five different reviews, preferring different label-pair types."""
    ordered = frame.sort_values("signal", ascending=False)
    chosen_pairs: set[tuple[str, str]] = set()
    chosen_rows = []
    for _, row in ordered.iterrows():
        pair = (str(row["nb_pred"]), str(row["svm_pred"]))
        if pair in chosen_pairs:
            continue
        chosen_pairs.add(pair)
        chosen_rows.append(row)
        if len(chosen_rows) == 5:
            break
    if len(chosen_rows) < 5:
        seen = {row["review_id"] for row in chosen_rows}
        for _, row in ordered.iterrows():
            if row["review_id"] in seen:
                continue
            chosen_rows.append(row)
            seen.add(row["review_id"])
            if len(chosen_rows) == 5:
                break
    if len(chosen_rows) < 5:
        raise RuntimeError("Fewer than 5 held-out reviews have different NB and SVM labels.")
    return pd.DataFrame(chosen_rows)


def run(write: bool = True) -> dict:
    reviews = pd.read_csv(find_reviews())
    needed = {"review_id", "text", "rating_label"}
    if not needed <= set(reviews.columns):
        raise RuntimeError(f"reviews_labelled.csv must contain {sorted(needed)}.")
    reviews = reviews.dropna(subset=["text", "rating_label"]).copy()
    train, heldout = train_test_split(
        reviews,
        test_size=0.2,
        random_state=42,
        stratify=reviews["rating_label"],
    )
    vectorizer = TfidfVectorizer(min_df=3)
    x_train = vectorizer.fit_transform(train["text"].astype(str))
    y_train = train["rating_label"].astype(str)
    nb = MultinomialNB().fit(x_train, y_train)
    svm = LinearSVC(dual="auto", max_iter=5000, random_state=0).fit(x_train, y_train)
    x_held = vectorizer.transform(heldout["text"].astype(str))
    compared = heldout.copy()
    compared["nb_pred"] = nb.predict(x_held)
    compared["svm_pred"] = svm.predict(x_held)
    disagree = compared[compared["nb_pred"] != compared["svm_pred"]].copy()
    names = vectorizer.get_feature_names_out()
    records = []
    for position, row in disagree.iterrows():
        row_index = compared.index.get_loc(position)
        info = opposing_token(x_held[row_index], names, nb, svm, row["nb_pred"], row["svm_pred"])
        why = explain(info, str(row["text"]), str(row["nb_pred"]), str(row["svm_pred"]))
        records.append(
            {
                "review_id": str(row["review_id"]),
                "nb_pred": str(row["nb_pred"]),
                "svm_pred": str(row["svm_pred"]),
                "why": why,
                "signal": float(info["signal"]),
                "token": info["token"],
            }
        )
    picked = select_five(pd.DataFrame(records))
    items = [
        {
            "review_id": str(row.review_id),
            "nb_pred": str(row.nb_pred),
            "svm_pred": str(row.svm_pred),
            "why": str(row.why),
        }
        for row in picked.itertuples(index=False)
    ]
    if len({item["review_id"] for item in items}) != 5:
        raise RuntimeError("The five disagreements are not five different reviews.")
    summary = {
        "n_reviews": int(len(reviews)),
        "n_train": int(len(train)),
        "n_heldout": int(len(heldout)),
        "n_disagreements_heldout": int(len(disagree)),
        "heldout_nb_accuracy": float((compared["nb_pred"] == compared["rating_label"]).mean()),
        "heldout_svm_accuracy": float((compared["svm_pred"] == compared["rating_label"]).mean()),
        "review_disagreements": items,
    }
    if write:
        results = load_results()
        results["review_disagreements"] = items
        save_results(results)
    return summary


def main() -> None:
    summary = run(write=True)
    public = {key: summary[key] for key in (
        "n_reviews", "n_train", "n_heldout", "n_disagreements_heldout",
        "heldout_nb_accuracy", "heldout_svm_accuracy", "review_disagreements",
    )}
    print(json.dumps(public, indent=2))


if __name__ == "__main__":
    main()
