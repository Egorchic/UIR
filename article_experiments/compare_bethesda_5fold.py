import json

import pandas as pd

from .data import PROJECT_ROOT, load_eutirads_dataset
from .run_benchmark import load_split

from .representation_geometry_v2 import (
    matched_bethesda,
    load_fasttext_model,
    vectorize_texts,
)


RESULTS = PROJECT_ROOT / "article_results"

RUNS = RESULTS / "runs"

OUTPUT = RESULTS / "representation_geometry_v2"

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "best_model"
    / "ft_skipgram_dim200_minn2_maxn5.bin"
)


def main():
    df = load_eutirads_dataset()
    splits = pd.read_csv(RESULTS / "splits.csv")

    model = load_fasttext_model(MODEL_PATH)

    embeddings = vectorize_texts(
        model,
        df["text_model"],
    )

    rows = []

    for split_id in sorted(splits["split_id"].unique()):
        split_id = int(split_id)

        train, test = load_split(
            df=df,
            splits=splits,
            split_id=split_id,
        )

        seed = int(
            splits.loc[
                splits["split_id"] == split_id,
                "seed",
            ].iloc[0]
        )

        result = matched_bethesda(
            x_train=embeddings[train.index.to_numpy()],
            x_test=embeddings[test.index.to_numpy()],
            train=train,
            test=test,
            split_id=split_id,
            seed=seed,
        )

        native_path = (
            RUNS
            / "native_fasttext_optimized"
            / f"split_{split_id:02d}"
            / "metrics.json"
        )

        with native_path.open(
            encoding="utf-8"
        ) as file:
            native_metrics = json.load(file)

        bethesda_score = result["macro_f1_2_5"]

        native_score = native_metrics["macro_f1_2_5"]

        rows.append({
            **result,
            "bethesda_macro_f1": bethesda_score,
            "native_macro_f1": native_score,
            "delta": bethesda_score - native_score,
        })

    result = pd.DataFrame(rows)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    result.to_csv(
        OUTPUT / "bethesda_5fold_vs_native.csv",
        index=False,
        encoding="utf-8-sig",
    )

    columns = [
        "bethesda_macro_f1",
        "native_macro_f1",
        "delta",
    ]

    print(result[["split_id", *columns]].to_string(index=False))

    print("\n=== SUMMARY ===")
    print(result[columns].agg(["mean", "std"]))

    print("\nWins Bethesda:", (result["delta"] > 0).sum())
    print("Wins Native:", (result["delta"] < 0).sum())


if __name__ == "__main__":
    main()