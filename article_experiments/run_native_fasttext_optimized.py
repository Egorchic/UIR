from __future__ import annotations

import argparse
import gc
import json
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold

from .data import (
    DEFAULT_EUTIRADS_DATA,
    PROJECT_ROOT,
    load_eutirads_dataset,
)

from .metrics import calculate_metrics

from .representations.fasttext_native import (
    build_classifier,
    macro_f1_2_5,
    train_native_fasttext,
    vectorize_texts,
)

from .run_benchmark import (
    load_split,
    save_run,
)


# ============================================================
# Пути
# ============================================================

DEFAULT_SPLITS = (
    PROJECT_ROOT
    / "article_results"
    / "splits.csv"
)

DEFAULT_RUNS_DIR = (
    PROJECT_ROOT
    / "article_results"
    / "runs"
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "article_results"
    / "native_fasttext_optimized"
)


# ============================================================
# Новый focused grid
# ============================================================

FASTTEXT_MODEL = "skipgram"

FASTTEXT_DIMS = [
    200,
    300,
]

FASTTEXT_SUBWORD = (
    2,
    5,
)

FASTTEXT_EPOCHS = [
    5,
    10,
    20,
    40,
    80,
]

FASTTEXT_WS = [
    5,
    10,
]

CLASSIFIER_C = [
    0.1,
    1.0,
    10.0,
]

CLASSIFIER_CLASS_WEIGHT = [
    None,
    "balanced",
]


# ============================================================
# Конфигурации
# ============================================================

def generate_configs():
    configs = []

    for (
        dim,
        epoch,
        ws,
    ) in product(
        FASTTEXT_DIMS,
        FASTTEXT_EPOCHS,
        FASTTEXT_WS,
    ):
        configs.append(
            {
                "model": (
                    FASTTEXT_MODEL
                ),

                "dim": int(
                    dim
                ),

                "minn": int(
                    FASTTEXT_SUBWORD[0]
                ),

                "maxn": int(
                    FASTTEXT_SUBWORD[1]
                ),

                "epoch": int(
                    epoch
                ),

                "ws": int(
                    ws
                ),
            }
        )

    return configs


# ============================================================
# Выбор лучшей строки
# ============================================================

def select_best_row(
    cv_results: pd.DataFrame,
):
    """
    Главный критерий — максимальный mean_score.

    При практически одинаковых значениях:
    1. меньшая std;
    2. меньше эпох;
    3. меньшая размерность;
    4. меньшее окно.
    """

    ordered = (
        cv_results
        .sort_values(
            [
                "mean_score",
                "std_score",
                "epoch",
                "dim",
                "ws",
            ],
            ascending=[
                False,
                True,
                True,
                True,
                True,
            ],
        )
        .reset_index(
            drop=True
        )
    )

    return ordered.iloc[0]


def row_to_params(
    row: pd.Series,
):
    return {
        "model": str(
            row["model"]
        ),

        "dim": int(
            row["dim"]
        ),

        "minn": int(
            row["minn"]
        ),

        "maxn": int(
            row["maxn"]
        ),

        "epoch": int(
            row["epoch"]
        ),

        "ws": int(
            row["ws"]
        ),

        "classifier_C": float(
            row[
                "classifier_C"
            ]
        ),

        "classifier_class_weight": (
            None
            if pd.isna(
                row[
                    "classifier_class_weight"
                ]
            )
            else str(
                row[
                    "classifier_class_weight"
                ]
            )
        ),
    }


# ============================================================
# Nested CV
# ============================================================

def tune_native_optimized(
    train_texts,
    train_labels,
    seed: int,
):
    texts = np.asarray(
        list(
            train_texts
        ),
        dtype=object,
    )

    labels = np.asarray(
        list(
            train_labels
        )
    )

    # ============================================================
    # Inner CV только по основным классам 2–5.
    #
    # Класс 1 не входит в целевую Macro-F1 и содержит
    # слишком мало объектов для обычного 5-fold CV.
    #
    # Все объекты класса 1 всегда остаются в inner-train.
    # ============================================================

    primary_mask = np.isin(
        labels,
        [2, 3, 4, 5],
    )

    primary_indices = np.where(
        primary_mask
    )[0]

    class_1_indices = np.where(
        labels == 1
    )[0]

    primary_labels = labels[
        primary_indices
    ]

    inner_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed,
    )

    folds = []

    for (
            primary_train_pos,
            primary_valid_pos,
    ) in inner_cv.split(
        primary_indices,
        primary_labels,
    ):
        inner_train_idx = (
            primary_indices[
                primary_train_pos
            ]
        )

        inner_valid_idx = (
            primary_indices[
                primary_valid_pos
            ]
        )

        # Класс 1 нужен классификатору при обучении,
        # но не участвует в primary validation metric.
        inner_train_idx = np.concatenate(
            [
                inner_train_idx,
                class_1_indices,
            ]
        )

        folds.append(
            (
                inner_train_idx,
                inner_valid_idx,
            )
        )

    folds = list(
        inner_cv.split(
            texts,
            labels,
        )
    )

    configs = (
        generate_configs()
    )

    print()
    print(
        "Focused native fastText search"
    )

    print(
        f"Embedding configs: {len(configs)}"
    )

    print(
        "Epochs: "
        f"{FASTTEXT_EPOCHS}"
    )

    print(
        "Combined configs: "
        f"{len(configs) * len(CLASSIFIER_C) * len(CLASSIFIER_CLASS_WEIGHT)}"
    )

    rows = []

    # --------------------------------------------------------
    # Каждая embedding-конфигурация
    # --------------------------------------------------------

    for (
        config_id,
        ft_params,
    ) in enumerate(
        configs
    ):
        fold_embeddings = []

        for (
            fold_id,
            (
                inner_train_idx,
                inner_valid_idx,
            ),
        ) in enumerate(
            folds
        ):
            inner_train_texts = (
                texts[
                    inner_train_idx
                ]
            )

            inner_valid_texts = (
                texts[
                    inner_valid_idx
                ]
            )

            model = (
                train_native_fasttext(
                    texts=(
                        inner_train_texts
                    ),
                    params=(
                        ft_params
                    ),
                )
            )

            x_train = (
                vectorize_texts(
                    model,
                    inner_train_texts,
                )
            )

            x_valid = (
                vectorize_texts(
                    model,
                    inner_valid_texts,
                )
            )

            fold_embeddings.append(
                {
                    "train_idx": (
                        inner_train_idx
                    ),

                    "valid_idx": (
                        inner_valid_idx
                    ),

                    "x_train": (
                        x_train
                    ),

                    "x_valid": (
                        x_valid
                    ),
                }
            )

            del model
            gc.collect()

        # ----------------------------------------------------
        # На одних embedding перебираем LR
        # ----------------------------------------------------

        for C in CLASSIFIER_C:

            for class_weight in (
                    CLASSIFIER_CLASS_WEIGHT
            ):
                fold_scores = []

                for fold in (
                        fold_embeddings
                ):
                    classifier = (
                        build_classifier(
                            C=C,
                            class_weight=(
                                class_weight
                            ),
                        )
                    )

                    y_train = labels[
                        fold[
                            "train_idx"
                        ]
                    ]

                    y_valid = labels[
                        fold[
                            "valid_idx"
                        ]
                    ]

                    classifier.fit(
                        fold[
                            "x_train"
                        ],
                        y_train,
                    )

                    y_pred = (
                        classifier.predict(
                            fold[
                                "x_valid"
                            ]
                        )
                    )

                    fold_scores.append(
                        macro_f1_2_5(
                            y_valid,
                            y_pred,
                        )
                    )

                row = {
                    "config_id": (
                        config_id
                    ),

                    **ft_params,

                    "classifier_C": float(
                        C
                    ),

                    "classifier_class_weight": (
                        class_weight
                    ),

                    "mean_score": float(
                        np.mean(
                            fold_scores
                        )
                    ),

                    "std_score": float(
                        np.std(
                            fold_scores,
                            ddof=1,
                        )
                    ),
                }

                for fold_id, score in enumerate(
                        fold_scores
                ):
                    row[
                        f"fold_{fold_id}_score"
                    ] = float(
                        score
                    )

                rows.append(
                    row
                )

        print(
            f"embedding config "
            f"{config_id + 1:02d}/"
            f"{len(configs):02d} "
            f"completed | "
            f"epoch={ft_params['epoch']} "
            f"dim={ft_params['dim']} "
            f"ws={ft_params['ws']}"
        )

    cv_results = pd.DataFrame(
        rows
    )

    best_row = (
        select_best_row(
            cv_results
        )
    )

    best_params = (
        row_to_params(
            best_row
        )
    )

    return (
        best_params,
        float(
            best_row[
                "mean_score"
            ]
        ),
        cv_results,
    )


# ============================================================
# Обучение и оценка заданной конфигурации
# ============================================================

def fit_and_evaluate(
    train_texts,
    train_labels,
    test_texts,
    test_labels,
    params: dict,
    ft_fit_texts=None,
):
    """
    ft_fit_texts позволяет менять только порядок
    текстов при unsupervised fastText обучении.

    Классификатор всегда обучается на исходном
    outer-train в исходном порядке.
    """

    if ft_fit_texts is None:
        ft_fit_texts = list(
            train_texts
        )

    ft_params = {
        "model": (
            params[
                "model"
            ]
        ),

        "dim": int(
            params[
                "dim"
            ]
        ),

        "minn": int(
            params[
                "minn"
            ]
        ),

        "maxn": int(
            params[
                "maxn"
            ]
        ),

        "epoch": int(
            params[
                "epoch"
            ]
        ),

        "ws": int(
            params[
                "ws"
            ]
        ),
    }

    model = train_native_fasttext(
        texts=(
            ft_fit_texts
        ),
        params=(
            ft_params
        ),
    )

    x_train = vectorize_texts(
        model,
        train_texts,
    )

    x_test = vectorize_texts(
        model,
        test_texts,
    )

    classifier = build_classifier(
        C=params[
            "classifier_C"
        ],
        class_weight=params[
            "classifier_class_weight"
        ],
    )

    classifier.fit(
        x_train,
        train_labels,
    )

    predictions = (
        classifier.predict(
            x_test
        )
    )

    metrics = (
        calculate_metrics(
            test_labels,
            predictions,
        )
    )

    metadata = {
        "fasttext_vocab_size": int(
            len(
                model.get_words()
            )
        ),

        "embedding_dimension": int(
            model.get_dimension()
        ),
    }

    del model
    gc.collect()

    return {
        "classifier": (
            classifier
        ),

        "predictions": (
            predictions
        ),

        "metrics": (
            metrics
        ),

        "metadata": (
            metadata
        ),
    }


# ============================================================
# Профиль по эпохам
# ============================================================

def run_epoch_sweep(
    cv_results: pd.DataFrame,
    train,
    test,
    split_id: int,
    seed: int,
):
    """
    Для каждого фиксированного epoch:

    1. все остальные параметры выбираются
       ТОЛЬКО по inner CV;
    2. модель обучается на полном outer-train;
    3. оценивается на outer-test.

    ВАЖНО:
    outer-test не используется для выбора
    финального epoch.
    """

    rows = []

    for epoch in FASTTEXT_EPOCHS:

        epoch_cv = (
            cv_results[
                cv_results[
                    "epoch"
                ]
                == epoch
            ]
        )

        best_row = (
            select_best_row(
                epoch_cv
            )
        )

        params = (
            row_to_params(
                best_row
            )
        )

        result = (
            fit_and_evaluate(
                train_texts=(
                    train[
                        "text_model"
                    ]
                ),

                train_labels=(
                    train[
                        "label"
                    ]
                ),

                test_texts=(
                    test[
                        "text_model"
                    ]
                ),

                test_labels=(
                    test[
                        "label"
                    ]
                ),

                params=(
                    params
                ),
            )
        )

        rows.append(
            {
                "split_id": int(
                    split_id
                ),

                "seed": int(
                    seed
                ),

                "epoch": int(
                    epoch
                ),

                "inner_best_score": float(
                    best_row[
                        "mean_score"
                    ]
                ),

                "dim": int(
                    params[
                        "dim"
                    ]
                ),

                "ws": int(
                    params[
                        "ws"
                    ]
                ),

                "classifier_C": float(
                    params[
                        "classifier_C"
                    ]
                ),

                "classifier_class_weight": (
                    params[
                        "classifier_class_weight"
                    ]
                ),

                **result[
                    "metrics"
                ],
            }
        )

        print(
            f"epoch={epoch:>2}: "
            f"inner={best_row['mean_score']:.4f}, "
            f"test={result['metrics']['macro_f1_2_5']:.4f}"
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# Устойчивость к порядку корпуса
# ============================================================

def run_order_stability(
    train,
    test,
    best_params: dict,
    split_id: int,
    seed: int,
    repeats: int,
):
    """
    fastText Python API не предоставляет обычный
    random_state для train_unsupervised.

    При thread=1 проверяем чувствительность
    к детерминированным перестановкам строк
    обучающего корпуса.

    Это НЕ используется для выбора параметров.
    """

    if repeats <= 0:
        return pd.DataFrame()

    original_texts = np.asarray(
        train[
            "text_model"
        ].tolist(),
        dtype=object,
    )

    rows = []

    for repeat in range(
        repeats
    ):
        order_seed = (
            seed
            + 10000
            + repeat
        )

        rng = np.random.default_rng(
            order_seed
        )

        permutation = (
            rng.permutation(
                len(
                    original_texts
                )
            )
        )

        shuffled_texts = (
            original_texts[
                permutation
            ]
        )

        result = (
            fit_and_evaluate(
                train_texts=(
                    train[
                        "text_model"
                    ]
                ),

                train_labels=(
                    train[
                        "label"
                    ]
                ),

                test_texts=(
                    test[
                        "text_model"
                    ]
                ),

                test_labels=(
                    test[
                        "label"
                    ]
                ),

                params=(
                    best_params
                ),

                ft_fit_texts=(
                    shuffled_texts
                ),
            )
        )

        rows.append(
            {
                "split_id": int(
                    split_id
                ),

                "outer_seed": int(
                    seed
                ),

                "repeat": int(
                    repeat
                ),

                "order_seed": int(
                    order_seed
                ),

                "epoch": int(
                    best_params[
                        "epoch"
                    ]
                ),

                "dim": int(
                    best_params[
                        "dim"
                    ]
                ),

                "ws": int(
                    best_params[
                        "ws"
                    ]
                ),

                **result[
                    "metrics"
                ],
            }
        )

        print(
            "order repeat "
            f"{repeat + 1}/{repeats}: "
            f"{result['metrics']['macro_f1_2_5']:.4f}"
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# Старые параметры — для статьи
# ============================================================

def summarize_old_configs(
    runs_dir: Path,
    output_dir: Path,
):
    rows = []

    old_dir = (
        runs_dir
        / "native_fasttext"
    )

    for path in sorted(
        old_dir.glob(
            "split_*/config.json"
        )
    ):
        with path.open(
            "r",
            encoding="utf-8",
        ) as file:
            config = json.load(
                file
            )

        params = config[
            "best_params"
        ]

        rows.append(
            {
                "split_id": int(
                    config[
                        "split_id"
                    ]
                ),

                "model": (
                    params[
                        "model"
                    ]
                ),

                "dim": int(
                    params[
                        "dim"
                    ]
                ),

                "minn": int(
                    params[
                        "minn"
                    ]
                ),

                "maxn": int(
                    params[
                        "maxn"
                    ]
                ),

                "epoch": int(
                    params[
                        "epoch"
                    ]
                ),

                "ws": int(
                    params[
                        "ws"
                    ]
                ),

                "classifier_C": float(
                    params[
                        "classifier_C"
                    ]
                ),

                "classifier_class_weight": (
                    params[
                        "classifier_class_weight"
                    ]
                ),

                "best_inner_score": float(
                    config[
                        "best_inner_macro_f1_2_5"
                    ]
                ),
            }
        )

    old = pd.DataFrame(
        rows
    )

    if old.empty:
        return

    old.to_csv(
        output_dir
        / "old_native_selected_params.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print()
    print(
        "=== OLD NATIVE PARAMETER COUNTS ==="
    )

    for column in [
        "model",
        "dim",
        "epoch",
        "ws",
    ]:
        print()
        print(
            column
        )

        print(
            old[
                column
            ]
            .value_counts()
            .sort_index()
            .to_string()
        )

    print()
    print(
        "subword"
    )

    print(
        old.assign(
            subword=(
                old[
                    "minn"
                ].astype(str)
                + "-"
                + old[
                    "maxn"
                ].astype(str)
            )
        )[
            "subword"
        ]
        .value_counts()
        .to_string()
    )


# ============================================================
# Bootstrap для Bethesda - optimized native
# ============================================================

def paired_bootstrap_delta(
    deltas,
    n_bootstrap: int = 100000,
    seed: int = 2026,
):
    deltas = np.asarray(
        deltas,
        dtype=float,
    )

    rng = (
        np.random.default_rng(
            seed
        )
    )

    n = len(
        deltas
    )

    indices = (
        rng.integers(
            0,
            n,
            size=(
                n_bootstrap,
                n,
            ),
        )
    )

    boot_means = (
        deltas[
            indices
        ]
        .mean(
            axis=1
        )
    )

    return {
        "mean_delta": float(
            deltas.mean()
        ),

        "std_delta": float(
            deltas.std(
                ddof=1
            )
        ),

        "ci_95_low": float(
            np.percentile(
                boot_means,
                2.5,
            )
        ),

        "ci_95_high": float(
            np.percentile(
                boot_means,
                97.5,
            )
        ),

        "wins_bethesda": int(
            (
                deltas
                > 0
            ).sum()
        ),

        "ties": int(
            (
                deltas
                == 0
            ).sum()
        ),

        "wins_native": int(
            (
                deltas
                < 0
            ).sum()
        ),
    }


# ============================================================
# Сравнение с Bethesda
# ============================================================

def compare_with_bethesda(
    optimized_results: pd.DataFrame,
    runs_dir: Path,
    output_dir: Path,
):
    rows = []

    for _, native_row in (
        optimized_results.iterrows()
    ):
        split_id = int(
            native_row[
                "split_id"
            ]
        )

        path = (
            runs_dir
            / "bethesda_fasttext"
            / f"split_{split_id:02d}"
            / "metrics.json"
        )

        if not path.exists():
            continue

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:
            metrics = json.load(
                file
            )

        bethesda_score = float(
            metrics[
                "macro_f1_2_5"
            ]
        )

        native_score = float(
            native_row[
                "macro_f1_2_5"
            ]
        )

        rows.append(
            {
                "split_id": (
                    split_id
                ),

                "bethesda_macro_f1_2_5": (
                    bethesda_score
                ),

                "native_optimized_macro_f1_2_5": (
                    native_score
                ),

                "delta_bethesda_minus_native": (
                    bethesda_score
                    - native_score
                ),
            }
        )

    paired = pd.DataFrame(
        rows
    )

    if paired.empty:
        return

    paired.to_csv(
        output_dir
        / "bethesda_vs_native_optimized_by_split.csv",
        index=False,
        encoding="utf-8-sig",
    )

    bootstrap = (
        paired_bootstrap_delta(
            paired[
                "delta_bethesda_minus_native"
            ]
        )
    )

    summary = {
        "n_splits": int(
            len(
                paired
            )
        ),

        "bethesda_mean": float(
            paired[
                "bethesda_macro_f1_2_5"
            ].mean()
        ),

        "native_optimized_mean": float(
            paired[
                "native_optimized_macro_f1_2_5"
            ].mean()
        ),

        **bootstrap,
    }

    with (
        output_dir
        / "bethesda_vs_native_optimized_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print(
        "=" * 60
    )

    print(
        "BETHESDA vs OPTIMIZED NATIVE"
    )

    print(
        "=" * 60
    )

    print(
        f"Bethesda mean: "
        f"{summary['bethesda_mean']:.4f}"
    )

    print(
        f"Native optimized mean: "
        f"{summary['native_optimized_mean']:.4f}"
    )

    print(
        f"Delta: "
        f"{summary['mean_delta']:+.4f}"
    )

    print(
        "95% descriptive bootstrap interval: "
        f"[{summary['ci_95_low']:+.4f}; "
        f"{summary['ci_95_high']:+.4f}]"
    )

    print(
        "Wins Bethesda / Native: "
        f"{summary['wins_bethesda']} / "
        f"{summary['wins_native']}"
    )


# ============================================================
# Сводки
# ============================================================

def summarize_results(
    results: pd.DataFrame,
    epoch_sweep: pd.DataFrame,
    stability: pd.DataFrame,
    output_dir: Path,
):
    # --------------------------------------------------------
    # Финальная optimized native
    # --------------------------------------------------------

    results.to_csv(
        output_dir
        / "optimized_native_by_split.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metrics = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "macro_f1_2_5",
        "weighted_f1",
    ]

    summary = {}

    for metric in metrics:
        summary[
            f"{metric}_mean"
        ] = float(
            results[
                metric
            ].mean()
        )

        summary[
            f"{metric}_std"
        ] = float(
            results[
                metric
            ].std(
                ddof=1
            )
        )

    pd.DataFrame(
        [
            summary
        ]
    ).to_csv(
        output_dir
        / "optimized_native_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Epoch sweep
    # --------------------------------------------------------

    epoch_sweep.to_csv(
        output_dir
        / "epoch_sweep_by_split.csv",
        index=False,
        encoding="utf-8-sig",
    )

    epoch_summary = (
        epoch_sweep
        .groupby(
            "epoch"
        )
        .agg(
            n_splits=(
                "split_id",
                "count",
            ),

            inner_mean=(
                "inner_best_score",
                "mean",
            ),

            inner_std=(
                "inner_best_score",
                "std",
            ),

            test_mean=(
                "macro_f1_2_5",
                "mean",
            ),

            test_std=(
                "macro_f1_2_5",
                "std",
            ),
        )
        .reset_index()
    )

    epoch_summary.to_csv(
        output_dir
        / "epoch_sweep_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Stability
    # --------------------------------------------------------

    if not stability.empty:
        stability.to_csv(
            output_dir
            / "order_stability_by_split.csv",
            index=False,
            encoding="utf-8-sig",
        )

        stability_summary = (
            stability
            .groupby(
                "split_id"
            )[
                "macro_f1_2_5"
            ]
            .agg(
                [
                    "mean",
                    "std",
                    "min",
                    "max",
                ]
            )
            .reset_index()
        )

        stability_summary.to_csv(
            output_dir
            / "order_stability_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )

    # --------------------------------------------------------
    # Выбранные эпохи
    # --------------------------------------------------------

    selected_epochs = (
        results[
            "epoch"
        ]
        .value_counts()
        .sort_index()
        .rename_axis(
            "epoch"
        )
        .reset_index(
            name="count"
        )
    )

    selected_epochs.to_csv(
        output_dir
        / "selected_epoch_counts.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Консоль
    # --------------------------------------------------------

    print()
    print(
        "=" * 60
    )

    print(
        "OPTIMIZED NATIVE SUMMARY"
    )

    print(
        "=" * 60
    )

    print(
        "Macro-F1(2-5): "
        f"{summary['macro_f1_2_5_mean']:.4f} "
        "± "
        f"{summary['macro_f1_2_5_std']:.4f}"
    )

    print()
    print(
        "Selected epochs:"
    )

    print(
        selected_epochs.to_string(
            index=False
        )
    )

    print()
    print(
        "Epoch sweep:"
    )

    print(
        epoch_summary.to_string(
            index=False
        )
    )


# ============================================================
# График эпох
# ============================================================

def plot_epoch_curve(
    epoch_sweep: pd.DataFrame,
    output_dir: Path,
):
    summary = (
        epoch_sweep
        .groupby(
            "epoch"
        )[
            "macro_f1_2_5"
        ]
        .agg(
            [
                "mean",
                "std",
            ]
        )
        .reset_index()
    )

    fig, ax = plt.subplots(
        figsize=(
            7.0,
            4.5,
        )
    )

    ax.errorbar(
        summary[
            "epoch"
        ],
        summary[
            "mean"
        ],
        yerr=summary[
            "std"
        ],
        marker="o",
        capsize=4,
        linewidth=2,
    )

    ax.set_xlabel(
        "Число эпох fastText"
    )

    ax.set_ylabel(
        "Macro-F1(2–5)"
    )

    ax.set_xticks(
        FASTTEXT_EPOCHS
    )

    ax.grid(
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        / "native_epoch_curve.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        output_dir
        / "native_epoch_curve.svg",
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_EUTIRADS_DATA,
    )

    parser.add_argument(
        "--splits",
        type=Path,
        default=DEFAULT_SPLITS,
    )

    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=DEFAULT_RUNS_DIR,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--split-id",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--stability-repeats",
        type=int,
        default=3,
        help=(
            "Число детерминированных "
            "перестановок outer-train "
            "для проверки устойчивости."
        ),
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    optimized_runs_dir = (
        args.runs_dir
        / "native_fasttext_optimized"
    )

    optimized_runs_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Старые параметры
    # --------------------------------------------------------

    summarize_old_configs(
        runs_dir=(
            args.runs_dir
        ),
        output_dir=(
            args.output_dir
        ),
    )

    # --------------------------------------------------------
    # Данные
    # --------------------------------------------------------

    df = load_eutirads_dataset(
        args.data
    )

    splits = pd.read_csv(
        args.splits
    )

    available_split_ids = sorted(
        int(x)
        for x in (
            splits[
                "split_id"
            ].unique()
        )
    )

    if args.split_id is None:
        split_ids = (
            available_split_ids
        )
    else:
        split_ids = [
            int(
                args.split_id
            )
        ]

    final_rows = []
    epoch_frames = []
    stability_frames = []

    # --------------------------------------------------------
    # Outer splits
    # --------------------------------------------------------

    for split_id in split_ids:

        split_part = (
            splits[
                splits[
                    "split_id"
                ]
                == split_id
            ]
        )

        seed_values = (
            split_part[
                "seed"
            ].unique()
        )

        if len(
            seed_values
        ) != 1:
            raise RuntimeError(
                f"split {split_id}: "
                "несколько seed"
            )

        seed = int(
            seed_values[0]
        )

        train, test = (
            load_split(
                df=df,
                splits=splits,
                split_id=split_id,
            )
        )

        print()
        print(
            "=" * 70
        )

        print(
            "OPTIMIZED NATIVE FASTTEXT | "
            f"split={split_id} | seed={seed}"
        )

        print(
            "=" * 70
        )

        # ----------------------------------------------------
        # Nested tuning
        # ----------------------------------------------------

        (
            best_params,
            best_inner_score,
            cv_results,
        ) = (
            tune_native_optimized(
                train_texts=(
                    train[
                        "text_model"
                    ]
                ),

                train_labels=(
                    train[
                        "label"
                    ]
                ),

                seed=seed,
            )
        )

        print()
        print(
            "Best params:"
        )

        print(
            best_params
        )

        # ----------------------------------------------------
        # Финальная optimized model
        # ----------------------------------------------------

        final_result = (
            fit_and_evaluate(
                train_texts=(
                    train[
                        "text_model"
                    ]
                ),

                train_labels=(
                    train[
                        "label"
                    ]
                ),

                test_texts=(
                    test[
                        "text_model"
                    ]
                ),

                test_labels=(
                    test[
                        "label"
                    ]
                ),

                params=(
                    best_params
                ),
            )
        )

        save_result = {
            "model": (
                final_result[
                    "classifier"
                ]
            ),

            "predictions": (
                final_result[
                    "predictions"
                ]
            ),

            "metrics": (
                final_result[
                    "metrics"
                ]
            ),

            "best_params": (
                best_params
            ),

            "best_inner_score": (
                best_inner_score
            ),

            "cv_results": (
                cv_results
            ),

            "extra_config": {
                "representation": (
                    "native_eutirads_"
                    "fasttext_optimized"
                ),

                "inner_cv_n_splits": 5,

                "inner_cv_primary_labels": [
                    2,
                    3,
                    4,
                    5,
                ],

                "inner_cv_class_1_policy": (
                    "always_train_never_validation"
                ),

                "representation_fit_scope": (
                    "outer_train_only"
                ),

                "focused_grid": True,

                "fasttext_training_on_eutirads": (
                    True
                ),

                "fasttext_model": (
                    best_params[
                        "model"
                    ]
                ),

                "fasttext_dim": int(
                    best_params[
                        "dim"
                    ]
                ),

                "fasttext_minn": int(
                    best_params[
                        "minn"
                    ]
                ),

                "fasttext_maxn": int(
                    best_params[
                        "maxn"
                    ]
                ),

                "fasttext_ws": int(
                    best_params[
                        "ws"
                    ]
                ),

                "epochs": int(
                    best_params[
                        "epoch"
                    ]
                ),

                "fasttext_minCount": 1,

                "fasttext_thread": 1,

                "batch_size": None,

                **final_result[
                    "metadata"
                ],
            },
        }

        # save_run ожидает корневой runs-dir,
        # поэтому model_name задаём отдельно.
        save_run(
            result=(
                save_result
            ),

            train=train,
            test=test,

            model_name=(
                "native_fasttext_optimized"
            ),

            split_id=(
                split_id
            ),

            seed=seed,

            output_dir=(
                args.runs_dir
            ),
        )

        final_rows.append(
            {
                "split_id": int(
                    split_id
                ),

                "seed": int(
                    seed
                ),

                **best_params,

                "best_inner_score": float(
                    best_inner_score
                ),

                **final_result[
                    "metrics"
                ],
            }
        )

        print()
        print(
            "Optimized outer-test "
            "Macro-F1(2-5): "
            f"{final_result['metrics']['macro_f1_2_5']:.4f}"
        )

        # ----------------------------------------------------
        # Epoch sweep
        # ----------------------------------------------------

        print()
        print(
            "Epoch sweep:"
        )

        epoch_df = (
            run_epoch_sweep(
                cv_results=(
                    cv_results
                ),

                train=train,
                test=test,

                split_id=(
                    split_id
                ),

                seed=seed,
            )
        )

        epoch_frames.append(
            epoch_df
        )

        # сохраняем отдельно по split
        run_dir = (
            args.runs_dir
            / "native_fasttext_optimized"
            / f"split_{split_id:02d}"
        )

        epoch_df.to_csv(
            run_dir
            / "epoch_sweep.csv",
            index=False,
            encoding="utf-8-sig",
        )

        # ----------------------------------------------------
        # Order stability
        # ----------------------------------------------------

        print()
        print(
            "Order stability:"
        )

        stability_df = (
            run_order_stability(
                train=train,
                test=test,

                best_params=(
                    best_params
                ),

                split_id=(
                    split_id
                ),

                seed=seed,

                repeats=(
                    args.stability_repeats
                ),
            )
        )

        if not stability_df.empty:
            stability_frames.append(
                stability_df
            )

            stability_df.to_csv(
                run_dir
                / "order_stability.csv",
                index=False,
                encoding="utf-8-sig",
            )

    # --------------------------------------------------------
    # Общие результаты
    # --------------------------------------------------------

    final_results = pd.DataFrame(
        final_rows
    )

    epoch_sweep = pd.concat(
        epoch_frames,
        ignore_index=True,
    )

    if stability_frames:
        stability = pd.concat(
            stability_frames,
            ignore_index=True,
        )
    else:
        stability = pd.DataFrame()

    summarize_results(
        results=(
            final_results
        ),

        epoch_sweep=(
            epoch_sweep
        ),

        stability=(
            stability
        ),

        output_dir=(
            args.output_dir
        ),
    )

    plot_epoch_curve(
        epoch_sweep=(
            epoch_sweep
        ),

        output_dir=(
            args.output_dir
        ),
    )

    compare_with_bethesda(
        optimized_results=(
            final_results
        ),

        runs_dir=(
            args.runs_dir
        ),

        output_dir=(
            args.output_dir
        ),
    )

    print()
    print(
        "=" * 70
    )

    print(
        f"Done -> {args.output_dir}"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()