"""Geometry v2. Run as python -m article_experiments.representation_geometry_v2."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity, rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize

from .data import (
    PROJECT_ROOT, DEFAULT_EUTIRADS_DATA, DEFAULT_BETHESDA_CORPUS,
    load_eutirads_dataset, load_bethesda_corpus,
)
from .run_benchmark import load_split
from .representations.fasttext_native import (
    train_native_fasttext, vectorize_texts, build_classifier, macro_f1_2_5,
)
from .representations.fasttext_pretrained import load_fasttext_model
from .representation_geometry import get_transformer_embeddings, calculate_tsne

RESULTS = PROJECT_ROOT / 'article_results'
CLASSES = [2, 3, 4, 5]
NATIVE = ['native_fasttext', 'native_fasttext_optimized']
MAIN = ['bethesda_fasttext', 'native_fasttext_optimized', 'rubert', 'rubiobert']
LABELS = {
    'bethesda_fasttext': 'Bethesda fastText',
    'native_fasttext': 'native FT (исходная)',
    'native_fasttext_optimized': 'native FT (оптимизированная)',
    'rubert': 'RuBERT', 'rubiobert': 'RuBioBERT',
}
COLORS = {2: '#0072B2', 3: '#E69F00', 4: '#009E73', 5: '#CC79A7'}
MARKERS = {2: 'o', 3: 's', 4: '^', 5: 'D'}


def save_csv(df, path):
    df.to_csv(path, index=False, encoding='utf-8-sig')


def save_figure(fig, path):
    for suffix in ['png', 'svg']:
        fig.savefig(path.with_suffix('.' + suffix), dpi=300,
                    bbox_inches='tight', facecolor='white')
    plt.close(fig)


def load_json(path):
    with path.open(encoding='utf-8-sig') as f:
        return json.load(f)


def run_dir(args, name, split_id):
    return args.runs_dir / name / f'split_{split_id:02d}'


def saved_f1(args, name, split_id):
    return float(load_json(run_dir(args, name, split_id) / 'metrics.json')['macro_f1_2_5'])


def geometry_stats(x, y):
    # Float64 matters for the almost-collinear native vectors.
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError('Non-finite embeddings')
    centered = x - x.mean(axis=0)
    cov = centered.T @ centered / (len(x) - 1)
    eig = np.clip(np.linalg.eigvalsh(cov), 0, None)
    total = float(eig.sum())
    if total > 0:
        p = eig[eig > 0] / total
        rank = float(np.exp(-np.sum(p * np.log(p))))
    else:
        rank = np.nan  # rank is undefined for zero total variance
    sim = cosine_similarity(x)
    matrix = np.empty((len(CLASSES), len(CLASSES)))
    for i, a in enumerate(CLASSES):
        ia = np.flatnonzero(y == a)
        for j, b in enumerate(CLASSES):
            ib = np.flatnonzero(y == b)
            block = sim[np.ix_(ia, ib)]
            vals = block[~np.eye(len(ia), dtype=bool)] if i == j else block.ravel()
            matrix[i, j] = vals.mean() if len(vals) else np.nan
    intra = float(np.nanmean(np.diag(matrix)))
    inter = float(np.nanmean(matrix[np.triu_indices(len(CLASSES), k=1)]))
    stats = {
        'cosine_silhouette': float(silhouette_score(x, y, metric='cosine')),
        'total_variance': total,
        'mean_feature_variance': total / x.shape[1],
        'effective_rank': rank,
        'relative_effective_rank': rank / min(x.shape[1], len(x) - 1),
        'intra_cosine': intra,
        'inter_cosine': inter,
        'cosine_gap': intra - inter,
        'zero_vector_count': int((np.linalg.norm(x, axis=1) == 0).sum()),
    }
    return stats, matrix


def native_embeddings(args, name, split_id, train, test):
    # No old model cache: reconstruct the exact recorded configuration.
    folder = run_dir(args, name, split_id)
    config = load_json(folder / 'config.json')
    params = config['best_params']
    ft_params = {k: params[k] for k in ['model', 'dim', 'minn', 'maxn', 'epoch', 'ws']}
    model = train_native_fasttext(train['text_model'].tolist(), ft_params)
    x_train = vectorize_texts(model, train['text_model'])
    x_test = vectorize_texts(model, test['text_model'])
    del model
    gc.collect()
    # Verify that reconstructed geometry corresponds to the saved benchmark.
    clf = build_classifier(C=params['classifier_C'], class_weight=params['classifier_class_weight'])
    clf.fit(x_train, train['label'])
    pred = clf.predict(x_test)
    old = pd.read_csv(folder / 'predictions.csv', encoding='utf-8-sig')
    if old['object_id'].duplicated().any():
        raise ValueError(f'{name} split {split_id}: duplicate prediction IDs')
    old = old.set_index('object_id').loc[test['object_id']]
    if not np.array_equal(old['y_true'].to_numpy(), test['label'].to_numpy()):
        raise ValueError(f'{name} split {split_id}: y_true mismatch')
    reproduced_f1 = macro_f1_2_5(test['label'], pred)
    agreement = float(np.mean(pred == old['y_pred'].to_numpy()))
    check = {
        'model': name, 'split_id': split_id, **ft_params,
        'saved_macro_f1': saved_f1(args, name, split_id),
        'reproduced_macro_f1': reproduced_f1, 'prediction_agreement': agreement,
    }
    if agreement < 1:
        print(f'WARNING: reconstructed predictions agree at {agreement:.2%}; geometry uses reconstructed model')
    return x_train, x_test, check


def primary_folds(y, seed):
    y = np.asarray(y)
    primary = np.flatnonzero(np.isin(y, CLASSES))
    rare = np.flatnonzero(y == 1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return [(np.concatenate([primary[tr], rare]), primary[va])
            for tr, va in cv.split(primary, y[primary])]


def matched_bethesda(x_train, x_test, train, test, split_id, seed):
    """Same LR grid / 5-fold policy as optimized native, frozen representation."""
    y = train['label'].to_numpy()
    folds = primary_folds(y, seed)
    candidates = []
    for c, weight in product([0.1, 1.0, 10.0], [None, 'balanced']):
        scores = []
        for tr, va in folds:
            clf = build_classifier(C=c, class_weight=weight)
            clf.fit(x_train[tr], y[tr])
            scores.append(macro_f1_2_5(y[va], clf.predict(x_train[va])))
        candidates.append((float(np.mean(scores)), float(np.std(scores, ddof=1)), c, weight))
    mean, std, c, weight = sorted(candidates, key=lambda a: (-a[0], a[1]))[0]
    clf = build_classifier(C=c, class_weight=weight)
    clf.fit(x_train, y)
    return {'split_id': split_id, 'C': c, 'class_weight': weight,
            'inner_score': mean, 'macro_f1_2_5': macro_f1_2_5(test['label'], clf.predict(x_test))}


def plot_tsne(projections, y, keys, titles, path):
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.5))
    for ax, key, title in zip(axes.flat, keys, titles):
        z = projections[key]
        for label in CLASSES:
            mask = y == label
            ax.scatter(z[mask, 0], z[mask, 1], s=12, alpha=.72,
                       color=COLORS[label], marker=MARKERS[label],
                       linewidths=0, label=f'EU-TIRADS {label}')
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, ncol=4, loc='lower center', frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, 1))
    save_figure(fig, path)


def plot_matrices(matrices, keys, titles, path):
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.5), layout='constrained')
    # Common scale for the four panels in each figure.
    lo = min(float(np.nanmin(matrices[k])) for k in keys)
    hi = max(float(np.nanmax(matrices[k])) for k in keys)
    if hi <= lo:
        hi = lo + 1e-8
    for ax, key, title in zip(axes.flat, keys, titles):
        m = matrices[key]
        im = ax.imshow(m, cmap='viridis', vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(4), CLASSES)
        ax.set_yticks(range(4), CLASSES)
        for i, j in product(range(4), repeat=2):
            rgb = im.cmap(im.norm(m[i, j]))[:3]
            lum = .299 * rgb[0] + .587 * rgb[1] + .114 * rgb[2]
            ax.text(j, i, f'{m[i,j]:.5f}', ha='center', va='center',
                    fontsize=8, color='black' if lum > .55 else 'white')
    fig.colorbar(im, ax=list(axes.flat), shrink=.8, label='Косинусное сходство')
    save_figure(fig, path)


def mmd_squared(x, y, gamma):
    # Biased (V-statistic) estimate of MMD^2; same n on both sides.
    return float(rbf_kernel(x, x, gamma=gamma).mean()
                 + rbf_kernel(y, y, gamma=gamma).mean()
                 - 2 * rbf_kernel(x, y, gamma=gamma).mean())


def run_mmd(model, target_x, args, out):
    source_texts = load_bethesda_corpus(args.bethesda_corpus)
    # Source and target both use the same frozen Bethesda fastText encoder.
    source = normalize(vectorize_texts(model, source_texts).astype(np.float64))
    target = normalize(np.asarray(target_x, dtype=np.float64))
    n = args.mmd_size
    if n < 2 or 2*n > min(len(source), len(target)):
        raise ValueError('MMD needs at least 2*n documents per corpus for disjoint controls')
    rng = np.random.default_rng(args.mmd_seed)
    rows = []
    for rep in range(args.mmd_repeats):
        si = rng.choice(len(source), 2*n, replace=False)
        ti = rng.choice(len(target), 2*n, replace=False)
        a, b = source[si[:n]], source[si[n:]]
        c, d = target[ti[:n]], target[ti[n:]]
        for name, x, y in [('Bethesda–EU-TIRADS', a, c),
                           ('Bethesda–Bethesda', a, b), ('EU-TIRADS–EU-TIRADS', c, d)]:
            rows.append({'comparison': name, 'repeat': rep, 'n_per_corpus': n,
                         'gamma': args.mmd_gamma, 'mmd_squared': mmd_squared(x, y, args.mmd_gamma)})
    table = pd.DataFrame(rows)
    save_csv(table, out / 'mmd_by_repeat.csv')
    summary = table.groupby('comparison', sort=False)['mmd_squared'].agg(['mean', 'std']).reset_index()
    save_csv(summary, out / 'mmd_summary.csv')
    print('\n=== MMD^2 (frozen Bethesda fastText, normalized embeddings) ===')
    print(summary.to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=DEFAULT_EUTIRADS_DATA)
    p.add_argument('--splits', type=Path, default=RESULTS / 'splits.csv')
    p.add_argument('--runs-dir', type=Path, default=RESULTS / 'runs')
    p.add_argument('--output-dir', type=Path, default=None)
    p.add_argument('--bethesda-model', type=Path, default=PROJECT_ROOT / 'models/best_model/ft_skipgram_dim200_minn2_maxn5.bin')
    p.add_argument('--bethesda-corpus', type=Path, default=DEFAULT_BETHESDA_CORPUS)
    p.add_argument('--transformer-cache-dir', type=Path, default=RESULTS / 'transformer_embeddings')
    p.add_argument('--transformer-device', default=None)
    p.add_argument('--split-id', type=int, default=None)
    p.add_argument('--visual-split', type=int, default=0)
    p.add_argument('--skip-tsne', action='store_true')
    p.add_argument('--skip-mmd', action='store_true')
    p.add_argument('--mmd-size', type=int, default=500)
    p.add_argument('--mmd-repeats', type=int, default=20)
    p.add_argument('--mmd-gamma', type=float, default=1.0)
    p.add_argument('--mmd-seed', type=int, default=2026)
    args = p.parse_args()
    if args.mmd_gamma <= 0 or args.mmd_repeats < 1:
        p.error('MMD gamma and repeat count must be positive')
    out = args.output_dir or (RESULTS / 'representation_geometry_v2')
    if args.split_id is not None and args.output_dir is None:
        out = out / f'pilot_split_{args.split_id:02d}'
    out.mkdir(parents=True, exist_ok=True)
    df = load_eutirads_dataset(args.data)
    splits = pd.read_csv(args.splits)
    ids = sorted(splits['split_id'].unique()) if args.split_id is None else [args.split_id]
    bethesda_model = load_fasttext_model(args.bethesda_model)
    frozen = {'bethesda_fasttext': vectorize_texts(bethesda_model, df['text_model'])}
    for name in ['rubert', 'rubiobert']:
        x, _ = get_transformer_embeddings(name, df, args.transformer_cache_dir, 16, 256, args.transformer_device)
        frozen[name] = x
    rows, matrix_rows, checks, matched = [], [], [], []
    projections, visual_labels = {}, None
    models = MAIN + ['native_fasttext']
    for split_id in ids:
        split_id = int(split_id)
        train, test = load_split(df, splits, split_id)
        seed = int(splits.loc[splits['split_id'] == split_id, 'seed'].iloc[0])
        y = test['label'].to_numpy()
        mask = np.isin(y, CLASSES)
        labels = y[mask]
        print(f'\n=== Split {split_id}: train={len(train)}, geometry test={mask.sum()} ===')
        for name in models:
            if name in NATIVE:
                x_train, x_test, check = native_embeddings(args, name, split_id, train, test)
                checks.append(check)
                f1 = check['reproduced_macro_f1']
            else:
                x_train = frozen[name][train.index.to_numpy(dtype=int)]
                x_test = frozen[name][test.index.to_numpy(dtype=int)]
                f1 = saved_f1(args, name, split_id)
            if name == 'bethesda_fasttext':
                paired = matched_bethesda(x_train, x_test, train, test, split_id, seed)
                paired['original_2fold_macro_f1'] = f1
                matched.append(paired)
            scaler = StandardScaler().fit(x_train.astype(np.float64))
            spaces = {'raw': x_test[mask].astype(np.float64),
                      'scaled': scaler.transform(x_test.astype(np.float64))[mask]}
            for stage, x in spaces.items():
                stats, matrix = geometry_stats(x, labels)
                rows.append({'model': name, 'split_id': split_id, 'stage': stage,
                             'n_objects': len(labels), 'embedding_dim': x.shape[1],
                             'macro_f1_2_5': f1, **stats})
                for i, j in product(range(4), repeat=2):
                    matrix_rows.append({'model': name, 'split_id': split_id, 'stage': stage,
                                        'class_a': CLASSES[i], 'class_b': CLASSES[j], 'cosine': matrix[i,j]})
                if split_id == args.visual_split and not args.skip_tsne and (stage == 'raw' or name in NATIVE):
                    key = (name, stage)
                    z = calculate_tsne(x, seed=42)
                    projections[key] = z
                    visual_labels = labels.copy()
                    save_csv(pd.DataFrame({'object_id': test.loc[mask, 'object_id'].to_numpy(),
                                           'label': labels, 'x': z[:,0], 'y': z[:,1]}),
                             out / f'tsne_{name}_{stage}_split_{split_id:02d}.csv')
                print(f'{name:27s} {stage:6s}: silhouette={stats["cosine_silhouette"]:+.4f}, rank={stats["effective_rank"]:.2f}, variance={stats["total_variance"]:.5g}')
        # Save intermediate tables so completed splits survive an interrupted run.
        save_csv(pd.DataFrame(rows), out / 'geometry_by_split.csv')
        save_csv(pd.DataFrame(matrix_rows), out / 'cosine_by_split.csv')
        save_csv(pd.DataFrame(checks), out / 'native_reproduction_check.csv')
        save_csv(pd.DataFrame(matched), out / 'bethesda_5fold_by_split.csv')
    geom = pd.DataFrame(rows)
    metrics = ['embedding_dim', 'macro_f1_2_5', 'cosine_silhouette', 'total_variance',
               'mean_feature_variance', 'effective_rank', 'relative_effective_rank',
               'intra_cosine', 'inter_cosine', 'cosine_gap', 'zero_vector_count']
    summary = geom.groupby(['model', 'stage'])[metrics].agg(['mean', 'std'])
    summary.columns = ['_'.join(col) for col in summary.columns]
    summary = summary.reset_index()
    summary['n_splits'] = len(ids)
    save_csv(summary, out / 'geometry_summary.csv')
    print('\n=== GEOMETRY SUMMARY ===')
    print(summary[['model','stage','cosine_silhouette_mean','effective_rank_mean',
                   'relative_effective_rank_mean','total_variance_mean','macro_f1_2_5_mean']].to_string(index=False))
    cosine = pd.DataFrame(matrix_rows).groupby(['model','stage','class_a','class_b'])['cosine'].agg(['mean','std']).reset_index()
    save_csv(cosine, out / 'cosine_summary.csv')
    matrices = {(name, stage): group.pivot(index='class_a', columns='class_b', values='mean').loc[CLASSES, CLASSES].to_numpy()
                for (name, stage), group in cosine.groupby(['model','stage'])}
    for stage in ['raw','scaled']:
        plot_matrices(matrices, [(m,stage) for m in MAIN], [LABELS[m] for m in MAIN], out / f'cosine_{stage}_main')
    native_keys = [(m,s) for m in NATIVE for s in ['raw','scaled']]
    native_titles = [f'{LABELS[m]}: {s}' for m,s in native_keys]
    plot_matrices(matrices, native_keys, native_titles, out / 'cosine_native_before_after')
    if projections:
        plot_tsne(projections, visual_labels, [(m,'raw') for m in MAIN], [LABELS[m] for m in MAIN], out / 'tsne_main_raw')
        plot_tsne(projections, visual_labels, native_keys, native_titles, out / 'tsne_native_before_after')
    pair = pd.DataFrame(matched).merge(pd.DataFrame(checks).query("model == 'native_fasttext_optimized'")[[ 'split_id','saved_macro_f1']], on='split_id', validate='one_to_one')
    pair['delta_bethesda_minus_native'] = pair['macro_f1_2_5'] - pair['saved_macro_f1']
    save_csv(pair, out / 'bethesda_5fold_vs_native.csv')
    print('\n=== MATCHED CLASSIFIER CV: Bethesda vs optimized native ===')
    print(pair[['split_id','macro_f1_2_5','saved_macro_f1','delta_bethesda_minus_native']].to_string(index=False))
    print('Means:', pair[['macro_f1_2_5','saved_macro_f1','delta_bethesda_minus_native']].mean().to_dict())
    if not args.skip_mmd:
        run_mmd(bethesda_model, frozen['bethesda_fasttext'], args, out)
    print(f'\nDone -> {out}')


if __name__ == '__main__':
    main()
