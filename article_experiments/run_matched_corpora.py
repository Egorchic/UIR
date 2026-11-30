"""Matched-token source-corpus experiment for the UIR article.
Run from the repository root: python -m article_experiments.run_matched_corpora
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from itertools import product
from pathlib import Path
import tempfile
import gc

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

VOLUMES = (50_000, 250_000, 500_000)
REPEAT_SEEDS = (2026, 2027, 2028)
DOMAINS = ('bethesda', 'general')
LABELS = [2, 3, 4, 5]
FT_PARAMS = dict(model='skipgram', dim=200, minn=2, maxn=5, ws=5,
                 epoch=20, lr=0.05, minCount=2, thread=1,
                 bucket=2_000_000, neg=5, loss='ns', wordNgrams=1,
                 t=0.0001, lrUpdateRate=100, verbose=0)
CS = (0.1, 1.0, 10.0)
WEIGHTS = (None, 'balanced')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def save_csv(df, path):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    df.to_csv(temp, index=False, encoding='utf-8-sig')
    temp.replace(path)


def sample_corpus(lines, volume, repeat, domain, path, audit):
    # One permutation per domain/repeat, shared across the three budgets.
    # This produces nested token prefixes, except if an unsafe final prefix
    # must be skipped. The domain-specific random streams are independent.
    rng = np.random.default_rng(np.random.SeedSequence([REPEAT_SEEDS[repeat], DOMAINS.index(domain)]))
    order = rng.permutation(len(lines))
    remaining = volume
    chosen = []
    skipped = 0
    with Path(path).open('w', encoding='utf-8', newline='\n') as f:
        for idx in order:
            words = lines[int(idx)].split()
            take = min(len(words), remaining)
            line = ' '.join(words[:take])
            # Recheck the truncated document because the prefix may match
            # a target document even when the complete original line did not.
            if take < len(words) and audit.reason(line):
                skipped += 1
                continue
            f.write(line + '\n')
            chosen.append([int(idx) + 1, take])  # 1-based nonempty pool line
            remaining -= take
            if remaining == 0:
                break
    if remaining:
        raise RuntimeError(f'{domain}: could not fill budget {volume}: missing {remaining} tokens')
    return dict(n_tokens=volume, n_lines=len(chosen), mean_line_tokens=volume/len(chosen),
                last_line_truncated=chosen[-1][1] < len(lines[chosen[-1][0]-1].split()),
                skipped_unsafe_prefixes=skipped, sha256=sha256(path),
                selected_lines=chosen)


def primary_folds(y, seed):
    y = np.asarray(y)
    primary = np.flatnonzero(np.isin(y, LABELS))
    rare = np.flatnonzero(y == 1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return [(np.concatenate([primary[tr], rare]), primary[va])
            for tr, va in cv.split(primary, y[primary])]


def classifier(c, weight):
    return Pipeline([('scaler', StandardScaler()), ('classifier', LogisticRegression(
        solver='lbfgs', max_iter=5000, C=c, class_weight=weight))])


def macro(y, pred):
    return float(f1_score(y, pred, labels=LABELS, average='macro', zero_division=0))


def fit_classifier(x_train, y_train, x_test, y_test, folds):
    candidates = []
    for c, weight in product(CS, WEIGHTS):
        scores = []
        for tr, va in folds:
            clf = classifier(c, weight)
            clf.fit(x_train[tr], y_train[tr])
            scores.append(macro(y_train[va], clf.predict(x_train[va])))
        candidates.append(dict(C=c, class_weight=weight, fold_scores=scores,
                               inner_mean=float(np.mean(scores)), inner_std=float(np.std(scores, ddof=1))))
    # Identical criterion and tie-break to matched_bethesda.
    best = sorted(candidates, key=lambda a: (-a['inner_mean'], a['inner_std']))[0]
    clf = classifier(best['C'], best['class_weight'])
    clf.fit(x_train, y_train)
    pred = clf.predict(x_test)
    return best, candidates, pred


def prepare_splits(df, splits, load_split):
    prepared = {}
    for sid in sorted(splits['split_id'].unique()):
        sid = int(sid)
        seeds = splits.loc[splits['split_id'] == sid, 'seed'].unique()
        if len(seeds) != 1:
            raise ValueError(f'Split {sid}: expected exactly one seed')
        seed = int(seeds[0])
        train, test = load_split(df=df, splits=splits, split_id=sid)
        y = train['label'].to_numpy(dtype=int)
        prepared[sid] = (seed, train, test, primary_folds(y, seed))
    return prepared


def summarize(out):
    import matplotlib.pyplot as plt
    files = sorted((out / 'runs').glob('*/split_*/result.json'))
    rows = [read_json(p)['row'] for p in files]
    if not rows:
        return
    df = pd.DataFrame(rows).sort_values(['volume', 'domain', 'repeat', 'split_id'])
    keys = ['volume', 'domain', 'repeat', 'split_id']
    if df.duplicated(keys).any():
        raise RuntimeError('Duplicate result keys')
    save_csv(df, out / 'metrics_by_split.csv')
    # Per source-sampling repeat: dispersion across the outer splits.
    repeat_summary = (df.groupby(['volume', 'domain', 'repeat'])['macro_f1_2_5']
                      .agg(n_splits='count', mean='mean', std='std').reset_index())
    save_csv(repeat_summary, out / 'metrics_by_repeat.csv')
    # Equal weight to each source-sampling repeat. For complete results this
    # equals the mean across 30 runs. SDs below refer to different factors.
    split_means = (df.groupby(['volume', 'domain', 'split_id'])['macro_f1_2_5']
                   .agg(n_repeats='count', score='mean').reset_index())
    summary = (split_means.groupby(['volume', 'domain'])['score']
               .agg(n_splits='count', macro_f1_mean='mean', std_across_split_means='std').reset_index())
    repeat_stats = (repeat_summary.groupby(['volume', 'domain'])['mean']
                    .agg(n_repeats='count', std_across_repeat_means='std').reset_index())
    summary = summary.merge(repeat_stats, on=['volume', 'domain'])
    save_csv(summary, out / 'matched_corpora_summary.csv')
    # Pair same target split / budget / repeat index. Source draws are independent
    # between domains; repeat pairing is a bookkeeping convention.
    paired = df.pivot(index=['volume', 'repeat', 'split_id'], columns='domain', values='macro_f1_2_5').reset_index()
    if not set(DOMAINS).issubset(paired.columns):
        print('No completed medical/general pairs yet.')
        return
    paired = paired.dropna(subset=list(DOMAINS)).copy()
    paired['delta_domain'] = paired['bethesda'] - paired['general']
    save_csv(paired, out / 'paired_deltas.csv')
    if paired.empty:
        return
    # First average the three source draws within each outer split. Do not treat
    # 30 overlapping evaluations as 30 independent observations.
    per_split = (paired.groupby(['volume', 'split_id'])['delta_domain']
                 .agg(n_repeats='count', delta_mean='mean').reset_index())
    save_csv(per_split, out / 'paired_deltas_by_outer_split.csv')
    delta_summary = (per_split.groupby('volume')['delta_mean']
                     .agg(n_splits='count', mean_delta='mean', std_across_splits='std',
                          min_delta='min', max_delta='max').reset_index())
    delta_summary['wins_bethesda'] = per_split.groupby('volume')['delta_mean'].apply(lambda x: int((x > 0).sum())).to_numpy()
    delta_summary['wins_general'] = per_split.groupby('volume')['delta_mean'].apply(lambda x: int((x < 0).sum())).to_numpy()
    delta_summary['ties'] = delta_summary.n_splits - delta_summary.wins_bethesda - delta_summary.wins_general
    delta_summary['n_paired_runs'] = paired.groupby('volume').size().reindex(delta_summary.volume).to_numpy()
    save_csv(delta_summary, out / 'paired_deltas_summary.csv')
    print('\n=== MATCHED CORPORA SUMMARY ===')
    print(summary.to_string(index=False))
    print('\n=== DOMAIN EFFECT (Bethesda - Wikipedia) ===')
    print(delta_summary.to_string(index=False))
    if len(df) != 180:
        print(f'PARTIAL RESULTS: {len(df)}/180 evaluations. Interpret only completed pairs.')
    # Draw only available data; no artificial zero uncertainty for n=1.
    fig, ax = plt.subplots(figsize=(6.3, 4.3))
    for domain, label, color, marker in [('bethesda','Bethesda','#009E73','o'), ('general','Wikipedia','#0072B2','s')]:
        part = summary[summary.domain == domain].sort_values('volume')
        if part.empty:
            continue
        x = part.volume.to_numpy()/1000
        y = part.macro_f1_mean.to_numpy()
        ax.plot(x, y, marker=marker, color=color, linewidth=1.8, label=label)
        valid = part.std_across_split_means.notna().to_numpy()
        if valid.any():
            ax.errorbar(x[valid], y[valid], yerr=part.std_across_split_means.to_numpy()[valid],
                        fmt='none', ecolor=color, capsize=3)
    ax.set_xticks([50,250,500]); ax.set_xlabel('Объём исходного корпуса, тыс. токенов')
    ax.set_ylabel('Macro-F1(2–5)'); ax.grid(alpha=.25); ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ('png','svg'):
        fig.savefig(out / f'matched_corpora_curve.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    from .data import PROJECT_ROOT, DEFAULT_EUTIRADS_DATA, load_eutirads_dataset, dataframe_fingerprint
    from .run_benchmark import load_split
    from .prepare_general_corpus import OverlapAudit
    from .metrics import calculate_metrics
    import fasttext

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DEFAULT_EUTIRADS_DATA)
    p.add_argument('--splits', type=Path, default=PROJECT_ROOT/'article_results'/'splits.csv')
    p.add_argument('--corpus-dir', type=Path, default=PROJECT_ROOT/'artifacts'/'matched_corpora')
    p.add_argument('--output-dir', type=Path, default=PROJECT_ROOT/'article_results'/'matched_corpora')
    p.add_argument('--volume', type=int, choices=VOLUMES)
    p.add_argument('--repeat', type=int, choices=range(len(REPEAT_SEEDS)))
    p.add_argument('--split-id', type=int)
    args = p.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    metadata = read_json(args.corpus_dir/'corpus_metadata.json')
    pools = {}
    hashes = {}
    for domain in DOMAINS:
        path = args.corpus_dir/f'{domain}_corpus.txt'
        hashes[domain] = sha256(path)
        if hashes[domain] != metadata[domain]['sha256']:
            raise RuntimeError(f'{path}: SHA-256 differs from corpus_metadata.json')
        pools[domain] = [line.strip() for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        if sum(len(s.split()) for s in pools[domain]) != metadata[domain]['kept_tokens']:
            raise RuntimeError(f'{domain}: token count mismatch')
        if len(pools[domain]) != metadata[domain]['kept_docs']:
            raise RuntimeError(f'{domain}: line count mismatch')
    df = load_eutirads_dataset(args.data)
    splits = pd.read_csv(args.splits)
    prepared = prepare_splits(df, splits, load_split)
    if len(prepared) != 10:
        raise ValueError('Expected ten saved outer splits')
    ids = list(prepared) if args.split_id is None else [args.split_id]
    if not set(ids).issubset(prepared):
        p.error('Unknown split-id')
    target = df['text_model'].tolist()
    if 'input_clean' in df.columns:
        target += df['input_clean'].fillna('').tolist()
    audit = OverlapAudit(target)
    # Check full pools again against the actual loaded target data.
    for domain, lines in pools.items():
        for i, line in enumerate(lines, 1):
            if audit.reason(line):
                raise RuntimeError(f'Overlap found: {domain}, pool line {i}; rebuild corpus before proceeding')
    versions = {}
    for pkg in ('fasttext','fasttext-wheel','numpy','scikit-learn','pandas'):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    protocol = dict(protocol_version=1, corpus_hashes=hashes, dataset_hash=dataframe_fingerprint(df),
                    splits_hash=sha256(args.splits), versions=versions, fasttext_params=FT_PARAMS,
                    volumes=list(VOLUMES), repeat_seeds=list(REPEAT_SEEDS), classifier_C=list(CS),
                    classifier_class_weight=list(WEIGHTS), inner_folds=5,
                    inner_class_1_policy='always_train_never_validation', blas_threads=1,
                    sample_policy='domain-specific seeded line permutation, exact whitespace budget, truncate last line; audit final prefix')
    protocol_file = out/'protocol.json'
    if protocol_file.exists() and read_json(protocol_file) != protocol:
        raise RuntimeError('Protocol changed; use a new --output-dir rather than mixing results.')
    if not protocol_file.exists():
        write_json(protocol_file, protocol)
    volumes = VOLUMES if args.volume is None else (args.volume,)
    repeats = range(len(REPEAT_SEEDS)) if args.repeat is None else (args.repeat,)
    with threadpool_limits(limits=1):
        for volume, repeat, domain in product(volumes, repeats, DOMAINS):
            run = out/'runs'/f'{domain}_{volume}_r{repeat}'
            missing = [sid for sid in ids if not (run/f'split_{sid:02d}'/'result.json').exists()]
            if not missing:
                print(f'SKIP {run.name}: requested results already saved')
                continue
            run.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory() as tmp:
                corpus = Path(tmp)/'corpus.txt'
                sample = sample_corpus(pools[domain], volume, repeat, domain, corpus, audit)
                manifest = run/'sample.json'
                if manifest.exists() and read_json(manifest) != sample:
                    raise RuntimeError(f'{run.name}: sampled corpus differs from saved manifest')
                write_json(manifest, sample)
                print(f'\n=== {run.name} | {sample["n_tokens"]:,} tokens | {sample["n_lines"]:,} lines ===', flush=True)
                model = fasttext.train_unsupervised(input=str(corpus), **FT_PARAMS)
                x = np.asarray([model.get_sentence_vector(str(t).replace('\n',' ').strip()) for t in df['text_model']], dtype=np.float32)
                vocab = len(model.get_words())
                del model
                gc.collect()
            if x.shape != (len(df), FT_PARAMS['dim']) or not np.isfinite(x).all():
                raise RuntimeError('Invalid embeddings')
            for sid in missing:
                seed, train, test, folds = prepared[sid]
                y_train = train['label'].to_numpy(dtype=int)
                y_test = test['label'].to_numpy(dtype=int)
                best, candidates, pred = fit_classifier(x[train.index.to_numpy(dtype=int)], y_train,
                                                        x[test.index.to_numpy(dtype=int)], y_test, folds)
                metrics = {k:float(v) for k,v in calculate_metrics(y_test, pred).items()}
                row = dict(domain=domain, volume=volume, repeat=repeat, source_seed=REPEAT_SEEDS[repeat],
                           split_id=sid, outer_seed=seed, n_source_lines=sample['n_lines'], vocab_size=vocab,
                           C=best['C'], class_weight=best['class_weight'], inner_mean=best['inner_mean'], **metrics)
                folder = run/f'split_{sid:02d}'
                folder.mkdir(parents=True, exist_ok=True)
                save_csv(pd.DataFrame(dict(object_id=test['object_id'].to_numpy(), y_true=y_test, y_pred=pred)), folder/'predictions.csv')
                # Atomic result is written last and acts as completion marker.
                write_json(folder/'result.json', dict(row=row, cv_results=candidates, sample_sha256=sample['sha256']))
                print(f'  split={sid:02d} | inner={best["inner_mean"]:.4f} | test={metrics["macro_f1_2_5"]:.4f}', flush=True)
    summarize(out)
    print(f'\nDone -> {out}')


if __name__ == '__main__':
    main()
