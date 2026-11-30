from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

DATASET_ID = 'wikimedia/wikipedia'
DATASET_CONFIG = '20231101.ru'
DATASET_REVISION = '727c5c336521d6b3a47873b029630de3bfd89b97'

# Exact rules from the original UIR/text_preprocessing.py.
RU_STOPWORDS = {
    'и','а','но','или','ли','же','то','не','ни',
    'в','во','на','у','к','ко','о','об','от','до','по','из','за','под','над','при','для','без','с','со','про','через',
    'это','как','так','что','чтобы','где','когда','там','тут','все','всё','этот','эта','эти','тот','та','те'
}
JUNK_TOKENS = {'nan','none','null'}
BETH = r'\b[ВB][еe][тt][нh][еe][сs][дd][аa]\b'
NUM = r'(VI|IV|V|III|II|I)(?![IVXLCDM])'


def clean_text(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r'https?://\S+|www\.\S+', ' ', s)
    s = re.sub(r'\b[\w\.-]+@[\w\.-]+\.\w+\b', ' ', s)
    s = re.sub(r'\+?\d[\d\s\-\(\)]{8,}\d', ' ', s)
    s = re.sub(r'\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b', ' ', s)
    s = re.sub(r'[№#]\s*\w+', ' ', s)
    s = re.sub(rf'(?is){BETH}.{{0,300}}?\b{NUM}\b', ' ', s)
    s = re.sub(rf'(?is){BETH}', ' ', s)
    s = re.sub(r'(?i)диагностическ\w*\s+категор\w*', ' ', s)
    s = re.sub(r'(?i)\bкатегор\w*\b', ' ', s)
    s = re.sub(r'\b\d+\b', ' ', s)
    s = re.sub(r'[^a-zа-яё\s]', ' ', s)
    return ' '.join(t for t in s.split() if len(t) > 1 and t not in RU_STOPWORDS and t not in JUNK_TOKENS)


def canonical(text):
    # Normalization for the overlap audit only, not for model training.
    return tuple(clean_text(text).replace('ё', 'е').split())


class OverlapAudit:
    def __init__(self, texts, min_contained_tokens=5):
        self.exact = {canonical(t) for t in texts} - {()}
        self.min_len = min_contained_tokens
        self.prefixes = defaultdict(list)
        for tokens in self.exact:
            if len(tokens) >= self.min_len:
                self.prefixes[tokens[:self.min_len]].append(tokens)

    def reason(self, text):
        tokens = canonical(text)
        if tokens in self.exact:
            return 'exact_document'
        for i in range(len(tokens) - self.min_len + 1):
            for target in self.prefixes.get(tokens[i:i+self.min_len], ()):
                if tokens[i:i+len(target)] == target:
                    return 'contained_document'
        return None


def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_bethesda_pool(source, dest, audit):
    counts = Counter()
    with source.open(encoding='utf-8-sig') as fin, dest.open('w', encoding='utf-8', newline='\n') as fout:
        for raw in fin:
            line = raw.strip()
            if not line:
                continue
            n = len(line.split())
            counts['original_docs'] += 1
            counts['original_tokens'] += n
            reason = audit.reason(line)
            if reason:
                counts['excluded_' + reason] += 1
                counts['excluded_tokens'] += n
                continue
            # Existing Bethesda corpus is already preprocessed. Preserve it.
            fout.write(line + '\n')
            counts['kept_docs'] += 1
            counts['kept_tokens'] += n
    return dict(counts)


def collect_wikipedia(dataset, dest, manifest, audit, target_tokens):
    counts = Counter()
    seen = set()
    with dest.open('w', encoding='utf-8', newline='\n') as fout, manifest.open('w', encoding='utf-8', newline='\n') as meta:
        for article in dataset:
            counts['articles_read'] += 1
            for paragraph_id, paragraph in enumerate(str(article.get('text') or '').splitlines()):
                clean = clean_text(paragraph)
                if not clean:
                    continue
                n = len(clean.split())
                reason = audit.reason(clean)
                if reason:
                    counts['excluded_' + reason] += 1
                    continue
                if clean in seen:
                    counts['duplicate_paragraphs'] += 1
                    continue
                seen.add(clean)
                fout.write(clean + '\n')
                counts['kept_docs'] += 1
                counts['kept_tokens'] += n
                meta.write(json.dumps({
                    'line': counts['kept_docs'], 'article_id': str(article.get('id', '')),
                    'title': article.get('title'), 'url': article.get('url'),
                    'paragraph_index': paragraph_id, 'n_tokens': n,
                }, ensure_ascii=False) + '\n')
                if counts['kept_tokens'] >= target_tokens:
                    return dict(counts)
            if counts['articles_read'] % 1000 == 0:
                print(f"Articles: {counts['articles_read']:,} | tokens: {counts['kept_tokens']:,}", flush=True)
    raise RuntimeError(f"Wikipedia stream exhausted: {counts['kept_tokens']} tokens; requested {target_tokens}.")


def main():
    from datasets import load_dataset
    from .data import PROJECT_ROOT, DEFAULT_EUTIRADS_DATA, DEFAULT_BETHESDA_CORPUS, load_eutirads_dataset

    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=DEFAULT_EUTIRADS_DATA)
    p.add_argument('--bethesda', type=Path, default=DEFAULT_BETHESDA_CORPUS)
    p.add_argument('--output-dir', type=Path, default=PROJECT_ROOT / 'artifacts' / 'matched_corpora')
    p.add_argument('--tokens', type=int, default=1_500_000)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--buffer-size', type=int, default=2000)
    args = p.parse_args()
    if args.tokens < 1 or args.buffer_size < 1:
        p.error('--tokens and --buffer-size must be positive')

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    df = load_eutirads_dataset(args.data)
    target_texts = df['text_model'].tolist()
    if 'input_clean' in df.columns:
        target_texts += df['input_clean'].fillna('').tolist()
    audit = OverlapAudit(target_texts)
    print(f'EU-TIRADS normalized document variants: {len(audit.exact)}')

    medical = out / 'bethesda_corpus.txt'
    general = out / 'general_corpus.txt'
    manifest = out / 'general_sources.jsonl'
    metadata_path = out / 'corpus_metadata.json'
    # Refuse accidental overwrite: the generated corpus is an experimental artifact.
    for path in (medical, general, manifest, metadata_path):
        if path.exists():
            raise FileExistsError(f'{path} already exists. Use a new --output-dir for another run.')
    medical_tmp = medical.with_suffix('.txt.tmp')
    general_tmp = general.with_suffix('.txt.tmp')
    manifest_tmp = manifest.with_suffix('.jsonl.tmp')
    medical_stats = write_bethesda_pool(args.bethesda, medical_tmp, audit)
    print('Bethesda:', json.dumps(medical_stats, ensure_ascii=False))
    if medical_stats.get('kept_tokens', 0) < 500_000:
        print('WARNING: Bethesda pool has fewer than 500,000 tokens.')

    print('Opening Wikipedia stream...', flush=True)
    dataset = load_dataset(DATASET_ID, DATASET_CONFIG, revision=DATASET_REVISION, split='train', streaming=True)
    dataset = dataset.shuffle(seed=args.seed, buffer_size=args.buffer_size)
    general_stats = collect_wikipedia(dataset, general_tmp, manifest_tmp, audit, args.tokens)
    medical_tmp.replace(medical)
    general_tmp.replace(general)
    manifest_tmp.replace(manifest)
    import datasets
    metadata = {
        'dataset_id': DATASET_ID, 'dataset_config': DATASET_CONFIG,
        'dataset_revision': DATASET_REVISION, 'datasets_version': datasets.__version__,
        'seed': args.seed, 'shuffle_buffer_size': args.buffer_size,
        'requested_general_tokens': args.tokens,
        'general_unit': 'nonempty cleaned Wikipedia text line (paragraph/heading)',
        'general_sampling': 'shard and bounded-buffer streaming shuffle, not uniform global sample',
        'preprocessing': 'rules copied from original text_preprocessing.py; existing Bethesda lines preserved',
        'overlap_audit': 'all EU-TIRADS objects; normalized exact line match or full target sequence of >=5 tokens contained in source line; not semantic deduplication',
        'bethesda': {**medical_stats, 'sha256': sha256_file(medical), 'original_sha256': sha256_file(args.bethesda)},
        'general': {**general_stats, 'sha256': sha256_file(general)},
        'source_manifest_sha256': sha256_file(manifest),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n=== CORPUS SUMMARY ===')
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f'\nDone -> {out}')


if __name__ == '__main__':
    main()
