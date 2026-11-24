#!/usr/bin/env python3
"""Prepare the REAL WikiText-103 corpus for the official MLPerf BERT reference.

The reference (`mlcommons/training`, `retired_benchmarks/bert/`) takes a corpus of *one sentence per
line*, articles separated by a blank line, and turns it into TFRecords with its own
`create_pretraining_data.py`. This script produces that input from WikiText-103, and it does it
with the reference's own segmentation (`sent_tokenize`, the same call
`cleanup_scripts/do_sentence_segmentation.py` makes) so the corpus the reference sees is the corpus
its own pipeline would have produced.

Nothing here is a stand-in: the whole of `wiki.train.tokens` is converted, and the script prints
the SHA-1 of the archive it downloaded next to the SHA-1 of the file it produced.

    python3 prepare_wikitext103.py --out_dir /path/to/wikitext103

Writes:
    train.txt   one sentence per line, articles separated by a blank line
    eval.txt    the same, from `wiki.valid.tokens` (the reference's dev split)
    MANIFEST.json  sizes, line counts and SHA-1s

**What this corpus is not.** The MLPerf Training BERT benchmark's own corpus is `mlcommons_c4`
(the v1.0 reference's corpus is the preprocessed `enwiki-20200101`, ~365 GB of TFRecords). WikiText-
103 is a real, public, differently-shaped corpus; the row it produces is therefore an *adapted
suite* under the official harness, never an official submission. See `README.md`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import urllib.request
import zipfile

# The canonical archive. The release page that used to list the archive's checksum is gone (the
# host answers 404 for it and serves only the file), so the archive's identity is established two
# ways instead: the *published structure* of WikiText-103 (the line counts below, which a
# truncated or substituted download cannot reproduce), and the archive's own MD5 and SHA-1, which
# the manifest carries as the reproduction key.
WIKITEXT_URL = 'https://wikitext.smerity.com/wikitext-103-v1.zip'

# The reference's WordPiece vocabulary. The reference's README points at the MLCommons R2 bucket
# (`https://training.mlcommons-storage.org/wikipedia_for_bert/input_files`), which now answers
# 404; the file itself is the upstream BERT release's `vocab.txt`, and it is fetched from there.
# The SHA-1 is recorded in the manifest so the substitution is visible and reproducible.
VOCAB_URL = 'https://huggingface.co/bert-base-uncased/resolve/main/vocab.txt'
VOCAB_SHA1 = 'c3b4105373feaa5b0b2c332321c1e592d6f39658'

# The published line counts of the WikiText-103 release.
WIKITEXT_LINE_COUNTS = {
    'wiki.train.tokens': 1_801_350,
    'wiki.valid.tokens': 3_760,
    'wiki.test.tokens': 4_358,
}

# The host answers 403 to a default urllib agent; it wants a browser-ish one.
CORPUS_USER_AGENT = 'Mozilla/5.0 (X11; Linux x86_64) webtrainer-mlperf-arm/1.0'

# A WikiText heading line: " = Title = ". The reference's own cleanup drops the page titles; these
# are the same artifact in this corpus and are dropped the same way.
HEADING = re.compile(r'^\s*=.*=\s*$')


def md5_of(path: str) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha1_of(path: str) -> str:
    h = hashlib.sha1()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, path: str) -> str:
    if os.path.exists(path):
        print(f'== archive already present: {path}', file=sys.stderr)
        return sha1_of(path)
    print(f'== downloading {url}', file=sys.stderr)
    request = urllib.request.Request(url, headers={'User-Agent': CORPUS_USER_AGENT})
    with urllib.request.urlopen(request, timeout=900) as response, open(path, 'wb') as out:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    return sha1_of(path)


def segment(lines: list[str]) -> list[str]:
    """Paragraphs -> sentences, with the reference's own call.

    `cleanup_scripts/do_sentence_segmentation.py` uses `nltk.tokenize.sent_tokenize`; this is the
    same call on the same kind of input. The reference's `nltk` is not optional: a different
    segmenter would silently produce a different corpus.
    """
    try:
        from nltk.tokenize import sent_tokenize
    except ImportError as exc:  # pragma: no cover - environment guard
        raise SystemExit(
            'nltk is required: the reference segments with nltk punkt, and a different '
            'segmenter would produce a different corpus'
        ) from exc
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            out.append('')
            continue
        for sentence in sent_tokenize(stripped):
            sentence = sentence.strip()
            if sentence:
                out.append(sentence)
    return out


def convert(tokens_path: str, out_path: str) -> tuple[int, int]:
    """One WikiText tokens file -> one sentence-per-line file. Returns (sentences, articles)."""
    with io.open(tokens_path, 'r', encoding='utf-8') as handle:
        raw = handle.read().split('\n')
    kept: list[str] = []
    for line in raw:
        if HEADING.match(line):
            # A page title: dropped, like the reference drops the title after `<doc`.
            kept.append('')
            continue
        kept.append(line)
    sentences = segment(kept)
    articles = 0
    with io.open(out_path, 'w', encoding='utf-8') as out:
        previous_blank = True
        for sentence in sentences:
            if not sentence:
                if not previous_blank:
                    out.write('\n')
                    articles += 1
                    previous_blank = True
                continue
            out.write(sentence + '\n')
            previous_blank = False
    return sum(1 for s in sentences if s), articles


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir', required=True, help='where to write the corpus')
    parser.add_argument('--archive', default=None, help='a local wikitext-103-v1.zip to reuse')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    archive = args.archive or os.path.join(args.out_dir, 'wikitext-103-v1.zip')
    digest = download(WIKITEXT_URL, archive)
    md5 = md5_of(archive)
    print(f'== archive md5 {md5} sha1 {digest}', file=sys.stderr)

    extract_dir = os.path.join(args.out_dir, 'extracted')
    os.makedirs(extract_dir, exist_ok=True)
    train_tokens = os.path.join(extract_dir, 'wiki.train.tokens')
    valid_tokens = os.path.join(extract_dir, 'wiki.valid.tokens')
    if not (os.path.exists(train_tokens) and os.path.exists(valid_tokens)):
        print('== extracting', file=sys.stderr)
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                if member.endswith('wiki.train.tokens') or member.endswith('wiki.valid.tokens'):
                    with zf.open(member) as src, open(
                        os.path.join(extract_dir, os.path.basename(member)), 'wb'
                    ) as dst:
                        dst.write(src.read())

    train_out = os.path.join(args.out_dir, 'train.txt')
    eval_out = os.path.join(args.out_dir, 'eval.txt')
    # The corpus's published structure: a truncated or substituted download cannot reproduce it.
    for name, expected in WIKITEXT_LINE_COUNTS.items():
        path = os.path.join(extract_dir, name)
        if not os.path.exists(path):
            continue
        with io.open(path, 'r', encoding='utf-8') as handle:
            actual = sum(1 for _ in handle)
        if actual != expected:
            raise SystemExit(
                f'{name} has {actual} lines, the published WikiText-103 release has {expected}. '
                'Refusing to hand the reference a corpus that is not the one it was published as.'
            )
        print(f'== {name}: {actual} lines (published count ok)', file=sys.stderr)

    train_sentences, train_articles = convert(train_tokens, train_out)
    eval_sentences, eval_articles = convert(valid_tokens, eval_out)
    print(
        f'== train: {train_sentences} sentences in {train_articles} articles; '
        f'eval: {eval_sentences} sentences in {eval_articles} articles',
        file=sys.stderr,
    )

    manifest = {
        'source_url': WIKITEXT_URL,
        'source_sha1': digest,
        'source_md5': md5,
        'train': {
            'path': os.path.basename(train_out),
            'bytes': os.path.getsize(train_out),
            'sha1': sha1_of(train_out),
            'sentences': train_sentences,
            'articles': train_articles,
        },
        'eval': {
            'path': os.path.basename(eval_out),
            'bytes': os.path.getsize(eval_out),
            'sha1': sha1_of(eval_out),
            'sentences': eval_sentences,
            'articles': eval_articles,
        },
        'vocab': {
            'path': 'vocab.txt',
            'url': VOCAB_URL,
            'sha1': vocab_sha1,
            'tokens': vocab_tokens,
            'note': (
                'The reference README points at the MLCommons R2 bucket for this file; that path '
                'now answers 404, so the identical upstream BERT release vocab.txt is used.'
            ),
        },
        'note': (
            'WikiText-103 is a real corpus, but it is NOT the MLPerf Training BERT benchmark '
            'corpus (mlcommons_c4, and the v1.0 reference used the preprocessed enwiki-20200101). '
            'A row measured on this corpus is an adapted suite under the official harness.'
        ),
    }
    # The reference's WordPiece vocabulary, fetched and hashed.
    vocab_path = os.path.join(args.out_dir, 'vocab.txt')
    vocab_sha1 = sha1_of(vocab_path) if os.path.exists(vocab_path) else None
    if vocab_sha1 is None:
        vocab_sha1 = download(VOCAB_URL, vocab_path)
    if vocab_sha1 != VOCAB_SHA1:
        raise SystemExit(
            f'the vocabulary SHA-1 does not match the upstream BERT release: {vocab_sha1} != '
            f'{VOCAB_SHA1}'
        )
    with io.open(vocab_path, 'r', encoding='utf-8') as handle:
        vocab_tokens = sum(1 for _ in handle)
    print(f'== vocab.txt: {vocab_tokens} tokens, sha1 {vocab_sha1}', file=sys.stderr)

    manifest_path = os.path.join(args.out_dir, 'MANIFEST.json')
    with open(manifest_path, 'w') as handle:
        json.dump(manifest, handle, indent=2)
        handle.write('\n')
    print(f'== manifest: {manifest_path}', file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
