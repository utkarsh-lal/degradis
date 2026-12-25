# The real-capture check

This folder lets you test any retriever of the Degradis harness on real photographs and scans of document pages,
and compare it with the 12 visual systems of the Degradis paper.

## What the check measures

Two public collections, made by other teams, hold real captures of document pages:

- **C1, Real5-OmniDocBench**: 3,105 captures of 621 English pages of OmniDocBench, in five conditions: scanned,
  photographed while warped, photographed from a screen, photographed under uneven light, and photographed at a skew.
- **C2, PureDocBench**: 441 real-degraded captures of 441 Latin-script pages, each in one condition: a phone photo
  of a print, a phone photo of a photocopy, a phone photo of a monitor, or a compressed screenshot.

For every query, the retriever searches the clean pages of the collection (1,355 pages for C1, 446 for C2). Then
only the page that answers the query is replaced by its capture; every other page stays clean. **R** is the share
of clean retrieval quality (nDCG@5) that is kept. R = 1 means no loss. R can be a little above 1 when a capture
happens to rank higher than its clean page.

Nothing here is an image. The tool downloads the pages and captures from their own datasets, rebuilds each capture
exactly as it was prepared for the paper, and checks every rebuilt image against a recorded pixel checksum.

## What you need

- This repository's Python environment (`requirements-default.lock`; see `docs/ENVIRONMENTS.md`).
- A GPU for real models. A 24 GB GPU covers every reference system. Embedding real models on a CPU takes days.
- Disk space: C1 needs 11.0 GB. C2 needs 44.6 GB while its archive is unpacked and 7.0 GB afterwards.
- Time for one model, C1 and C2 together, on a 24 to 48 GB GPU: about half an hour (ColModernVBERT) to two and a
  quarter hours (DSE). C1 alone takes about two thirds of that.

## Licences and terms

| Folder or file | Licence |
|---|---|
| `c1/` (everything derived from Real5-OmniDocBench and OmniDocBench: queries, labels, identifiers, checksums, preparation records, scores, `reference.json`) | OmniDocBench's terms: research use only, not for commercial use; also subject to the terms of the original documents. See `c1/NOTICE.md`. |
| `c2/` (everything derived from PureDocBench) | CC BY 4.0, with attribution and a change notice. See `c2/NOTICE.md`. |
| `pins.json`, `manifest.json` | CC BY 4.0 (Degradis metadata: upstream identifiers, revisions and hashes). |
| `README.md`, `c1/NOTICE.md`, `c2/NOTICE.md` | MIT, like the other Degradis documentation. |

The real-capture values you compute for C1 follow OmniDocBench's terms too. `fetch` prints each source's terms
and downloads nothing until you pass `--accept-terms`.

## Steps

Run every command from the repository root.

```
python scripts/run_realcapture.py plan                                   # files, bytes, disk, items, terms
python scripts/run_realcapture.py fetch --accept-terms --components C1,C2
python scripts/run_realcapture.py verify-data --components C1,C2 --workers 4
python scripts/run_realcapture.py verify-reference                       # seconds, no download
python scripts/run_realcapture.py self-test                              # about a minute, no download
python scripts/run_realcapture.py run --model ROW --components C1,C2
python scripts/run_realcapture.py compare --model ROW
python scripts/run_realcapture.py toml --model ROW
```

`ROW` is a result row of the harness registry (for example `dse`). For a new model, keep its wrapper module
outside the repository and pass it with `--wrapper-modules MODULE --extra-path FOLDER`. `python -m
docrobust.realcapture` works the same way. Downloads go to `data_cache/realcapture/upstream` and runs to
`data_cache/realcapture/runs`; inside the repository, the tool writes only under `data_cache/`.

A quick test on the CPU uses the smoke set: 4 answering pages with their 20 captures and 28 small distractor pages
(52 images, 29 MB, plus the OmniDocBench annotation file):

```
python scripts/run_realcapture.py fetch --set smoke --accept-terms --components C1
python scripts/run_realcapture.py verify-data --set smoke --components C1
python scripts/run_realcapture.py run --set smoke --components C1 --model toy-grid --wrapper-modules quickstart_retriever --extra-path examples --device cpu
```

A smoke run proves that the tool works on your machine. Its numbers are not comparable with the reference systems.

Exit codes: 0 done; 1 a check failed; 2 a usage error or a refused request; 3 more work remains (run the same
command again); 4 a download failed. A killed run resumes where it stopped.

## How R is computed

1. Every score is stored at float16 precision.
2. For each query, nDCG@5 is computed with one relevant page and trec_eval's tie rule: pages with equal scores are
   ordered by page id, the higher id first.
3. The swap uses paired mode. The answering page's clean score is shifted by (capture score minus the score of the
   clean page embedded again in the same pass). This cancels run-to-run drift.
4. For each condition, R is a ratio of sums: the sum of the swapped nDCG@5 over the queries, divided by the sum of
   their clean nDCG@5. The sums run over the full sorted list of answering pages, with zeros for pages that have no
   capture in that condition. Summing only the pages with a capture changes the last digits of a few C2 values.
5. Only the primary queries count. The mean R of C1 is the plain mean over its five conditions. The mean R of C2 is
   the mean over the three photo conditions; the compressed screenshot is reported but not averaged.
6. The 95% interval resamples pages (B = 10,000; C2 within each condition). The resampling is seeded from the text
   `degradis-realcapture-1|<component>|<query set>`, so every run draws the same pages.

`verify-reference` recomputes every value of `c1/reference.json` and `c2/reference.json` from `scores.jsonl` this
way and requires exact equality. An independent re-implementation may allow a difference of 1e-12.

## What the pixel checks prove

`verify-data` and `run` rebuild every capture from its raw file and its preparation record: the recorded sheet crop,
the recorded quarter turns, a centre crop to the page's aspect ratio, and a resize to the clean page's size. Each
rebuilt image must match its recorded pixel checksum, so a model sees exactly the pixels the reference systems saw.

The checksums were made on Linux x86-64 machines with AVX-512 CPUs, where every capture rebuilds exactly. Other
platforms have not been verified yet. C2 rebuilds have not been tried off those machines.

If a check fails, `verify-data` writes the decoder, resampler and CPU details to
`data_cache/realcapture/verify/<component>.json`. A different image library or CPU can change a few pixels.
`run --allow-pixel-mismatch` goes on anyway, but then the run is marked not pixel-exact and prints no submission
block.

## Differences from the runs behind the paper

- The paper's runs embedded every generated query at once; this tool embeds only the released queries (718 for C1,
  648 for C2). It embeds no grayscale control image, and it groups each page with its captures. So the batches
  differ, and a re-run of a reference system can differ slightly even on the same GPU.
- **Withheld queries.** Six queries (four of C1, two of C2) are left out, here and in the paper, because the authors
  judged them wrong or unclear. Four more primary C1 queries are not released, because a personal detail in them
  could not be removed and rebuilt exactly (see Privacy). The C1 reference values in this folder are therefore
  computed on the 714 released primary queries, not on the paper's 718. The largest difference from the paper's
  values is 0.0018 in R for one system and condition, and 0.0013 in one system's mean R. The ten-system mean R of C1
  is 0.9762 here and 0.9758 in the paper. The C2 values are the paper's values.

## Files

| File | What it holds |
|---|---|
| `pins.json` | The upstream datasets and their pinned revisions, the PureDocBench archive parts, the pixel stack, counts and the two check sets. |
| `manifest.json` | SHA-256, size and licence of every data file; the data version; the accepted data versions and runner hashes. |
| `c1/files.jsonl`, `c2/files.jsonl` | Every upstream file the check needs, with its SHA-256 and size. |
| `c1/pages.jsonl`, `c2/pages.jsonl` | The pool pages in column order, their eligibility and their clean pixel checksums. |
| `c1/captures.jsonl`, `c2/captures.jsonl` | One row per capture: condition, preparation record, expected geometry, pixel checksum. |
| `c1/queries.jsonl`, `c2/queries.jsonl` | The released queries: the primary set, plus 4 C1 and 28 C2 queries that pass only when Phi-3.5's final verdict counts and not its four checks. The scores use the primary set only. |
| `c1/qrels.jsonl`, `c2/qrels.jsonl` | The one relevant page of each query. |
| `c1/scores.jsonl`, `c2/scores.jsonl` | Exact compact scores of the 12 reference systems: the answering page's clean, fresh and capture scores, and every other page scoring at least the fifth-best other page. |
| `c1/reference.json`, `c2/reference.json` | Each reference system's R per condition, mean R and run settings, and the ten-system mean. |
| `c1/NOTICE.md`, `c2/NOTICE.md` | The terms of each folder and the credits. |

The data version is the first 16 hex digits of a SHA-256 over the 11 data files that define the check (`pins.json`
and the files, pages, captures, queries and qrels of both folders). A run records it, together with a hash of the
tool's code.

## Privacy, removal requests and credits

The released query texts were checked for personal details. Where a query names a real person or holds an e-mail
address or a home address, those words are removed from the public file and rebuilt on your machine from the pinned
annotation file (53 C1 queries and 1 C2 query). No hash of a removed span is published. Four C1 queries whose
details could not be rebuilt exactly are not released. PureDocBench's card states that its documents and the people
in them are synthetic.

To ask for an item to be removed, open an issue on the repository. A removal is made by a normal commit and gives a
new data version; earlier data versions stay accepted, so earlier results stay valid and are marked as such.

Please cite Real5-OmniDocBench, OmniDocBench and PureDocBench when you use this check; the citations are in
`c1/NOTICE.md` and `c2/NOTICE.md`.
