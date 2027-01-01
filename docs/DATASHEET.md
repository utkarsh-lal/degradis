# Degradis — Datasheet

This datasheet follows *Datasheets for Datasets* (Gebru et al., 2021). Sections 1 to 6 are
a short guide. The full details follow, and each part there ends with the files its answers come from.
The paper says who made the dataset, how AI was used and how it was funded.

| | |
|---|---|
| Dataset name | **Degradis** — a severity-controlled corruption-robustness benchmark for visual document retrievers (the Python package and CLI are still named `docrobust`; the benchmark name is Degradis) |
| Datasheet version | For the v1.0.0 public release; first prepared 2026-09-06, updated 2026-12-31 |
| Maintainers / contact | The authors; contact Utkarsh Lal — utkarsh.lal.official1@gmail.com |
| Dataset repository | [`utkarsh-lal/degradis`](https://huggingface.co/datasets/utkarsh-lal/degradis) on Hugging Face |
| Code repository | <https://github.com/utkarsh-lal/degradis> |
| Archival DOI | [`10.5281/zenodo.24406003`](https://doi.org/10.5281/zenodo.24406003) (Zenodo) |
| Taxonomy version | v1.0 (LOCKED 2026-07-02, `configs/taxonomy.yaml`) |
| Code license | MIT (`LICENSE`); vendored ImageNet-C functions Apache-2.0 (`NOTICE`) |
| Data licenses | Per subset, inherited from upstream; the generated look-alike pages CC-BY-4.0 — see Section 6 |

---

## 1. Purpose

Degradis measures how well visual document retrievers still find the right page when the pages they
index are damaged. The queries stay clean. It applies 12 types of damage from five families
(photometric, geometric, compression, blur, scan-physical), each at four levels, to 13,551 pages: a
hard set of annual reports and earnings slides (5,222), the ten ViDoRe V1 subsets (6,729) and generated
look-alike pages (1,600). The hard set is the main set: compare new retrievers there (Section 5).

Each level has fixed settings, and a separate OCR engine measures how much harder it makes the text to
read (ΔCER, the added character error). So you can see which damage hurts a retriever, and at which
level, instead of one overall score. The paper relates retrieval loss to this same measure. One combined
type (`dim_scan`) is measured but not used in retrieval.

## 2. What is in it

| Set | Pages | Queries | What it holds |
|---|---:|---:|---|
| **Hard set** | 5,222 | 1,361 | 2,942 pages from annual reports (the FY2024 10-K filings of six US banks) and 2,280 earnings slides (65 quarterly decks of IBM, 2008 to 2024) |
| **ViDoRe V1** | 6,729 | 3,943 | Ten subsets of an existing benchmark: reports, scanned documents, tables, infographics and scientific figures; eight in English, two in French |
| **Look-alike pages** | 1,600 | 4,800 | Generated business pages in 200 families of eight; the pages of a family differ only in their printed values |
| **Total** | **13,551** | **10,104** | |

Every page has 48 damaged versions (12 types × 4 levels), which makes 650,448 damaged images. Each
query has labels that say which page or pages answer it.

Where to find it:

- **Hugging Face:** 61,296 damaged images (22.7 GiB) from two ViDoRe V1 subsets, `tatdqa` and `shiftproject`,
  and the clean look-alike pages with their queries.
- **GitHub:** the code, which rebuilds all other damaged images on your machine, the OCR-error
  measurements and the scores of every system.
- **Zenodo:** the stored score of every query against every page (17.7 GB) and a copy of the code.

Three smaller tests use real documents:

- **Real slide families:** 111 groups of earnings slides that reuse one template across quarters (228 queries).
- **Real captures** (`realcapture/`): scans and photographs of pages made by other teams, with 718 queries on
  Real5-OmniDocBench and 620 on PureDocBench in the paper's results.
- **Real blur** (5.7): the authors' photographs of 20 printed `tatdqa` pages, out of focus at three strengths, with 120
  queries. The settings and losses are in `docs/real_blur/`; the photographs are not part of the release.

*Full details: 2.1 to 2.15.*

## 3. How it was made

- **ViDoRe V1 and the hard set** were downloaded from their original repositories at fixed versions. Their
  queries and labels are unchanged.
- **The look-alike pages** are synthetic and made from scratch. Claude was used to create the generator
  (`gen_families.py`), including the page layouts, wording (much of it written by the authors) and query
  templates. No language model runs when pages are made. The generator picks a layout and fictitious names for
  each family, then draws random values for every page until each queried value is unique in its family. So the
  right page for each query is known.
- **The damage** comes from 12 types. Six use ImageNet-C's published code, three use Augraphy's effects and three
  our own OpenCV routines. Each damaged image is one clean page passed through one type at one level. No AI model
  runs in this step, and the same page always gets the same damage.
- **The levels** have fixed settings that were not tuned to any retriever. An OCR engine that no evaluated system
  uses (docTR) read the clean and the damaged version of 175 ViDoRe V1 pages and of 25 pages from each half of the
  hard set. The added reading error (ΔCER) is the measure of each level.
- **The real-capture queries** were written by Mistral-7B-Instruct-v0.3 from the text of the pages and filtered
  with automatic tests and Phi-3.5-mini-instruct.

*Full details: 3.1 to 3.9 (sources, look-alike pages) and 4.1 to 4.9 (damage, settings, levels).*

## 4. Checks

- **By hand:** the authors checked 700 items, one person per item: 400 answer-location labels made by a model and
  300 queries (100 each from the look-alike pages, the real slide families and the real captures). 3.4 gives the
  results.
- **Images:** pixel checksums show whether a rebuilt image is exact. ViDoRe V1 has one per image, the hard set
  and the look-alike pages one per type and level. On another kind of machine a few types can differ slightly (4.4).
- **Levels:** on the ViDoRe V1 pages, the mean reading error never falls from level 1 to level 4 for any type. Three
  more OCR engines agree on this order within a small tolerance, except for one step with Tesseract (4.6).
- **Labels:** an audit of the hard set found eight queries with doubtful labels. The paper's tests are also run
  without them (2.9).
- **Scores:** every result on the three sets can be recomputed from the stored scores, without a GPU.
- **Real damage:** real scans and photos lose about as much quality as synthetic pages with the same share of
  unreadable words, or more: under 5% with under half of the words lost, about a fifth with over three quarters
  lost (5.4).
- **Code:** more than 1,000 automated tests.

*Full details: 2.9, 3.4, 4.4, 4.6 and 5.4.*

## 5. How to use it

**Compare retrievers on the hard set.** The leaderboard ranks them by mean nDCG@5 under its seven
heavy conditions: the strongest level of defocus blur, motion blur, ink bleed, rotation, perspective, pixelate and
resolution loss. Clean nDCG@5, mean R (damaged score divided by clean score) and ViDoRe V1 are shown beside it.
A new entry needs only the clean hard set and these seven conditions, about 47,000 page images. Models trained on
damaged pages are ranked separately.

| To | Use |
|---|---|
| compare a new retriever | the hard set |
| compare with published results | ViDoRe V1 |
| test whether a retriever reads printed values | the look-alike pages |

The README has a five-step quickstart. Adding a retriever takes one wrapper module, and scoring it needs a GPU with
24 GB. A small test runs on a laptop CPU in under five minutes.

Four rules:

- Compare types by their reading error (ΔCER), not by their level number. Level 4 of one type can be milder than
  level 1 of another.
- Give every subset the same weight. One subset, tatdqa, holds about 42% of the ViDoRe V1 queries.
- Never show a damaged page as an original.
- Do not share rebuilt images of the pages that we may not redistribute (Section 6).

The damage is synthetic and applied one type at a time, the hard set is financial and most pages are in English.

*Full details: 5.1 to 5.7.*

## 6. Licences and upkeep

| Part | Terms |
|---|---|
| Code | MIT |
| Degradis's own data: look-alike pages, reading-error measurements, scores | CC BY 4.0 |
| Damaged `tatdqa` images | CC BY 4.0, with a note that the pages were changed |
| Damaged `shiftproject` images | MIT tag, plus The Shift Project's own terms: name the source and label the pages as damaged for research |
| The other eight ViDoRe V1 subsets and the hard set | No images shared. The code rebuilds them from the originals, which keep their own terms |
| Real captures | No images shared. The Real5-OmniDocBench queries, labels and scores are for non-commercial research only; those of PureDocBench are CC BY 4.0 |

- **Access:** everything opens without a login.
- **Privacy:** Degradis collects no new data about people. Names can appear where they appear in the original public
  documents (2.14).
- **Removal requests:** write to utkarsh.lal.official1@gmail.com. The item is taken down promptly, within days (6.8).
- **Updates:** the authors maintain the release. Every version has a number and a changelog. A change to the
  damage settings needs a new taxonomy version, and published results are never overwritten.
- **Plans:** a version 2 will add combined damage, real photographs with blur, hard pages outside finance and more
  languages. The pages and scores of version 1 stay unchanged (7.7).
- **Archive:** the stored scores have a DOI, so the results can be recomputed without the maintainers.

*Full details: 6.1 to 6.8 and 7.1 to 7.8.*

---

# Full details

This part follows the questions of *Datasheets for Datasets*. A number such as 3.4 always points here.

## Composition (2.1 to 2.15)

**2.1 What do the instances represent?**
Degradis has four kinds of instances, all keyed to the same page identifiers:

1. **Corrupted page images** — one JPEG per (subset, page, corruption type, severity)
   cell, a synthetic degradation of a clean page. Only the two
   *redistributable* subsets ship as images; the eight *loader-only* subsets of the v1.0
   grid (tabfquad among them since 2026-09-25) ship as a deterministic transform that
   regenerates the identical pixels from the upstream pages (never as images).
2. **Manifest rows** — one per corrupted cell: `dataset`, `image_id`, `corruption`,
   `severity`, `seed`, `checksum` (decoded-pixel SHA-256), plus `bytes`, `file_sha256`
   and `path` for the shipped files. They cover the ten ViDoRe V1 subsets. The two financial
   subsets and the look-alike pages have no per-image manifest; their check is one digest
   per condition in the result rows (4.4).
3. **Calibration rows** — per (page, type, severity) covariates (SSIM, MS-SSIM,
   held-out-engine ΔCER) on a 175-page panel, aggregated into a per-condition table
   and a cross-type band table, plus a 25-page panel for each financial subset (4.6).
4. **Score-store rows and matrices** — per (system, subset, condition) retrieval
   metrics in a frozen store, backed by persisted fp16 query×page score matrices from
   which every published metric recomputes bit-exactly on ViDoRe V1; results on the hard set
   and the look-alike pages recompute to floating-point precision.

Queries and relevance judgements (qrels) of the ViDoRe V1 and financial subsets are
inherited unchanged from upstream. The 1,600 look-alike pages and their 4,800 queries (each
in two phrasings) are generated by Degradis (`docs/v1_1/ws_c/gen_families.py`). Degradis
also adds answer-location labels for infovqa and D2 (`realmmrag_finslides`), assigned by the
vision-language model InternVL2.5-8B; tatdqa and D1 (`vidore_v3_finance_en`) use upstream
labels (3.4).

**2.2 How many instances are there?**

*Corpus (upstream pages, export-verified 2026-07-02, pixel-checksum deduplicated):*

| Subset key | Upstream repository | Tier | License tag | Unique pages | Queries | Query provenance (upstream card) | Language |
|---|---|---|---|---:|---:|---|---|
| `shiftproject` | `vidore/shiftproject_test` | 1 redistributable | `mit` + The Shift Project's reuse terms | 1,000 | 100 | Generated with Claude-3 Sonnet, human-filtered | French |
| `tatdqa` | `vidore/tatdqa_test` | 1 redistributable | `cc-by-4.0` (modification notice required) | 277 | 1,663 | Manually annotated by human experts in finance | English |
| `tabfquad` | `vidore/tabfquad_test_subsampled` | 2 loader-only (since 2026-09-25) | `mit` (compilation only; table-crop sources unknown) | 70 | 280 | Human-annotated queries augmented with GPT-4V-generated queries | French |
| `syntheticdocqa_artificial_intelligence` | `vidore/syntheticDocQA_artificial_intelligence_test` | 2 loader-only | `mit` (covers the compilation only) | 968 | 100 | Generated with Claude-3 Sonnet, human-filtered | English |
| `syntheticdocqa_energy` | `vidore/syntheticDocQA_energy_test` | 2 loader-only | `mit` (compilation only) | 977 | 100 | Generated with Claude-3 Sonnet, human-filtered | English |
| `syntheticdocqa_government_reports` | `vidore/syntheticDocQA_government_reports_test` | 2 loader-only | `mit` (compilation only) | 972 | 100 | Generated with Claude-3 Sonnet, human-filtered | English |
| `syntheticdocqa_healthcare_industry` | `vidore/syntheticDocQA_healthcare_industry_test` | 2 loader-only | `mit` (compilation only) | 965 | 100 | Generated with Claude-3 Sonnet, human-filtered | English |
| `docvqa` | `vidore/docvqa_test_subsampled` | 2 loader-only | `mit` (compilation only) | 500 | 500 | Manually annotated | English |
| `infovqa` | `vidore/infovqa_test_subsampled` | 2 loader-only | `mit` (compilation only) | 500 | 500 | Manually annotated | English |
| `arxivqa` | `vidore/arxivqa_test_subsampled` | 2 loader-only | `cc-by-sa-4.0` (tag conflicts with upstream figure rights) | 500 | 500 | Generated synthetically with GPT-4 Vision | English |
| **Total, v1.0 grid (10 subsets)** | | | | **6,729** | **3,943** | | 8 English / 2 French |
| `vidore_v3_finance_en` | `vidore/vidore_v3_finance_en` | 2 loader-only (v1.1) | `cc-by-4.0` (covers the annotations; the pages are publicly available SEC filings, licensing inherited from their publishers) | 2,942 | 309 | 215 human, 94 synthetic; graded multi-page qrels | English |
| `realmmrag_finslides` | `ibm-research/REAL-MM-RAG_FinSlides` | 2 loader-only (v1.1) | `cdla-permissive-2.0` | 2,280 | 1,052 | Pixtral-12B-generated, LLM-filtered, three rephrase levels | English |
| `template_collapse_v1_1` (look-alike pages) | generated by Degradis (3.9) | 1 redistributable | `cc-by-4.0` | 1,600 | 4,800 | Fixed templates, two phrasings each | English |
| **Total, all three sets** | | | | **13,551** | **10,104** | 48 conditions make 650,448 damaged images | |

Tier totals on the v1.0 grid: Tier 1 = 1,277 pages / 1,763 queries; Tier 2 = 5,452 pages /
2,180 queries (1,347 / 2,043 and 5,382 / 1,900 until tabfquad moved to Tier 2 on
2026-09-25). The two financial rows are the v1.1 hard set (`grid="v1.1"`, counts measured
2026-09-25 from the pinned parquet files, never pooled with the v1.0 macro): 2 subsets,
5,222 pages, 1,361 queries.
Page sizes: the annual reports (`vidore_v3_finance_en`) are 1700×2200 pixels, the earnings
slides (`realmmrag_finslides`) mostly 1080×658 or 1188×968, and the generated look-alike
pages (`template_collapse_v1_1`) 1654×2339.

*Real-capture check.* `realcapture/`, added to the code repository in the release after v1.0.0, tests
retrievers on scans and photographs made by other teams. The user's machine rebuilds the images; it
is not a registry subset.

| | Real5-OmniDocBench | PureDocBench (secondary) |
|---|---|---|
| Captures | 3,105: 621 English pages in five conditions (scanned, warped, screen photo, uneven light, skewed) | 441 of 441 Latin-script pages: 380 photographs of prints, photocopies or a monitor, and 61 compressed screenshots |
| Pages searched | all 1,355 clean pages of OmniDocBench v1.5 | 446 clean pages |
| Queries in the paper's results | 718 | 620 |

A page is used only if docTR can read its clean version. Mistral-7B-Instruct-v0.3 wrote the queries
from the pages' ground-truth text, never from the images; each has one relevant page. A query was kept
only if it passed four tests:

1. Its format is valid.
2. If it asks for a value, the value is on its page and on no other page.
3. BM25 over the ground-truth text ranks its page first.
4. Phi-3.5-mini-instruct answers yes to four checks. Value query: it does not point at the page ("in
   this table"), the page gives this answer, and only one answer, and the query does not contain it.
   Topic query: it does not point at the page, the page covers it, it is specific to the page, and
   it is clear English.

No test compares a query's wording with its page: 347 of the 718 repeat more than three words in a row
from it. The queries are easy: on the clean Real5 pages, the ten systems run on every condition average
nDCG@5 0.97. The release leaves out the six queries that our hand check removed (3.4) and four whose
personal details could not be rebuilt (2.14). It adds 4 and 28 queries that pass when only Phi-3.5's
final verdict counts and not its four checks.

Two further registry entries are Tier 3 *eval-only* placeholders (RVL-CDIP, Tobacco3482:
UCSF Industry Documents Library terms; IDs + scores only, never images). They were
reserved for a real-degradation check that the real-capture check of 5.4 has replaced;
**no score is published on them**.

*Corruption grid:* 12 core types × 4 severities = 48 corrupted conditions + clean = 49
conditions per page; the compound `dim_scan` adds 4 more variants (53 per page in the
taxonomy). A full pass over the 10 subsets encodes 6,729 × 49 = 329,721 page images
(≈330,000).

*Shipped Tier-1 images:* shiftproject 48,000 + tatdqa 13,296 = **61,296 JPEG images
(quality 85), 24,335,431,774 bytes = 22.7 GiB** (1,277 pages × 48 conditions). The v1.0
Tier-1 build (2026-07-02) was 1,347 pages × 48 conditions = **64,656 JPEG images, 23.1 GB,
zero build failures** — shiftproject 48,000, tatdqa 13,296, tabfquad 3,360 (manifest row
counts); tabfquad's 3,360 are not redistributed since 2026-09-25 (its manifest stays as a
loader-tier manifest). Clean pages are **not** re-shipped (they load from the pinned
upstream revisions); `dim_scan` is excluded from the shipped shard set (separate
optional artifact; not evaluated in v1.0).

*Loader-tier cells (regenerable, never shipped):* 5,452 pages × 48 = 261,696 corrupted
images on the v1.0 grid (5,382 × 48 = 258,336 before tabfquad joined the tier on 2026-09-25).

*Calibration:* 175 real pages (7 subsets × 25: shiftproject, the four syntheticDocQA
subsets, tabfquad, tatdqa) × 13 types × 4 severities = **9,100 rows**
(`docs/calibration/calibration_raw.jsonl`), aggregated to 52 condition rows
(`docs/calibration/calibration_table.csv`).

*Frozen score store* (`results/merged_v2/results.jsonl`, SHA-256
`a39d03b202004e9f7f66eed75c2e23525cf3143557627aeebb3c9dcad99adea9`): **5,952 rows**
over 15 evaluated systems —

| Roster | Systems | Grid | Cells each |
|---|---|---|---|
| Full grid (10) | `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct`, `ModernVBERT/colmodernvbert`, `MrLight/dse-qwen2-2b-mrl-v1`, `OpenSearch-AI/Ops-Colqwen3-4B`, `vidore/colpali-v1.3`, `vidore/colqwen2-v1.0`, `vidore/colqwen2.5-v0.2`, `Qwen/Qwen3-VL-Embedding-2B`, `jinaai/jina-embeddings-v4#multi`, `jinaai/jina-embeddings-v4#single` | 49 conditions × 10 subsets | 490 |
| Reduced grid (2) | `nvidia/llama-nemotron-colembed-vl-3b-v2`, `TomoroAI/tomoro-colqwen3-embed-8b` | clean + 12 types × severities {2, 4} × 10 subsets | 250 |
| OCR pipelines (3) | `ocr/bm25-tesseract` (243: 4 subsets × 49 + energy 47/49), `ocr/bm25-surya` (152), `ocr/bge-m3-surya` (152: 6 subsets × 25 + smoke) | partial panels, as stated | — |

On the hard set and the look-alike pages, the three OCR pipelines run on clean pages,
defocus blur s1–s4, and motion blur and ink bleed at s4.

Five `vidore/colSmol-256M` pilot cells are present in the store and excluded from every
aggregate. The fp16 score matrices behind this store total 1.9 GB; the archive holds 17.7 GB with
those of the hard set, the look-alike pages and the clean-JPEG control.

*Three newer visual models* were run after the study. They enter no average over the ten systems and no hypothesis
test. Their rows for the hard set and the look-alike pages are in `leaderboard/submissions/`.

| Checkpoint | What it ran |
|---|---|
| `tencent/EVIE-8B` | Hard set: clean, clean JPEG and the seven heavy conditions. Look-alike pages: clean, clean JPEG, defocus blur s2 and s4. ViDoRe V1: clean |
| `nvidia/Nemotron-3.5-Embed-8B-BF16`, `UCSC-VLAA/OpenEmbed-9B` | The same without ViDoRe V1 |

**2.3 Does the dataset contain all possible instances or is it a sample?**
The ViDoRe V1 pages are the complete evaluation set at the pinned revisions after deduplication, and
the financial subsets keep every page — not samples. The look-alike pages are a fixed set (3.9). The calibration panel is a 25-page sample per subset over
7 of the 10 subsets (docvqa, infovqa, arxivqa are not in the calibration panel; band
values for them are extrapolated from the other seven). The OCR panels and the two
reduced-grid systems cover the grid partially, exactly as tabulated above.

**2.4 What data does each instance consist of?**
Corrupted cells: an RGB JPEG (q85) with the *same pixel dimensions as its clean page*
(the geometry policy hard-asserts output shape = input shape for every type). Manifest
rows: the fields listed in 2.1. Calibration rows: subset, image id, type, severity,
SSIM, MS-SSIM, ΔCER, OCR engine. Score rows: metrics (nDCG@5/10, Recall@1/5/10, MRR)
plus a `versions` tuple (upstream HF revision, corruption-code version, taxonomy
version) and execution stamps (code commit, GPU type, run name, pseudonymized pod and host
labels, UTC bounds).

**2.5 Is there a label or target associated with each instance?**
Relevance judgements are the upstream qrels (query → page), unchanged; for the look-alike pages the
generator records the answer page. The
benchmark's targets are derived: ΔnDCG@5 and relative robustness R = m_corrupted /
m_clean per (system, subset, condition), with retr-mCE as a secondary league-table
metric normalized by the Tesseract→BM25 row under a 0.25 denominator floor.

**2.6 Is any information missing from individual instances?**
Yes, deliberately and disclosed: (a) loader-tier pixels are never shipped; (b) clean
pages are not re-shipped; (c) `dim_scan` shards are not in the Tier-1 build and no
`dim_scan` retrieval scores exist in v1.0; (d) the Tesseract panel covers 5 subsets
(shiftproject, tabfquad, tatdqa, artificial_intelligence, energy; arxivqa, docvqa, infovqa,
government_reports, healthcare never computed); the Surya panels cover 6 subsets at the
reduced grid (arxivqa, docvqa, tatdqa, artificial_intelligence, government_reports, healthcare); the two reduced-grid systems lack
severities 1 and 3; (e) the corruption-augmented LoRA recovery experiment was not run (roadmap); (f)
no eval-only-tier scores exist.

**2.7 Are relationships between individual instances made explicit?**
Yes. Every corrupted cell links to its clean page by (`dataset`, `image_id`) and to its
seed and checksum through the manifest; qrels link queries to pages; score matrices are
keyed by (system, subset, condition) with a validated sorted-docid ordering rule so any
metric recomputes from them; calibration rows join the score store on (corruption,
severity). Pages that are pixel-identical under different upstream filenames are kept
as distinct corpus pages (identity is the key, not the pixels): 6 such pages in tatdqa,
2 each in `syntheticdocqa_energy` and `syntheticdocqa_healthcare_industry`.

**2.8 Are there recommended data splits?**
Degradis is evaluation-only; all subsets are upstream *test* splits and there is no
training split. Every reported mean is a macro-average with equal subset weight
because tatdqa alone holds ≈42% of all queries (1,663 of 3,943). The hypothesis tests
count queries (H1, H5) or systems (H3, H4, H6); H2 is not tested. Bootstrap intervals resample
queries, subsets (H2) or pages (real captures).

**2.9 Are there any errors, sources of noise, or redundancies?**
Disclosed: (a) freezing the store collapsed 6,249 row copies to 5,952 unique cells;
193 duplicated cells (from cross-restart re-embedding) differ by at most 8.2×10⁻³
nDCG@5 (median 5.4×10⁻⁴), resolved by a declared winner rule, 16 disagreeing rows
dropped; this is fp16 re-embed nondeterminism, not corruption. (b) A pre-freeze
qrels-join defect silently dropped some hard-subset cells (biasing early snapshots
optimistic); every frozen number is post-fix. (c) Upstream label noise in queries/qrels
is inherited as-is. (d) Small-effect corruption types (shadow_lighting,
bad_photocopy, low-severity JPEG) sit at the OCR-noise floor of the calibration
covariate. (e) Per-page severity monotonicity is low for `perspective` (corner jitter
is redrawn per severity) although the population ladder is decisive. (f) v1.1:
pixel-identical pages are kept (finance_en 13, FinSlides 25, none gold); one finance_en
gold page has an unjudged near-copy (2 queries); 3 FinSlides query texts recur with
different gold pages (`docs/v1_1/ws_d/duplicate_audit_*.json`). These are the paper's eight queries
with doubtful labels; its tests are also run without them.

**2.10 Is the dataset self-contained, or does it link to external resources?**
Tier 1 (images + manifests), the calibration data, the frozen store and the matrices
are self-contained. The loader tier depends on continued availability of the upstream
`vidore/*` repositories: each is pinned to a 40-hex commit SHA (registry
`_PINNED_REVISIONS`, recorded 2026-07-01; the two v1.1 pins 2026-09-25), so a removed or rewritten upstream repo is
*detectable* (pins stop resolving) rather than silently corrupting, and published
scores remain interpretable through the version tuple. Pinned revisions:

| Subset | Pinned upstream commit |
|---|---|
| `arxivqa` | `b8a106812c8682bab08935cf5d1b4566c82562de` |
| `docvqa` | `49bf8f13e13c41dd8cdb0cae5314e31c1da1e0d6` |
| `infovqa` | `f793e830aaeae1ceb8a2df626fc555b3fd04d3db` |
| `shiftproject` | `6e6223b3839a3f4e62d676e70a1b715ee520cc66` |
| `syntheticdocqa_artificial_intelligence` | `5694fec64c57f7380f918435f9234b96d817b82a` |
| `syntheticdocqa_energy` | `a2f2f358463b03b84506849460ab5094a358526c` |
| `syntheticdocqa_government_reports` | `91cf66572d89c9cccac0661de227acaf04b44f64` |
| `syntheticdocqa_healthcare_industry` | `d973f3da3e60c8eaf566efa2f7d2a1515cba40ed` |
| `tabfquad` | `16c8e633612fbda7400bfcbbc31d61a7534f580f` |
| `tatdqa` | `b46fea43695e14697510104a3331d9e88683a416` |
| `vidore_v3_finance_en` (v1.1) | `7f432c176d82e27546501ad8064a713ac3071809` |
| `realmmrag_finslides` (v1.1) | `a4fafbf2868cddcc79c4ee522e59b8f8b993cdde` |

**2.11 Does the dataset contain data that might be considered confidential?**
Degradis adds no confidential data. Upstream page content is public: publicly filed
financial reports (tatdqa), publicly distributed think-tank reports (shiftproject),
French industry tables (tabfquad), web-crawled topical PDFs (syntheticDocQA),
litigation-released industry documents from the UCSF Industry Documents Library
(docvqa), web-collected infographics (infovqa), arXiv figures (arxivqa), 10-K filings (annual
reports) and earnings decks (slides). The look-alike pages are fictitious. The UCSF-,
web- and arXiv-sourced pages and the tabfquad table crops are loader-only: Degradis
redistributes none of their pixels.

**2.12 Does the dataset contain data that might be offensive or distressing?**
Not assessed; no content screen was run. The corpus consists of business, government,
scientific and infographic document pages from the public sources above.

**2.13 Does the dataset identify any sub-populations?** No. There are no demographic
or person-level labels of any kind.

**2.14 Is it possible to identify individuals from the dataset?**
Degradis collects no new data about people. Names of individuals may appear where they
appear in the upstream public documents (e.g. report authors or signatories);
**no PII scan of page content has been performed** and none is claimed. One identifier
artifact is disclosed: `image_id` values are the upstream `image_filename` strings, and
some tabfquad identifiers embed a local file-system path prefix from the upstream
compilation. These identifiers are load-bearing (the per-cell seed hashes `image_id`),
so they cannot be renamed without a taxonomy version bump.

The query texts of the real-capture check (2.2) were checked for personal details. Where a query names a real person
or holds an e-mail address or a home address, those words are removed from the public file and rebuilt on the user's
machine from the pinned upstream annotations (53 Real5-OmniDocBench queries and 1 PureDocBench query). Four
Real5-OmniDocBench queries whose details could not be rebuilt exactly are not released.

**2.15 Does the dataset contain data that might be considered sensitive?**
No sensitive categories are added. See 2.11 and 2.14. Data-subject or rights-holder
requests are served through the takedown/opt-out route in 6.8.

*Sources:* `src/docrobust/data/registry.py`; `audit/2026-07-01/AUDIT.md` and the per-repo
card snapshots in `audit/2026-07-01/`; `docs/paper/canonical_numbers.json` (provenance
block); the paper;
`docs/calibration/CALIBRATION_REPORT.md`.

---

## Collection Process (3.1 to 3.9)

**3.1 How was the data associated with each instance acquired?**
The ViDoRe V1 pages, queries and qrels were downloaded from the upstream repositories at
the pinned revisions (`scripts/export_corpus.py`, 2026-07-02), deduplicated by
(`image_filename`, `page`) with bit-identical pixel checksums enforced within every
deduplication group. Queries were not deduplicated: every upstream query row is kept, including
duplicate query texts (docvqa 49, tatdqa 17, infovqa 6 surplus copies), and qrels are per query
row; the ViDoRe leaderboard evaluator merges identical query texts, so Degradis clean scores on
docvqa run below leaderboard values for the same model. Counts were verified twice: against the Hugging Face
datasets-server `/size` and `/statistics` APIs on 2026-07-01 (no value changed) and by
the full export on 2026-07-02 (which resolved the unique-page counts the API could not
observe: tatdqa 1,663 rows → 277 pages; tabfquad 280 rows → 70 pages; the four
syntheticDocQA subsets 1,000 rows → 968 / 977 / 972 / 965 pages). The financial subsets were
downloaded the same way in September 2026; the look-alike pages were generated (3.9). Corrupted pixels are
*generated*, not collected (4.2). Scores were computed by the project's own harness on
rented single-GPU cloud instances.

**3.2 What mechanisms or procedures were used to collect the data?**
Software only: `huggingface_hub`/`datasets` at pinned revisions; the license audit tool
`scripts/license_audit.py` (which snapshots each upstream card and its license tag);
the corpus exporter; the shard builder (`scripts/build_shards.py`); the calibration
runner (`scripts/run_calibration.py`); and the retrieval harness with fp16
score-matrix persistence. Validation: the live-card license audit (10/10 tags match
the registry; no repo gated, private or missing), a 30-sample bit-identical
regeneration check of the Tier-1 build with the `verify` CLI, and merge-time anchor
gating (3,746 anchor cells, max |recorded − recomputed| = 0.0).

**3.3 If the dataset is a sample, what was the sampling strategy?**
The corpus is not a sample (2.3). The calibration panel takes 25 pages per subset from
7 subsets; the mixed-ρ recomposition draws page subsets with a published seed
(SHA-256 of a published label, shared across models).

**3.4 Who was involved in the data collection process and how were they compensated?**
The authors alone, with Claude; no crowd workers, annotators or contractors. The only new human
annotation is the authors' own check of 700 items, one person per item:

- **400 answer-location labels** that InternVL2.5-8B made, 200 each for infovqa and D2. The pass mark
  was Cohen's κ ≥ 0.85: infovqa passes (κ = 0.93), D2 does not (κ = 0.60), so D2's labels are
  indicative only. The model's label was visible for 395 of the 400 items, which can inflate
  agreement. The paper's results do not use these labels: H4 uses the upstream labels of the annual
  reports.
- **300 queries**, 100 from each set:
  - *Look-alike pages:* all correct; no mark was saved for each query.
  - *Real slide families* (built from D2): 92 correct, 7 ambiguous, 1 wrong, after a second look with
    Claude at the 12 first marked ambiguous.
  - *Real captures* (25 at random from each of four groups: value and topic queries of both parts): the
    first check saved only totals (92 correct, 2 ambiguous, 6 wrong). In a second check, Claude Opus 5.5
    read all 100 and the authors decided the 20 doubtful ones; 6 were wrong or unclear and are left out
    of all results. That leaves 718 queries for Real5-OmniDocBench and 620 for PureDocBench, and no
    conclusion changed. The other 1,244 queries were not checked by hand.

No other human data was collected. Upstream annotation
provenance is stated per subset in the 2.2 table (human annotators for docvqa,
infovqa, tatdqa and the base tabfquad queries; LLM-generated, human-filtered queries
for shiftproject and the four syntheticDocQA subsets; GPT-4V-generated queries for
arxivqa and the augmentation half of tabfquad; Pixtral-12B-generated, LLM-filtered queries for the
slides; 94 synthetic among the 309 of the annual reports).

**3.5 Over what timeframe was the data collected?**
Upstream ViDoRe revisions date from 2025-06-20 (an org-wide card update; static since).
Degradis timeline: license audit 2026-07-01; corpus export, Tier-1 build, severity
calibration and taxonomy lock 2026-07-02; evaluation matrix 2026-07 (final merge
2026-07-25; the canonical-number freeze is pinned to the store's newest row timestamp,
2026-07-25 UTC); registered statistics folded in 2026-08-23; hard set and look-alike pages 2026-09;
real-capture check 2026-09 to 2026-12.

**3.6 Were any ethical review processes conducted?**
No. No human-subject data was collected. The pages and queries of the ViDoRe V1 and
financial subsets are inherited from public benchmarks; the look-alike pages and their
queries are generated by Degradis, and so are the queries of the real-capture check; the only
human annotation is the authors' own check of labels and queries described in 3.4.

**3.7 Did you collect the data from individuals directly, or via third parties?**
Via third-party public benchmarks (ViDoRe and REAL-MM-RAG; sources in 2.11). Individuals whose names appear in upstream documents were not notified and
did not consent to Degradis specifically; the opt-out route (6.8) serves data-subject
requests on the same terms as rights-holder requests.

**3.8 Per-subset provenance and license basis**

*Tag vs. rights principle.* Hugging Face license tags on the upstream `vidore/*` repos
cover ILLUIN's compilations (queries, qrels, packaging), not necessarily the underlying
page images. Degradis therefore redistributes only where the rights chain reaches the
pixels, inherits each upstream tag verbatim rather than relicensing, documents the
full chain (original publisher → ViDoRe repo/revision → Degradis corruption-code
version), and demotes any subset whose provenance is ambiguous to loader-only.

- **tatdqa (Tier 1) — the tag-trust note.** This is the one subset whose license tag
  is trusted to reach the page images: the `cc-by-4.0` tag matches the upstream TAT-DQA
  project's own release license, the pages are renders of publicly filed financial
  reports, and both upstream TAT-DQA and ViDoRe redistribute them under that tag —
  Degradis inherits the same terms and precedent. Because corrupted pages are modified
  works, the derivative card must carry the CC-BY-4.0 §3(a)(1)(B) modification
  statement and retain attribution (`modification_notice_required=True` in the
  registry, so release tooling cannot omit it).
- **shiftproject (Tier 1).** `mit` tag on the ViDoRe card, plus The Shift Project's
  own reuse terms: attribution required and no distortion of their content — every
  derivative card and figure must label corrupted pages as synthetic degradations
  applied for robustness research, never as Shift Project originals; report covers may
  embed third-party stock imagery.
- **tabfquad (Tier 2 since 2026-09-25).** `mit` tag, which covers the TabFQuAD/ViDoRe
  compilation; the French table images are crops from unnamed source documents, so their
  per-image rights could not be established — moved from Tier 1 to loader-only on
  2026-09-25 (the ground that put infovqa and syntheticDocQA in Tier 2). Its 2026-07-02
  checksum manifest ships as a loader-tier manifest; its corrupted images are not
  redistributed.
- **syntheticDocQA × 4 (Tier 2).** Demoted from Tier 1 on 2026-07-02 after a copyright
  risk review: the page images are web-crawled topical PDFs (a GPT-3.5-seeded crawler)
  with unknown per-image rights; only the queries are ILLUIN-synthetic. "Synthetic" in
  the name refers to the queries, not the pages.
- **docvqa (Tier 2).** Pages are UCSF Industry Documents Library scans under that
  library's own terms of use; the MIT tag cannot convey rights over them.
- **infovqa (Tier 2).** Infographics "collected from the Internet"; unknown,
  heterogeneous per-image rights. The audit found no opt-out flags or opt-out language
  on the live card.
- **arxivqa (Tier 2).** The `cc-by-sa-4.0` tag conflicts with the rights of the arXiv
  figures (no upstream license filtering); Degradis ships **no** CC-BY-SA shard.
- **rvl_cdip, tobacco3482 (Tier 3).** UCSF Industry Documents Library terms; IDs and
  scores only, never images.

The W1 audit is re-runnable (`python scripts/license_audit.py --out-dir audit/<date>`)
and is the standing demotion gate for any future subset.

**3.9 How were the look-alike pages made?**
The 1,600 pages (`template_collapse_v1_1`) are synthetic and made from scratch; no real document is
copied. Claude was used to create the deterministic generator (`docs/v1_1/ws_c/gen_families.py`,
`ws_c_gen-1.0.0`), including the page layouts, wording (much of it written by the authors) and query
templates. No language or image model runs when pages are made.

| Step | What happens |
|---|---|
| Family | 200 families of eight siblings, 40 for each type: statement, invoice, purchase order, KPI sheet, lab report. Siblings share the layout, two fictitious names, addresses, dates, labels, fonts, colours and chart type. They differ only in their printed values. |
| Values | A number's range is split into eight equal bands, one for each sibling in random order. Totals, tax and running balances are calculated from the values. |
| Uniqueness | Each queried value must occur once on its page and on no sibling, also when only digits are compared. If not, the family's values are drawn again. 118 families passed at the first draw; the most draws was 76. |
| Page | Pillow draws it at 1654×2339 pixels (A4 at 200 dpi) in DejaVu fonts. The footer says that the document is synthetic and that its entities, addresses and figures are fictitious. |
| Queries | Three per page from fixed templates: one value in a table, one on a chart, one in a sentence. Example: "Which Ellsline Capital Bank account statement for Jessane Analytics (Nov 2024) shows a credit of 887.05 on the 'Cash deposit' line?" A second phrasing leaves out the names. The right page is known by construction. |
| Seeds | `default_rng([20260926, f])` for family *f*, `[20260926, 777]` for the names. All settings, versions and font hashes: `production/config.json`. |
| Trial run | 20 families with another seed, not released. After it, the fonts were limited to DejaVu, so that pages rebuild exactly, and chart values got a white background. |
| Checks | `validate.py` finds no error in the 4,800 queries and no difference between siblings outside the values and charts (`production/validation_report.json`). A pixel checksum pins every page. The 100 queries checked by hand were all correct (3.4). |

To rebuild the pages (about two minutes; Pillow 12.3.0, numpy 2.4.6, matplotlib 3.11.0):

```
python docs/v1_1/ws_c/gen_families.py --out <folder> --production
python docs/v1_1/ws_c/validate.py --set <folder> --retrieval none
```

On 24 December 2026 this gave the same 1,600 pages, pixel for pixel, and the same 4,800 queries on a
second machine (Linux). Guessing among siblings scores 1/8. The queries name the value they look for, so
read the scores as evidence from a controlled setting, not as everyday search quality.

*Sources:* `LICENSING.md`; `docs/v1_1/ws_c/`; `src/docrobust/data/registry.py` (module docstring);
`audit/2026-07-01/AUDIT.md` (incl. the 2026-07-02 addendum);
the paper.

---

## Preprocessing, Cleaning and Labeling (4.1 to 4.9)

**4.1 Was any preprocessing/cleaning/labeling done?**
Yes: deduplication (3.1), synthetic corruption, JPEG encoding, severity calibration,
and score-store merging. Upstream labels are not changed. New answer-location labels were
added for infovqa and D2: assigned by the vision-language model InternVL2.5-8B
(`docs/v1_1/labels/frozen/`) and checked by hand on 200 queries per subset (3.4).

**4.2 The corruption pipeline (taxonomy v1.0, LOCKED 2026-07-02)**

| Type | Family | Implementation | Severity parameters s1 → s4 |
|---|---|---|---|
| brightness | photometric | vendored ImageNet-C (fast closed-form reimplementation, parity-tested) | HSV-V shift 0.2, 0.3, 0.4, 0.5 |
| contrast | photometric | vendored ImageNet-C | factor 0.4, 0.3, 0.2, 0.1 |
| rotation | geometric | Degradis (OpenCV), expanded white canvas, resized back | angle ±1.5°, 3.5°, 7.0°, 12.0° |
| perspective | geometric | Degradis (OpenCV), expanded white canvas | corner jitter 0.02, 0.045, 0.08, 0.13 × page size |
| resolution_loss | geometric | Degradis (INTER_AREA down, INTER_LINEAR up) | scale 0.7, 0.5, 0.35, 0.25 |
| jpeg_compression | compression | vendored ImageNet-C | quality 25, 15, 10, 7 |
| pixelate | compression | vendored ImageNet-C | scale 0.6, 0.5, 0.4, 0.25 |
| defocus_blur | blur | vendored ImageNet-C | (radius, alias) (3, 0.1), (4, 0.5), (6, 0.5), (10, 0.5) |
| motion_blur | blur | vendored ImageNet-C (fast cv2 reimplementation, parity-tested) | (radius, σ) (10, 3), (15, 5), (15, 8), (20, 15); direction U(−45°, 45°) |
| ink_bleed | scan-physical | Augraphy `InkBleed` | intensity (0.30–0.45) → (0.80–0.95), kernel 5×5 → 9×9 |
| shadow_lighting | scan-physical | Augraphy `LightingGradient` | min_brightness 96, 64, 32, 0; transparency 0.80 → 0.45 |
| bad_photocopy | scan-physical | Augraphy `BadPhotoCopy` (`noise_type=3` pinned) | sparsity (0.20–0.35) → (0.50–0.80), noise_value (96–144) → (16–64), concentration (0.1–0.2) → (0.5–0.7), iterations 1 → 2–3, size 1–2 → 2–4 |
| dim_scan | compound (separate) | Degradis: V-darkening ∘ Gaussian sensor noise | (−0.2, 0.08), (−0.3, 0.12), (−0.4, 0.18), (−0.5, 0.26) |

Six types use ImageNet-C's published code, three Augraphy's effects and three our own OpenCV routines.
Brightness and motion blur run a faster rewrite that stays within 0.5 and 2 of 255 gray levels of the
original on test pages. Table 2 of the paper shows one setting per type: the radius for the blurs, the
intensity for ink bleed, the transparency for shadow lighting and the sparsity for bad photocopy.

Anti-confound rules: every corruption returns the input's exact (H, W, 3) shape
(hard-asserted), so retriever preprocessing never sees a resolution confound;
geometric warps run inside an expanded *white* canvas (no black wedges); the two
Augraphy types with placement randomness (`bad_photocopy` noise side,
`shadow_lighting` light position/direction) are pinned per page from the clean page's
pixel checksum and are identical at every severity; `bad_photocopy` `noise_type` is
pinned to 3 (Perlin) because type 4 crashes deterministically under the pinned
numba/numpy pair. Weather corruptions (snow/frost/fog/spatter) are excluded as
document-irrelevant. Where an ImageNet-C five-level table is reused, the four Degradis
levels are a per-type subset chosen at the visual-QA gate (e.g. brightness drops level
1; JPEG takes qualities {25, 15, 10, 7}).

**4.3 Seed specification (frozen)**
Per-cell seed = first 8 bytes (big-endian) of
`SHA-256("{dataset}|{image_id}|{corruption}|{severity}")`, a 64-bit integer
(`base.derive_seed`). Before dispatch, `apply_corruption` seeds three RNG surfaces:
a local `numpy.random.default_rng(seed)` (PCG64) passed to the corruption; Python's
global `random`; and the legacy global NumPy MT19937 via `init_by_array` with the two
32-bit words `[u64 & 0xFFFFFFFF, u64 >> 32]` (the full 64 bits — a 32-bit truncation
would yield ≈10 expected seed collisions at grid scale). Augraphy draws from global
state, hence the global seeding. This scheme must never change without a taxonomy
version bump.

**4.4 Checksums and verification**
`pixel_checksum` = SHA-256 over a `"{H}x{W}x{C}:{dtype}"` header plus the raw bytes of
the *decoded* pixel array — never the encoded file — so verification survives JPEG
encoder and platform differences. Manifests additionally record `bytes` and
`file_sha256` for transfer integrity. The `docrobust-verify` CLI (`scripts/verify.py`)
regenerates a manifest (fully or a deterministic `--sample N`) from clean pages and
exits 0 = all rows bit-identical, 1 = checksum or seed mismatch (seed comparison
catches manifest tampering independently of pixel drift), 2 = usage/I/O error
(a missing clean image is a hard failure). The released Tier-1 build passed a
30-sample bit-identical regeneration check. Bit-identity holds within a platform class (same
OpenCV/NumPy build and CPU vector paths): in the v1.0 build, 19 of the 336 (subset,
condition) digests regenerated on both RTX-4090-class and RTX-5090-class hosts differed
(bad_photocopy 16, defocus_blur 2, motion_blur 1), reproduced locally by toggling OpenCV's
optimized code paths at ≤ 1 gray level; the 144 shards of shiftproject, tatdqa and tabfquad
were built once on one machine (a Windows host) and downloaded by the pods. That Windows host
is a third platform class: rebuilding the docvqa loader tier on it reproduced the pods' digests
for 43 of 48 conditions, and `shadow_lighting` (all four levels, a one-ulp difference in its
warped mask) and `defocus_blur` s4 matched neither pod class (`docs/release/b1/B1_DESIGN.md`).
A mismatch confined to bad_photocopy, defocus_blur, motion_blur and shadow_lighting on another
platform is therefore expected and is named as such by `docrobust-verify`. On 64-bit ARM machines
(Apple-chip Macs; measured on GitHub's macOS arm64 runners in December 2026) perspective,
resolution_loss and rotation can also differ, by at most 1 gray level in at most 0.013% of pixel
values, and `docrobust-verify` names them the same way on such machines. The loader-tier manifests of the seven v1.0 loader subsets (5,382 pages × 48 conditions) were built on
one reference platform, a Linux RTX 4090-class pod running the v1.0 pods' pinned stack (run `b1-ref-01`,
2026-09-26): all 336 (subset, condition) digests match the RTX-4090 class of the frozen store (317 shared by
both classes, all 19 split conditions on the 4090 side). The laptop recomputed all 336 digests independently and
regenerated 24 platform-insensitive rows per subset bit-identically with the shipped CLI (`docs/release/b1/results/`).

The two financial subsets and the look-alike pages ship no per-image manifest. Their check is the per-condition digest
in the result rows (`shard.seed_checksum_sha256` in `results/v1_1/results.jsonl`): SHA-256 over one tab-joined line per
page (`image_id`, `seed`, `checksum`, `file_sha256`), in POSIX file-name order (`docrobust.retrieval.corpus.shard_lineage`).
The store holds exactly one digest for each of their 48 conditions. Rebuild the images with `scripts/build_shards.py`,
which writes a local manifest, and compare it with `scripts/verify_condition_digests.py`: exit 0 = every condition in
the manifest matches, 1 = a mismatch or a condition the store does not hold, 2 = usage/I/O error. The digest also covers
the JPEG bytes. Brightness s1 of all three sets, rebuilt on the Windows host on 2026-10-30, matches the digests of the
cloud machines that built them; a mismatch confined to the four types above is a platform difference, and the tool
says so.

**4.5 Encoding**
Shipped derivatives are JPEG quality 85 (pinned from the 85–90 policy band; ImageNet-C
precedent). WEBP was evaluated and rejected (its size advantage inverts on the
noise-dominated types that dominate the byte budget, at 20–80× encode cost). A residual
check that q85 encoding does not shift the noise family's calibration bands remains
open (the calibration table measured pre-encode pixel arrays).

**4.6 Severity calibration**
Severities are *parametric* (never tuned to any evaluated system); the calibration is
descriptive evidence. On the 175-page panel, each (page, type, severity) cell was
measured for grayscale SSIM, MS-SSIM and ΔCER = `jiwer.cer(OCR(clean), OCR(corrupted))`
on whitespace-normalized text from **docTR** (python-doctr 1.0.1 on torch 2.12.1+cu126),
the engine held out of every baseline row. Lock basis: all 13 mean ΔCER ladders are
monotone non-decreasing s1→s4 and every per-type severity trend is positive at
Holm-adjusted p < 0.001 (slopes +0.0012 to +0.2726 per step). Three further OCR engines re-read all 225 calibration pages
(the 175-page panel and the two 25-page financial panels) as a check: Surya 0.17.1,
PaddleOCR 3.8.0 (document unwarping off) and Tesseract 4.1.1 (`--psm 3`; French and English
packs, `fra+eng`, on the two French subsets, English elsewhere; unlike the Tesseract retrieval
pipeline below, which used the English pack only). With a tolerance of 0.005, all three keep the level
order on the ViDoRe V1 panel, except Tesseract at one step (contrast, s3 to s4). On the financial panels
(2,600 rows), docTR's ΔCER never falls for all 12 core types on the slides and for 11 on the annual
reports (brightness dips slightly at s4). Severity indices are
**within-type ordinal, not cross-type cardinal**: at a fixed nominal level the type
means span ≈136–265× in ΔCER, and 31 of 156 ordered type pairs invert the s1/s4
ordering. That covers all 13 types. For the ten that the paper compares, the span is about 20–180× and
15 of 90 pairs invert; it leaves out dim_scan, and rotation and perspective, whose ΔCER also counts words
read out of order. Cross-type comparison goes through the band table (or mCE normalization),
never through equal indices:

| Severity | min ΔCER (type) | median | max ΔCER (type) | max/min |
|---|---|---|---|---|
| s1 | 0.0012 (bad_photocopy) | 0.0096 | 0.2244 (rotation) | ≈180× |
| s2 | 0.0018 (bad_photocopy) | 0.0130 | 0.4635 (rotation) | ≈265× |
| s3 | 0.0029 (bad_photocopy) | 0.0226 | 0.6069 (rotation) | ≈211× |
| s4 | 0.0063 (bad_photocopy) | 0.1056 | 0.8592 (motion_blur) | ≈136× |

*How hard each type of damage makes a page to read.* ΔCER compares what the OCR engine docTR reads on the damaged page
with what it reads on the clean page. It is roughly the share of characters that change: 0 means no change, and close to
1 means that almost nothing is read correctly anymore. The table shows the mildest level (s1) and the strongest (s4) of
every type:

| Type of damage | ViDoRe V1, mildest | ViDoRe V1, strongest | Hard set, mildest | Hard set, strongest |
|---|---:|---:|---:|---:|
| defocus blur | 0.025 | 0.788 | 0.113 | 0.870 |
| motion blur | 0.021 | 0.859 | 0.035 | 0.906 |
| ink bleed | 0.011 | 0.720 | 0.021 | 0.770 |
| pixelate | 0.008 | 0.153 | 0.017 | 0.433 |
| resolution loss | 0.007 | 0.106 | 0.016 | 0.338 |
| rotation | 0.224 | 0.685 | 0.311 | 0.690 |
| contrast | 0.010 | 0.059 | 0.011 | 0.030 |
| perspective | 0.059 | 0.342 | 0.097 | 0.367 |
| brightness | 0.010 | 0.031 | 0.009 | 0.020 |
| shadow lighting | 0.005 | 0.009 | 0.007 | 0.013 |
| bad photocopy | 0.001 | 0.006 | 0.001 | 0.005 |
| JPEG | 0.006 | 0.019 | 0.011 | 0.032 |

- Rotation and perspective look worse here than they are. Their ΔCER also counts words that docTR reads in a different
  order, so it overstates how unreadable the page is.
- Pixelate and resolution loss are higher on the hard set because of the slides (0.69 and 0.54 at the strongest level),
  which are smaller images. The report pages (0.17 and 0.14) stay close to ViDoRe V1.
- Each value is a mean over sample pages: 175 from ViDoRe V1 (25 from each of seven subsets) and 50 from the hard set (25
  report pages and 25 slides).

Known covariate limits: MS-SSIM is uninformative for the geometric family (ΔCER
orders it decisively); the fixed-pixel-parameter policy makes small-glyph crops
(tabfquad) sit ≈1–2 rungs harsher for blur/pixelate/resolution types and weaker for
bad_photocopy; every calibration claim is engine-relative (docTR and Tesseract
read rotation as harsh, while the Surya rows are nearly unaffected at the same 12°
tilt — "rotation is OCR-harsh" is an engine-class fact, not a fact about OCR).

**4.7 Score-store construction**
fp16 score matrices persist before any metric is computed, and every score row carries an
execution stamp (most matrix sidecars were synthesized at merge and carry none); metrics use exact trec_eval `ndcg_cut` semantics, dual-implemented
(numpy-native vs `pytrec_eval-terrier`, max |diff| 1.11×10⁻¹⁶). The final merge
(`scripts/merge_results.py`) hard-errors on conflicting duplicates, anchor-gates every
cell (max diff 0.0), synthesizes truncation-lost rows from matrices, and ships its
report (`results/merged_v2/merge_report.json`). Every neural row was gated on a
clean-score sanity floor (clean nDCG@5 ≥ 0.15) because three model integrations
produced random-level scores while every integrity check passed (a fourth failed loudly at import) — integrity is not
validity.

**4.8 Was the raw data saved in addition to the preprocessed data?**
Clean pages are the upstream data at pinned revisions (not re-shipped).
`calibration_raw.jsonl` (all 9,100 per-page rows) ships alongside the aggregate table.
The fp16 matrices behind every published number ship in the archival deposit; the
frozen store and the canonical numbers file (`docs/paper/canonical_numbers.json`,
built deterministically from the store by `docs/paper/build_canonical.py`) ship in the
code repository.

**4.9 Is the preprocessing software available?**
Yes — the `docrobust` package (MIT): `src/docrobust/corruptions/` (registry, vendored
ImageNet-C functions under their Apache-2.0 header and `NOTICE`, Augraphy wrappers),
`data/` (registry, deterministic loader, shard builder), `calibration/`, `eval/`,
`retrieval/`, plus `configs/taxonomy.yaml`. Pixel-touching dependencies are pinned
exactly (numpy 2.4.6, numba 0.65.1, opencv-python 4.13.0.92, scikit-image 0.26.0,
pillow 12.3.0, augraphy 8.2.6, scipy 1.18.0, datasets 5.0.0, pytrec_eval-terrier
0.5.10); a code↔config test asserts the registry matches the taxonomy file exactly.
OCR baselines: Tesseract 4.1.1 (`-l eng --psm 3`, English pack only — including on the
two French subsets, disclosed as a limitation) and Surya OCR 0.17.1 run in an isolated
environment (its GPL-3.0 code and OpenRAIL-M weights are never vendored).

*Sources:* `configs/taxonomy.yaml`; `docs/calibration/CALIBRATION_REPORT.md` §1–§8;
`pyproject.toml`; `NOTICE`; the paper.

---

## Uses (5.1 to 5.7)

**5.1 Has the dataset been used for any tasks already?**
Yes. The paper evaluates the 15 systems in 2.2, adds three newer visual models on part of the data, and
reports six hypotheses: H1 (multi- vs single-vector at matched backbone) on ViDoRe V1; H2 (OCR pipelines vs visual retrievers on matched cells), which is
observed and not tested; and H3–H6 on the financial and look-alike pages. The scripts and result files
use an earlier numbering:

| Paper | H1 | H2 | H3 | H4 | H5 | H6 |
|---|---|---|---|---|---|---|
| Scripts and result files | H1 | H2 | H4 (`DH1`) | H5 (`DH2`) | H6 (`C1`) | H7 (`C2`) |

Their H3 is one more test, which the paper does not report: damage to the answering page costs more than
damage to the other pages (a difference of −2.569 nDCG@5 points, Holm p = 0.0004), computed from the
persisted matrices at zero GPU cost.

A controlled
template-collapse pilot (20 synthetic template families × 8 siblings, 160 pages;
`docs/paper/template_collapse_pilot.json`) accompanies the release but is never pooled
into any core aggregate.

**5.2 Is there a repository that links to papers or systems that use the dataset?**
No. Citation metadata (`CITATION.cff`) ships with the
code repository.

**5.3 What other tasks could the dataset be used for?**
**Which set to use.** For comparing retrievers, use the **hard set**; it sets the main ranking of the
leaderboard, by mean nDCG@5 under seven heavy conditions: s4 of the seven types whose ΔCER there is above 0.1
(defocus blur, motion blur, ink bleed, rotation, perspective, pixelate and resolution loss).

| Set | Use it to | Clean nDCG@5 of the 15 visual systems |
|---|---|---|
| **Hard set** (main): 2,942 pages of annual reports (six FY2024 10-K filings) and 2,280 earnings slides (65 quarterly decks), equal weight | compare new retrievers; there is still room to improve | 0.43–0.72 on the reports, 0.57–0.94 on the slides |
| ViDoRe V1: ten subsets, 6,729 pages | compare with published results; current retrievers find most of its pages easy | 0.79–0.92 (13 systems) |
| Look-alike pages: 1,600 | test whether a retriever reads printed values (3.9) | within-family accuracy 0.125–0.994, chance 0.125 |

On the hard set, the strongest defocus blur leaves the ten full-grid systems 10% of their nDCG@5
(R = 0.097), against 55% on ViDoRe V1 (R = 0.554).

Without any GPU: per-type severity ladders on identical pages; band-calibrated
cross-type comparison; gold/background/full/mixed-ρ recomposition from the
shipped matrices; engine-isolated OCR contrasts at matched cells; held-out-CER
legibility and fragility-covariate regressions on the calibration table; recomputing
any league table bit-exactly from the frozen store. With a GPU: scoring a new
retriever on any condition through the harness (wrapper stub + clean-sanity gate), and
the experiments planned in 7.7.

**5.4 Is there anything about the composition or collection that might impact future uses?**
- Severities are ordinal within a type; never treat equal indices as equal difficulty
  across types (use the band table or mCE normalization).
- Corruptions are single-page, synthetic, parametric and non-adversarial; real
  pipelines compose degradations. A check on two public real-capture datasets
  (Real5-OmniDocBench and PureDocBench; English, Latin script) found that real
  captures follow the same trend as the synthetic pages, but it does not cover every kind of
  real damage: the losses it measures are small on average (1–4%), and Real5-OmniDocBench's makers retook
  captures that were unreadable. Its queries, labels and scores are in `realcapture/` (2.2).
- The predicted losses do not depend on which queries are used: no gap between observed and predicted R moves by more
  than 0.007 on Real5-OmniDocBench (0.005 without the BM25 test, as in the paper).
- *Does the leaderboard's order hold on real pages?* Largely. The leaderboard ranks by nDCG@5 under heavy synthetic
  damage. We compared this order with the order by nDCG@5 on real damaged pages (Spearman's rank correlation: 1 means
  the same order, 0 means no relation; the intervals redraw the pages):

  | Real pages | Systems | Leaderboard's order | Order by clean ViDoRe V1 scores, 12 systems |
  |---|---:|---:|---:|
  | Real5-OmniDocBench | 12 | 0.88 [0.87, 0.92] | 0.92 |
  | PureDocBench | 12 | 0.95 [0.73, 0.97] | 0.87 |
  | Our photographs, light blur | 15 | 0.67 [0.43, 0.84] | 0.87 |
  | Our photographs, medium blur | 15 | 0.85 [0.60, 0.88] | 0.88 |
  | Our photographs, strong blur | 15 | 0.74 [0.52, 0.84] | 0.72 |

  Clean scores order the systems about as well or better. So these pages confirm the leaderboard's order, but do not show
  that damaged pages rank systems better than clean ones.
- *The order by R is less stable*, because most systems lose little on real scans and photographs: the first eight of the
  12 systems lie within 0.008 of each other in mean R. The rank agreement of R between synthetic and real damage is 0.88
  [0.61, 0.95] with our 718 queries, 0.72 [0.49, 0.86] with the 119 that only the BM25 test removed added back, 0.37
  [0.24, 0.79] on the 371 that repeat at most three words in a row from their page, and 0.44 [0.19, 0.86] on PureDocBench.
- The corpus skews English (8/10 ViDoRe V1 subsets), the hard set is financial only, chosen for its many tables and charts, and the evaluated retrievers concentrate on
  Qwen-VL backbones; the calibration engine and the Tesseract pack are script-biased
  (English; Latin script) and the panel covers 7/10 subsets. Mitigations used in the
  paper: per-subset bands, macro-averaging, matched-backbone contrasts.
- tatdqa is ≈42% of queries; pooled (micro) averages would be tatdqa-dominated.
- Small-glyph pages transfer differently under fixed-pixel kernels (4.6).
- retr-mCE is a secondary, descriptive metric under a stability floor; ΔnDCG@5 and R
  with bootstrap CIs are the headline quantities.
- The 193-cell duplicate drift bounds the store's own reproducibility noise
  (max 8.2×10⁻³ nDCG@5).

**5.5 Are there tasks for which the dataset should not be used?**
- Presenting corrupted pages as authentic documents, or as originals of The Shift
  Project or any upstream publisher (Shift Project reuse terms; CC-BY modification
  notice). Corrupted pages must be labeled as synthetic degradations.
- Redistributing loader-tier page images, or any corrupted derivative of them, under
  the ViDoRe tag: the tag does not convey those rights. Loader-tier pixels regenerate
  locally for evaluation only.
- Using arxivqa-derived images as a "CC-BY-SA shard".
- Reporting `dim_scan` inside the 12-type core aggregates.

**5.6 Which details stand behind the paper's findings?**
The paper gives the main numbers. These are the details it leaves out. Its hypothesis tests are H1 and H3 to
H6; everything else it reports is exploratory, with Benjamini–Hochberg correction.

| Section of the paper | Details |
|---|---|
| 3, Calibration | With docTR's page-straightening setting, rotation adds a ΔCER of only 0.03–0.04 at s1–s3. Pixelate at s4 adds 0.17 on the annual reports, against 0.69 on the slides and 0.15 on ViDoRe V1. |
| 4, Qwen3-VL-Embedding | It runs with the default instruction of its checkpoint, "Represent the user's input."; its model page recommends an instruction written for the task. Clean nDCG@5 on ViDoRe V1 is 0.786, and its authors report 84.4 in their paper without naming the measure. We later ran it with a search instruction, "Find a screenshot that is relevant to the user's question.", on part of the data. Clean nDCG@5 rises by 4 to 8 points on the four subsets tested. On the hard set, nDCG@5 under the seven heavy conditions is 0.454 instead of 0.365 and R is 0.692 instead of 0.619; look-alike accuracy is 0.135 instead of 0.145. These later scores enter no average and no test. Without this system no hypothesis changes its verdict, and the mean loss under the seven heavy conditions is 40% instead of 39% on the hard set and 13% instead of 12% on ViDoRe V1. |
| 4, same backbone, different page size | Each model reads a page at its own default size limit: ColQwen2 up to 0.6 megapixels, GME 1.0 and DSE 2.0. So ColQwen2's lead on the look-alike pages (0.40, against 0.128 for GME and 0.125 for DSE) does not come from a larger image. The two jina-v4 readouts use the same image. |
| 4, clean scores and R | The damaged pages are saved as JPEG, and saving a page as JPEG can change a score even without damage. So the clean pages of the hard set and the look-alike pages were scored twice: as the original and saved as JPEG. The clean scores use the original. R uses the JPEG version, so it shows the effect of the damage alone. For 12 of the 15 visual systems, the two clean scores differ by about 3% at most. Three systems score higher with JPEG on the hard set: ColQwen2 (0.61 instead of 0.53), DSE (0.63 instead of 0.59) and Qwen3-VL-Embedding (0.60 instead of 0.58). To see how much a system loses, use R. Do not subtract its damaged score from its clean score. |
| 4, ColPali and ColQwen | ColPali, ColQwen2 and ColQwen2.5 ran with colpali-engine 0.3.17, which no longer adds the prefix "Query: " that these models were trained with. Their clean nDCG@5 on ViDoRe V1 lies within one point of the published values. We did not test the effect of the prefix on damaged pages. |
| 5.1, loss and OCR error | r = 0.574 covers 4,800 results on ViDoRe V1. All ten subsets use the same ΔCER: the mean over the 175 sample pages. r = 0.776 covers 960 results on the hard set, where each half uses the ΔCER of its own 25 sample pages. Pixel change (1 − SSIM) follows ΔCER too. With ΔCER held fixed, the partial correlation of pixel change with loss is −0.249 on ViDoRe V1 (−0.06 without rotation and perspective, which change the pixels most but cost little) and −0.381 on the hard set. With pixel change held fixed, that of ΔCER is 0.572 on ViDoRe V1. The data files correlate with R, the share of quality kept, instead of the loss, so the signs of r are reversed there. |
| 5.1, stability | r lies between 0.423 (without blur) and 0.703 (without the geometric types) when one damage family is left out on ViDoRe V1. Without rotation and perspective, pixel change reaches 0.503, still less than ΔCER (0.703). With each of the 48 conditions as one cluster, the 95% interval is [0.15, 1.00] on ViDoRe V1 and stays above 0.46 on the hard set. |
| 5.2, H3 | ΔCER at s4 on the annual reports and on ViDoRe V1: defocus blur 0.797 and 0.788, motion blur 0.815 and 0.859, ink bleed 0.644 and 0.720. Defocus blur at s4 costs 96.4% on the slides. The difference in R is −0.457. H3 tests defocus blur only; motion blur and ink bleed are exploratory. |
| 5.2, H4 | The differences in R are −0.163 [−0.225, −0.102] at defocus s3 and −0.140 [−0.215, −0.064] at motion blur s4. The table group has a table label and no chart label (157 queries), the text group only a text label (132); the 20 queries with a chart label are in neither. When a query counts under every label it has (173 and 291), the differences are −0.070 and −0.066. |
| 5.3, H5 | Under defocus blur at s4, the eight multi-vector systems of the study reach a within-family accuracy of 0.13–0.24, and the newer EVIE-8B 0.30. BM25 over Surya's text reaches 0.16. |
| 5.3, H6 | 4 of the 8 multi-vector systems go in the predicted direction. |
| 5.3, when one vector is enough | The accuracy on the look-alike pages and on the real slides ranks the systems only partly alike: Spearman 0.56 [0.13, 0.75] for the 12 visual systems and 0.13 [−0.16, 0.24] for all 15 systems, without the one query that our hand check found wrong (3.4). |
| Table 3, close ranks | The ranking comes from 1,361 queries. With other queries, a system's nDCG@5 under heavy damage could easily be about 0.016 higher or lower (95% bootstrap interval). The first six visual systems are far enough apart to keep their order. Within these groups the order could change, so read them as ties: DSE, jina-v4 multi and ColQwen2; ColQwen2.5 and Qwen3-VL-Embedding; Qwen3-VL-Embedding and GME; ColPali and ColModernVBERT. |
| Table 3, three newer models | EVIE-8B, Nemotron 3.5 and OpenEmbed-9B (2.2), in this order. Each first matched its published nDCG@10 on the clean annual reports (0.737 against 0.737, 0.662 against 0.661, and 0.643 against 0.642). nDCG@5 on the hard set is 0.830, 0.763 and 0.699 on clean pages and 0.615, 0.433 and 0.510 under the seven heavy conditions (R 0.748, 0.577 and 0.740). Look-alike accuracy at the default page size is 0.965, 0.232 and 0.143. An earlier run gave Nemotron 0.263 [0.246, 0.280] with pages at 1,540 pixels and 0.234 [0.218, 0.251] at its default of 1,120, and OpenEmbed 0.144 [0.139, 0.148]. |
| 5.4, H2 | Tesseract→BM25 loses 11.3 points without the two French subsets, which it read with its English pack. The swap of the engine compares the 49 (subset, condition) pairs that both engines ran, 48 of them in English. On arxivqa, BM25 starts near the floor. We did not rerun the engines of the two earlier studies, and other differences between the studies are uncontrolled. |
| 5.5, real captures | In each condition, 98.1–99.2% of the captures fall at or below the band table's highest mean ΔCER (0.859, motion blur at s4). Photographs of photocopies on PureDocBench lose 3%, against 13% expected, but on only 49 pages. With queries copied word for word from the page text, warped pages and uneven light on Real5-OmniDocBench also miss the tolerance of 5 points. Nemotron 3.5 builds on a Mistral model, like one of the two query writers; it was not run on these captures. For skewed photographs, the gap is 6.1 points with the calibrated ΔCER as the guide and 1.9 points with each page's own synthetic damage of the closest type, mostly rotation. The expected losses of Table 4 and the losses by share of lost words are in `docs/real_captures/`. |
| 5.5, real blur | See 5.7. |
| 7, Limitations: beyond finance | The hard set is financial only. We therefore also ran the seven heavy conditions on the HR set of ViDoRe V3 (14 EU labour reports, 1,110 pages, 318 English queries, CC BY 4.0) with four systems. They lose 17.1% [15.3, 19.0] of their clean nDCG@5 on average, against 31.1% on the annual reports and 13.8% on ViDoRe V1. By system: ColModernVBERT 29.6%, ColQwen2.5 18.2%, Tomoro-ColQwen3-8B 11.1%, DSE 9.6%. The clean pages are about as hard as the annual reports (mean nDCG@5 0.556 against 0.568), and the damage makes them about as hard to read (mean ΔCER 0.51 against 0.54, 25 pages each). We did not test why the loss is smaller. We used ViDoRe's queries and labels without checking them by hand. The HR set is not part of Degradis and enters no average and no hypothesis test. |

*Sources:* the paper;
`docs/calibration/CALIBRATION_REPORT.md` §4, §6; `LICENSING.md`.

**5.7 How was the real blur test done?**
The real captures have no blur, so the authors ran a small test of their own. They printed 20 English pages of `tatdqa`
(120 queries) and photographed each with one phone, a Google Pixel 9 Pro XL: once sharp and three times out of focus
(light, medium, strong). Each photograph was straightened, set to the size of its clean page and put in its place among
the 277 pages of the subset. The real loss is the drop of nDCG@5 from the sharp photograph to the blurred one.

*How the blur levels were set.* Two authors worked separately, one round each. Beside each of the 60 blurred photographs,
they moved a slider that adds our synthetic focus blur to the clean page, in steps of half a pixel and from scattered
starting points, until both showed equal damage. They could see which strength a photograph had. The second author knew
neither the settings nor the result of the first, and no setting was changed after a score was seen. The synthetic loss is
measured on pages blurred at the mean of the two settings.

| All 15 visual systems | Light | Medium | Strong |
|---|---:|---:|---:|
| Blur radius in pixels: author 1 / author 2 / mean | 3.2 / 3.4 / 3.3 | 4.3 / 4.5 / 4.4 | 7.4 / 8.3 / 7.8 |
| Reading error of the photographs (ΔCER) | 0.028 | 0.222 | 0.772 |
| **Real loss**, % | 2.4 [0.8, 4.3] | 8.6 [5.0, 12.5] | 52.8 [40.5, 65.7] |
| **Synthetic loss** at the mean setting, % | 0.9 [−1.3, 2.9] | 6.1 [2.7, 10.0] | 50.5 [38.3, 63.6] |
| Synthetic loss at the setting of author 1 / author 2, % | 0.4 / 1.7 | 5.2 / 8.0 | 41.3 / 59.1 |
| Real minus synthetic, points | 1.6 [0.2, 3.4] | 2.4 [−0.5, 5.5] | 2.4 [−9.0, 13.9] |
| Average miss for a single system, points | 2.7 | 5.7 | 13.1 |
| Ten full-grid systems: real / synthetic loss, % | 3.5 / 2.6 | 11.1 / 9.9 | 57.1 / 55.4 |
| Planned test: synthetic loss at the radius read with a ruler, % | 1.9 | 22.4 | 74.6 |

*The planned test.* Two rules were fixed before any photograph was searched. The trend holds: more blur costs more, and the
step from medium to strong is the largest. The second rule, a synthetic loss within 10 points of the real one at the radius
read with a printed ruler, is missed at medium and strong blur. At that radius, our pages are harder to read than the
photographs (docTR error 0.64 against 0.24 at medium blur). Matching by eye was added after these results were known, and
averaging all 15 systems instead of ten was decided after the scores were seen.

*Limits.* The test covers 20 English pages and one phone. At strong blur, the two authors lie on either side of the
photographs. Real blur varies a little across a page, and ours is the same everywhere.

*Sources:* `docs/real_blur/settings.csv` (radius for each photograph) and `docs/real_blur/losses.csv` (loss of each system,
as a share of its nDCG@5); `docs/real_blur/ndcg.csv` (nDCG@5 of each system on the 120 queries).

---

## Distribution (6.1 to 6.8)

**6.1 Will the dataset be distributed to third parties?**
Yes. Release v1.0.0 is public: the dataset on Hugging Face, the code on GitHub and the
frozen deposit on Zenodo (links at the top of this datasheet). No loader-tier image is
ever redistributed.

**6.2 How will the dataset be distributed?**
- **Dataset repository** (Hugging Face; `utkarsh-lal/degradis`): the clean look-alike
  pages with their queries and the Tier-1 corrupted shards, in one repo with per-subset configs, per-subset `manifest.jsonl`, and a
  multi-license card (`license: [mit, cc-by-4.0]`) carrying, per subset, the provenance
  chain, inherited tag, intended use ("research benchmark for evaluation"), the
  modified-derivative statement (CC-BY-4.0 §3(a)(1)(B) notice for tatdqa; Shift Project
  attribution and synthetic-degradation disclaimer for shiftproject), and the
  LLM-generated-query disclosure where applicable (2.2).
- **Code repository** (<https://github.com/utkarsh-lal/degradis>): loader, corruption code, harness,
  `configs/taxonomy.yaml`, calibration table + raw rows, band table as data, frozen
  store `results/merged_v2/results.jsonl` + merge report, canonical numbers, template-
  collapse pilot, environment lockfiles, `verify` CLI, this datasheet.
- **Archival deposit with DOI** (Zenodo, [`10.5281/zenodo.24406003`](https://doi.org/10.5281/zenodo.24406003)): the frozen store, the fp16
  score matrices, the manifests and a code snapshot. Where the archive also holds a copy
  of the Tier-1 shards, its record lists them.
- **Real-capture check** (code repository, `realcapture/`): queries, relevance labels, identifiers, pixel checksums,
  preparation records and scores as text files, and the tool that downloads the captures and runs the check. No page
  image and no capture is included.

Shipped file layout: `<subset>/<corruption>/s<severity>/<image_id>.jpg` plus
`<subset>/manifest.jsonl`.

**6.3 When will the dataset be distributed?**
It is distributed now: release v1.0.0 is public, and the paper links to it.

**6.4 Under what license and terms of use?**

| Tier | Subsets | What ships | Terms |
|---|---|---|---|
| 1 — redistributable | tatdqa | corrupted images + manifest | CC-BY-4.0 with the §3(a)(1)(B) modification notice and attribution retained |
| 1 — redistributable | shiftproject | corrupted images + manifest | MIT tag (ViDoRe card) **plus** The Shift Project's reuse terms: attribution; corrupted pages labeled as synthetic degradations for robustness research, never as originals |
| 1 — redistributable (generated) | template_collapse_v1_1 (the look-alike pages: 1,600 pages in 200 families of eight; 4,800 queries, each in two phrasings) | the generated pages and their queries; generator `docs/v1_1/ws_c/gen_families.py` (`ws_c_gen-1.0.0`, master seed 20260926) and its pixel-checksum pin; corrupted versions regenerate with the loader | CC-BY-4.0 (Degradis-authored: fictitious entities and figures, footer disclaimer, no third-party content; rendered in the DejaVu fonts shipped with matplotlib, no font file redistributed) |
| 2 — loader-only (since 2026-09-25) | tabfquad | transform + its 2026-07-02 checksum manifest (seeds, pixel checksums); pixels regenerate locally from upstream | MIT tag covers the compilation only; the table crops come from unnamed source documents whose per-image rights could not be established |
| 2 — loader-only | 4 × syntheticDocQA, docvqa, infovqa, arxivqa | transform only (code, seeds, pinned revisions); pixels regenerate locally from upstream | Page images remain under their upstream terms (web publishers; UCSF Industry Documents Library; arXiv authors); the Degradis code is MIT |
| 2 — loader-only (v1.1) | vidore_v3_finance_en, realmmrag_finslides | transform only (code, seeds, pinned revisions); no page image is redistributed (the text of 228 FinSlides queries and their answers ships with the real slide families, under CDLA-Permissive-2.0; `NOTICE`) | `cc-by-4.0` on ILLUIN's queries, qrels and labels (the pages are publicly available SEC filings, whose licensing the upstream card says is inherited from their publishers); `cdla-permissive-2.0` (IBM earnings decks) |
| 3 — eval-only | rvl_cdip, tobacco3482 | IDs + scores only, never images | UCSF Industry Documents Library terms |
| Real-capture check | Real5-OmniDocBench part (`realcapture/c1/`) | queries, labels, identifiers, checksums, scores; no image | OmniDocBench's terms: research use only, not for commercial use; also subject to the terms of the original documents |
| Real-capture check | PureDocBench part (`realcapture/c2/`) | queries, labels, identifiers, checksums, scores; no image | CC-BY-4.0 with attribution and a change notice |
| Code | `docrobust` package | source | MIT (`LICENSE`); vendored `imagecorruptions`/ImageNet-C functions Apache-2.0 with attribution in `NOTICE` |
| Data artifacts | calibration table/raw rows, band table, frozen store, matrices, canonical numbers | files | CC-BY-4.0 (attribution: cite the Degradis paper or dataset); distributed with the code repository and the DOI deposit |

Qualitative figures in the paper and README use only look-alike pages and shiftproject pages (with
attribution and the synthetic-degradation disclaimer); no tabfquad crop (loader-only
since 2026-09-25), UCSF, arXiv-figure or web-crawled page appears as a figure in any
released artifact.

**6.5 Have any third parties imposed IP-based or other restrictions?**
The Shift Project's reuse terms and the CC-BY-4.0 modification notice above; upstream
terms on the loader-only and eval-only sources (which is why those pixels are never
redistributed). Model licenses constrain what the *evaluated systems'* derivatives
may be (no fine-tuning or derivative release from NC-, Gemma- or Qwen-Research-termed
models; score publication is permitted for every evaluated system); they do not
restrict use of the dataset.

**6.6 Do any export controls or other regulatory restrictions apply?** None known.

**6.7 Gating.** None. Every part of the release opens without a login.

**6.8 Takedown / opt-out policy** (`LICENSING.md` §6; contact utkarsh.lal.official1@gmail.com)
A request can cover any released item: page images, text rows, queries, answers or
identifiers. If an upstream rights holder or a data subject requests removal of such an
item, it is taken down **promptly on receipt of the request (target: days)** on every host
that serves it, ahead of any re-release:

- Hugging Face dataset repository: the affected files are deleted (or rewritten without
  the item) and the history is squashed again, so older revisions stop serving them.
- Code repository: the item is removed in a new commit, the history is rewritten so older
  commits no longer hold it, and the code host is asked to purge its cached copies.
- Archive: the files of a published Zenodo record cannot be changed. So where an archive
  holds a copy, the takedown there is a new version without the item, plus a request to
  Zenodo to restrict the old version.

Copies that others downloaded or forked before the takedown are outside the maintainers'
control. Then, within ~30 days: (a) a versioned re-release records the removal (version
bump, changelog entry); (b) affected aggregate scores are re-reported from the cached
score matrices (which contain scores, not pixels); (c) superseded numbers are
marked rather than silently mutated. Upstream opt-outs are honored on the same terms.

*Sources:* `LICENSING.md`; `LICENSE`; `NOTICE`; the paper.

---

## Maintenance (7.1 to 7.8)

**7.1 Who supports/hosts/maintains the dataset?**
The authors; contact Utkarsh Lal (utkarsh.lal.official1@gmail.com). Hosting: Hugging Face (dataset
repository), the code host, and a DOI-minting archive for the frozen deposit.

**7.2 Is there an erratum?**
Errata are recorded in the changelog of the versioned release that corrects them.
Superseded numbers are marked, never silently mutated; every published score carries
the version tuple (upstream HF revision, corruption-code version, taxonomy version)
that identifies the release it belongs to.

**7.3 Will the dataset be updated? How, and how will consumers be told?**
Releases are semantically versioned with changelogs (repository tags/revisions and
DOI versions). The documented bump rules:

- Any change to the taxonomy — type names, family assignments, any severity parameter
  — or to the seed-derivation scheme requires a **taxonomy version bump**
  (`configs/taxonomy.yaml`, currently v1.0), because every seed and therefore every
  corrupted pixel would change.
- A takedown re-release **bumps the dataset version** with a changelog entry (6.8).
- Additions follow the addition policy: a new subset is a registry entry with its own
  tier analysis, pinned revision and license audit; a new corruption type is a taxonomy
  entry with calibration rows, never a modification of an existing condition; a new
  system is a harness wrapper run through the same provenance stamps and clean-score
  gate. Each ships as a version bump.

Semver mapping for the public line (v1.0.0 is the first public release): **MAJOR** — any change that alters existing corrupted pixels
or their identity (taxonomy/severity/seed-scheme/encode-policy change, upstream re-pin,
identifier change), or a new generation of the benchmark such as version 2, which leaves
the pages and scores of version 1 as they are (7.7); **MINOR** — additive changes that leave every existing cell
byte-identical (new subsets, conditions, systems, analyses) and
takedown re-releases (composition changes, aggregates re-reported); **PATCH** —
documentation, card, metadata and tooling fixes with no pixel or score change. Note
that the Python package carries its own version (`docrobust 0.1.0` today), distinct
from the dataset version.

**7.4 Are there limits on data retention?**
None imposed by Degradis. Removal requests are served through 6.8.

**7.5 Will older versions continue to be supported/hosted/maintained?**
Older versions remain addressable as repository revisions/tags and as DOI-versioned
deposits so that published numbers stay reproducible, except where a takedown (6.8)
removes an item: the history squash on Hugging Face replaces the older revisions, and
Zenodo is asked to restrict an older record that holds the item. Support (issue triage,
re-verification) targets the latest version.

**7.6 Is there a mechanism for others to extend/augment/build on the dataset?**
Yes, via the addition policy in 7.3 and the code repository's contribution flow: new
retrievers through the harness wrapper stub; new subsets and corruption types through
registry/taxonomy entries with a version bump. Contributions are validated with the same instruments the release
used (code↔config taxonomy test, `verify` CLI, anchor-gated merge, clean-score gate).

**7.7 What is planned?**
Version 2 will add new parts beside the existing ones. The pages and scores of version 1 stay unchanged.

1. **Combined damage.** It starts with `dim_scan`, whose pages can already be made; its retrieval evaluation has not
   been run.
2. **Real photographs with blur.** Neither real-capture set has a blur condition; a first test on 20 pages is in 5.7.
3. **Hard pages outside finance.**
4. **More languages.**

Also scoped, but not run: **corruption-augmented LoRA recovery**, that is, fine-tuning on damaged views of a training
pool against a clean-tuning control. It is scored on seen and held-out damage families and on pages from inside and
outside the corpus, with adapters on permissively licensed bases only.

Done since v1.0: the look-alike pages for all 15 systems, with OCR pipelines and three places for the value (table
cell, figure, body text), reported in Section 5.3 of the paper with the tests H5 and H6. The pilot covered one layout
genre and one single- and one multi-vector model.

**7.8 Bus factor and the survivable core**
The authors maintain the release. It is designed so that nothing essential depends on their
continued action. The *survivable core* is the set of artifacts from
which everything else regenerates without the maintainers: the DOI-archived
frozen store and fp16 score matrices (every published number recomputes bit-exactly
from them); the per-cell manifests (seed + decoded-pixel checksum) and, for the financial
and look-alike pages, the per-condition digests in the result rows; the calibration
raw rows and table; the deterministic transform — corruption code with pinned
numerical stack, the frozen seed scheme, and the pinned upstream revisions — which
regenerates every Tier-1 and loader-tier pixel and lets anyone verify it with the
`verify` CLI; and the taxonomy configuration whose code↔config test detects drift. The
one external dependency is upstream availability of the pinned repositories (2.10) for
the loader tier; it is detectable through the pinned SHAs, and the Tier-1 images,
manifests, matrices and store do not depend on it. Anyone holding the deposit can
re-verify, re-score and extend the benchmark; a successor maintainer inherits a
complete, checkable record rather than a running service.

*Sources:* `LICENSING.md`; `configs/taxonomy.yaml`; the paper; `pyproject.toml`.

---

## Appendix — traceability index

| Datasheet claim | Repository authority |
|---|---|
| Subset keys, tiers, tags, pinned SHAs, page/query counts | `src/docrobust/data/registry.py` |
| Tier principles, takedown/opt-out policy, figure rule | `LICENSING.md` |
| How the look-alike pages are made (3.9) | `docs/v1_1/ws_c/gen_families.py`, `production/config.json`, `production/validation_report.json` |
| Per-subset card language, LLM-generated-query provenance, audit verdicts | `audit/2026-07-01/AUDIT.md` + `audit/2026-07-01/*.card.md` |
| Taxonomy, parameters, seed scheme, checksums, encode policy | `configs/taxonomy.yaml`; `src/docrobust/corruptions/` |
| Calibration protocol, ladders, band table, lock | `docs/calibration/CALIBRATION_REPORT.md`; `docs/calibration/calibration_table.csv` |
| v1.0 Tier-1 build (2026-07-02: 64,656 images, 23.1 GB, verify PASS; 61,296 redistributed since 2026-09-25) and manifest schema | `src/docrobust/data/build.py`; the manifests in the dataset repository |
| Frozen store, system roster, merge facts | `docs/paper/canonical_numbers.json` (provenance); `results/merged_v2/merge_report.json` |
| Environment pins, test/verify protocol, defect history | `docs/ENVIRONMENTS.md`; `docs/RESULTS_PROVENANCE.md`; `pyproject.toml` |
| Language split, compute, limitations, maintenance | the paper |
| Plans for version 2 | the paper; `README.md` |
