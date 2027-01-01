# Contributing to Degradis

Contributions are welcome in three forms:

- **adding a model to the leaderboard** (this guide);
- **reporting a problem**: open an issue (there is a form for leaderboard questions);
- **adding a corruption type or a subset**: see "Adding a corruption type" and "Adding a subset or another
  script" in the [README](README.md).

## Adding a model to the leaderboard

You run your model on your own computer. Two commands do the rest.

**Set up once**

```
git clone https://github.com/utkarsh-lal/degradis
cd degradis
python -m pip install -e .
python -m pip install "mteb[image]"
```

**Run your model**

```
degradis run --model org/my-model --try
degradis run --model org/my-model
```

The first line tries a few pages, to see whether the model works. If your model needs more packages, the command says
which. The second line runs the hard set: the clean pages and the seven heavy conditions, 46,998 page images in all.
This is what the main ranking needs. The command downloads the clean pages, makes the damaged pages, and deletes them
after use. If it stops, run the same line again: it continues where it stopped.

**Send the result**

```
degradis submit --model org/my-model
```

The command asks a few questions about the model, checks the entry, and shows you the row. After you say yes, it opens a
pull request with GitHub's `gh` tool, or the form in your browser.

**More than the hard set**

| You want | Add |
|---|---|
| ViDoRe V1, the look-alike pages, or the real scans and photos | `--parts hard vidore`, `--parts hard lookalike`, `--parts hard real` |
| Everything | `--parts all` |
| Levels 2 and 4 of all 12 damage types, or all 48 conditions | `--level reduced`, `--level full` |
| Only some page sets or conditions, for your own use | `--subsets docvqa`, `--conditions motion_blur:4` |
| To see first how much there is to do | `--plan` |

You can add parts later: results that are finished are kept. The leaderboard needs the hard set; the other parts are
optional.

**How your model is loaded.** The command takes the first loader that knows your model: ours, MTEB's, or Sentence
Transformers. If none fits, copy `examples/quickstart_retriever.py`, put your model in it, and add `--file my_model.py`.
That file becomes public with your entry.

---

The leaderboard, <https://utkarsh-lal.github.io/degradis/>, is built from the folders in
`leaderboard/submissions/`. You add one folder through a pull request. You run the benchmark on your own
hardware; what you submit is your model's result rows (a few hundred lines of JSON) and a short description.

### What you need

- The harness, installed from the lockfile (README, Quickstart step 1).
- Your retriever wrapped in the harness's `Retriever` interface, with a `MODEL_SPECS` entry (README, "Adding a
  retriever"; the template is `examples/quickstart_retriever.py`).
- A GPU, for most models. The hard set, which is required, means encoding about 47,000 page images (5,222 pages, clean
  and in eight versions). That is 2.5 to 6 hours on one L40S for the three 8B models we ran.
- Disk space for the damaged pages. The shard builder will not start with less than 40 GB free (`--min-free-gb` lowers this for small
  builds; one condition of one subset is at most about 2 GB).

### Steps

1. **Build the pages of the hard set.** It holds annual reports (D1, `vidore_v3_finance_en`) and earnings slides (D2,
   `realmmrag_finslides`). Their images may not be redistributed, so you rebuild them from the original pages. The
   seeds are fixed, so you get the same pixels as the paper. Export the clean pages once, then build the seven heavy
   conditions (level 4 of the types that make text hardest to read) for both subsets:

   ```bash
   HARD="vidore_v3_finance_en realmmrag_finslides"
   HEAVY="defocus_blur motion_blur ink_bleed rotation perspective pixelate resolution_loss"
   python scripts/export_corpus.py --subsets $HARD --out-root data_cache/corpora
   for s in $HARD; do
     python scripts/build_shards.py --pages-dir data_cache/corpora/$s --subset $s \
         --out-dir data_cache/shards_local --jpeg-quality 85 --corruptions $HEAVY --severities 4
     python scripts/build_shards.py --pages-dir data_cache/corpora/$s --subset $s \
         --out-dir data_cache/shards_clean_jpeg --jpeg-quality 85 --corruptions clean_jpeg --severities 1
   done
   ```

   Pass `--jpeg-quality 85`: the builder's default is 90, and the benchmark's pages are stored at 85. The second build
   makes `clean_jpeg:1`, the clean page stored as JPEG, which R divides by on this set. It needs its own folder: a
   second build into the same folder replaces the first one's manifest.

2. **Run your model on them.** This is the main entry, and all that the main ranking needs:

   ```bash
   # --plan lists what will run, without loading the model
   python scripts/run_matrix.py --plan --models <your-row-key> --subsets $HARD --conditions clean $(printf '%s:4 ' $HEAVY)
   python scripts/run_matrix.py --models <your-row-key> --subsets $HARD --shards-dir data_cache/shards_local \
       --conditions clean $(printf '%s:4 ' $HEAVY)
   python scripts/run_matrix.py --models <your-row-key> --subsets $HARD --shards-dir data_cache/shards_clean_jpeg \
       --conditions clean_jpeg:1
   ```

   For a wrapper module that is not in the registry, add `--wrapper-modules <your_module>`. Do not use
   `--max-pages`: it shortens the run, and the check rejects such rows.

3. **Add more, if you like.** Nothing here changes your place in the main ranking.

   - **More conditions on the hard set**, for the columns that average over all of them. Build all 12 types at all four
     levels (leave out `--corruptions` and `--severities` in the first build of step 1), run without `--conditions`, and
     set `grid = "full"` in the form (about 261,000 page images). `"grid": "reduced"` in your `MODEL_SPECS` entry runs
     levels 2 and 4 only; the form then says `grid = "reduced"`.
   - **ViDoRe V1**, which has its own table. It is all or nothing: all ten subsets, with the clean pages and every condition
     of your kind of entry.

     ```bash
     SUBSETS="arxivqa docvqa infovqa shiftproject syntheticdocqa_artificial_intelligence syntheticdocqa_energy \
              syntheticdocqa_government_reports syntheticdocqa_healthcare_industry tabfquad tatdqa"
     python scripts/export_corpus.py --subsets $SUBSETS --out-root data_cache/corpora
     for s in $SUBSETS; do
       python scripts/build_shards.py --pages-dir data_cache/corpora/$s --subset $s \
           --out-dir data_cache/shards_local --jpeg-quality 85 --corruptions $HEAVY --severities 4
     done
     python scripts/run_matrix.py --models <your-row-key> --subsets $SUBSETS --shards-dir data_cache/shards_local \
         --conditions clean $(printf '%s:4 ' $HEAVY)
     ```

     `python scripts/verify.py` checks a sample of the ViDoRe V1 pages against a manifest (README, Quickstart step 2).
   - **The look-alike pages**, which have their own table. The clean pages, with their queries, ship on the Hugging Face
     dataset (362 MB).

     ```bash
     LOOKALIKE=template_collapse_v1_1
     hf download utkarsh-lal/degradis --repo-type dataset --include "lookalike/*" --local-dir data_cache/hf
     tar -xf data_cache/hf/lookalike/template_collapse_v1_1.b9d2966ed18f.tar -C data_cache/corpora
     python scripts/build_shards.py --pages-dir data_cache/corpora/$LOOKALIKE --subset $LOOKALIKE \
         --out-dir data_cache/shards_local --jpeg-quality 85 --corruptions defocus_blur --severities 2 4
     python scripts/build_shards.py --pages-dir data_cache/corpora/$LOOKALIKE --subset $LOOKALIKE \
         --out-dir data_cache/shards_clean_jpeg --jpeg-quality 85 --corruptions clean_jpeg --severities 1
     python scripts/run_matrix.py --models <your-row-key> --subsets $LOOKALIKE --shards-dir data_cache/shards_local \
         --conditions clean defocus_blur:2 defocus_blur:4
     python scripts/run_matrix.py --models <your-row-key> --subsets $LOOKALIKE --shards-dir data_cache/shards_clean_jpeg \
         --conditions clean_jpeg:1
     python leaderboard/lookalike_accuracy.py --model-id <model_id> --matrices results/matrices
     ```

     The last command computes the within-family accuracy from the saved score matrices and prints the block to paste into
     the form.
   - **Real scans and photos.** Optional, but **required if your model was trained on damaged pages** (see "Models trained on
     damaged pages" below). `scripts/run_realcapture.py` downloads them, runs your model and prints the block to paste into
     the form; see [realcapture/README.md](realcapture/README.md).

4. **Create your folder** from the run (`<folder>`: lowercase letters, digits, dots and hyphens):

   ```bash
   python leaderboard/build_leaderboard.py new <folder> --model-id <model_id> --results results/results.jsonl
   ```

   This copies your model's rows into `leaderboard/submissions/<folder>/results.jsonl` and writes a
   `submission.toml` to fill in.

5. **Fill in the form, `submission.toml`**: the display name, the checkpoint link and its 40-character revision, the
   license, and three questions about the training data: was the model trained on data of the hard set, on ViDoRe V1
   test data, or on damaged pages? "unknown" is a valid answer and is shown on the page. Paste the look-alike and
   real-capture blocks if you ran them.

6. **Run the check** (Python 3.11 or newer, nothing else to install):

   ```bash
   python leaderboard/build_leaderboard.py
   ```

7. **Open a pull request** that adds only your folder. The "Leaderboard check" workflow runs the same check;
   its summary shows the row your model will get.

### Models trained on damaged pages

They are welcome. Our damage code is public, so a model can be trained on exactly the damage it is tested on, and its score
would then say little about real pages. Such models are therefore ranked among themselves, in their own part of the table, and
they need two more things in the form:

- `corruption_training_details`: which damage was used, and whether it was made with the Degradis code;
- the `[realcapture]` block: the model's score on real scans and photos that no damage code has touched.

### What the check verifies

- The clean pages and every condition of your kind of entry are present on both subsets of the hard set, with exactly one row
  each (and, if you submitted them, on all ten ViDoRe V1 subsets and on the look-alike pages).
- Query and page counts match the benchmark, so a shortened run cannot enter.
- The dataset revisions, the corruption code version and the taxonomy version are the pinned ones.
- The real-capture block, if there is one, comes from the pinned data and from the same checkpoint, and its values add up.
- Scores are valid numbers between 0 and 1, the model is not already listed, and the clean score is above a
  sanity floor.
- The metrics are computed exactly as for the paper's systems, and those still reproduce the paper.

### Status labels

- **self-reported**: your submission, checked by the workflow but not re-run. Every new entry starts here.
- **recalculated**: The check worked out the hard-set scores again from the model's ten best pages for each question. The model was not run again.
- **verified**: a maintainer re-ran the model with the harness and got the same scores. Ask for it with the
  issue form; the maintainers may ask for your wrapper code or score matrices.
- **paper**: the systems evaluated in the Degradis paper.

### Rules

- One folder per model and checkpoint. A model with two readouts (like jina-embeddings-v4) gets one folder per
  readout, with the readout's `model_id` (e.g. `org/model#multi`).
- Use the released harness unchanged: the check rejects rows made with another corruption code, taxonomy or
  dataset revision.
- Submitted result files are released under CC BY 4.0, like the rest of the benchmark's result data.
- The maintainers may decline or remove an entry that cannot be reproduced or whose disclosures turn out to
  be wrong.

To update or withdraw an entry, open a pull request that changes or deletes its folder.

## How the leaderboard is built

`leaderboard/build_leaderboard.py` (standard library only) computes every number from result rows with the
paper's definitions and checks that the paper's 15 systems reproduce the paper's tables. On every merge to
`main`, the "Leaderboard site" workflow runs it and deploys `leaderboard/site/` to GitHub Pages; an invalid
entry stops the deployment.
