<!-- Adding a model to the leaderboard? Keep the checklist below. For other changes, delete it and describe the change. -->

## Leaderboard submission

- **Model:** <!-- name and checkpoint, e.g. org/my-retriever @ 1a2b3c4 -->
- **Folder:** `leaderboard/submissions/<your-folder>/`

### Checklist

- [ ] The pull request adds only my folder: `submission.toml` and `results.jsonl` (plus nothing else).
- [ ] `results.jsonl` holds the harness rows of this one model, from an unmodified harness run on the hard
      set (`vidore_v3_finance_en` and `realmmrag_finslides`): the clean pages, clean JPEG and the seven heavy conditions
      (level 4). More conditions are optional.
- [ ] If I added ViDoRe V1, all ten subsets are there; if I added the look-alike pages, every condition is there.
- [ ] `submission.toml` is filled in: checkpoint, 40-character revision, license, link, and the three questions on
      training data (hard set, ViDoRe V1 test data, damaged pages).
- [ ] If my model was trained on damaged pages, the form says which damage and holds the `[realcapture]` block.
- [ ] `verification` is `"self-reported"`.
- [ ] `python leaderboard/build_leaderboard.py` passes on my machine.
- [ ] I agree that the submitted result files are released under CC BY 4.0, like the benchmark's other result data.

### Anything a reviewer should know

<!-- e.g. a non-default input size, a custom wrapper (link to its code), or the optional ViDoRe V1 and look-alike runs -->
