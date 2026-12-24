# Rebuilding the numbers from the public tree (canonical v2.2.0, 2026-10-18)

Canonical v2.2.0 adds one section, `riskcheck_2026_10` (`build_riskcheck.py`). The same builder also runs in the public code repository (the allowlisted part of this one) and gives
the same two files, byte for byte. To check, from the repository root:

    python docs/paper/check_public_build.py

It builds into a separate folder (the committed files are never written), compares `canonical_numbers.json` and
`mediation_numbers.json` with the committed copies, and lists the inputs: checked directly, checked through a
pseudonymization manifest, and recorded (not recomputed). Exit code 0 means both files are identical. Point it at
the downloaded data with `DOCROBUST_MATRICES_DIR`, `DOCROBUST_CORPORA_DIR`, `DOCROBUST_PQ_CACHE_DIR`,
`DOCROBUST_PQ11_CACHE_DIR` and `DOCROBUST_PQ11_JPEGCTL_CACHE_DIR`.

How the inputs are handled (`docs/paper/public_inputs.py`):

- Pseudonymized copies (pod ids and host names replaced): the three stores, the merge report of the ViDoRe V1
  store and the 34 pre-launch equivalence checks. A copy is accepted only if
  `docs/release/PSEUDONYMIZATION_MANIFEST*.json` maps it to the private file with verification "ok". The builder
  then writes the private hash, so the numbers file does not change.
- Recorded, not recomputed, because these two inputs are private and are not in the public tree:
  - `docs/v1_1/campaign_a/campaign_a.json` (the run settings; it holds prices and an account balance): its hash
    and the page count, query count and page class of D1, D2 and the look-alike set;
  - the jina-v4 rows at page batch 16 (a results file under `data_cache/v1_1_campaign_a/`, from the private ops
    channel, never merged): the 10 cells of `factcheck_2026_10.jina_batch_d1`, their hash, count and largest
    difference. The batch-4 side of each cell is still checked against `results/v1_1`.

  The builder copies these values from the committed `canonical_numbers.json` and prints
  `recorded, not recomputed: <path>` for each. If a value is missing it stops; it never makes one up.
- Everything else is recomputed exactly as in this repository, and the freeze guard checks every section.

`DEGRADIS_PUBLIC_TREE=1` makes a build here act like the public one (the two private inputs count as absent).
Result on 2026-10-18: a simulated public tree (`git archive` of the allowlist and the build inputs, the staged
pseudonymized copies, no private-only file) rebuilt both files byte-identical to v2.2.0; so did this repository,
twice, and with `DEGRADIS_PUBLIC_TREE=1`.
