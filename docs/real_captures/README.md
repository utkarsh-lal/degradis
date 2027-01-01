# Real captures: two result files

These files hold the values behind Section 5.5 of the paper: how much retrieval quality ten visual systems keep on real
captures of document pages. R is the share of clean nDCG@5 that is kept (1 means no loss).

**`expected_loss.csv`** has one row per capture type (718 queries on Real5-OmniDocBench, 620 on PureDocBench).

| Column | Meaning |
|---|---|
| `collection`, `condition` | The dataset and its capture type, named as in `realcapture/`. `screenshot_compressed` is a screenshot, not a photograph. |
| `median_dcer` | Median ΔCER of the captures: the OCR error that the damage adds |
| `R_observed` | R on the captures, mean of the ten systems |
| `R_expected` | R expected from synthetic damage on 120 of the Real5-OmniDocBench pages, mean of the ten systems |
| `gap` | `R_expected` minus `R_observed`: above 0, the captures lose more than expected. Table 4 gives it in points (times 100). |

**`words_lost.csv`** groups the damaged pages by the share of their words that docTR no longer finds.

| Column | Meaning |
|---|---|
| `pages` | `synthetic` (the 48 conditions on those 120 pages), `Real5`, or `PureDocBench` (photographs only) |
| `words_lost_from`, `words_lost_to` | The limits of the group. The lower one belongs to the group, the upper one to the next group; the last group includes 1. |
| `R` | Sum of nDCG@5 on the damaged pages divided by the sum on their clean pages, over the ten systems |
| `query_page_pairs` | Number of pairs of a query and a damaged page, the same for each system |

**Terms**, as in `realcapture/`: the Real5-OmniDocBench rows and the synthetic rows (damage added to OmniDocBench pages)
are for non-commercial research only. The PureDocBench rows are CC BY 4.0. Credits: `realcapture/c1/NOTICE.md` and
`realcapture/c2/NOTICE.md`.
