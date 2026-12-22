# Who gets the next mailing?
**Mohammad Kareem, PhD** · Acquisition analytics

[Interactive simulator](https://m-kareem.github.io/acquisition-intelligence/#lab) · [Executive report](https://m-kareem.github.io/acquisition-intelligence/Acquisition_Report.pdf) · [Download source](https://m-kareem.github.io/acquisition-intelligence/Source.zip)

## Original source edition

I built a monthly acquisition system that turned property records into a ranked mailing list. The most consequential design choice was the unit of selection. A model scores properties, but a campaign contacts owners. A high score on three properties should not buy three mailings to the same person.

**[Training source](original_core/training.py) · [Monthly scoring source](original_core/scoring.py) · [Run the demonstration](original_core/demo.py) · [Source notes](original_core/README.md)**

These modules contain 15 selected functions from my original Python notebooks, edited for public release. The demo supplies fictional market data and replacement business rules. No customer files, fitted production models, cloud connections or private notebook outputs are required.

1. **Learn local patterns.** Fit market-specific K-means on a stratified sample. Keep financial outcomes out of the clustering features.
2. **Value each group.** Separate ownership types and split sufficiently populated groups by estimated property value. Divide historical gross margin by all mailings, including zero outcomes.
3. **Decide whom to contact.** Map scores to priority bands, retain one eligible property per owner and apply volume limits.

### Run the source edition

Use Python 3.13. From the repository root on macOS or Linux:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m original_core.demo
python -m unittest -v
```

Inspect `output/original_core/campaign.csv` and each market's segment table. The default synthetic example selects 5,000 owners at $12 per contact. This verifies execution and capacity, not a business outcome.

## Separate experiments

The [browser simulator](https://m-kareem.github.io/acquisition-intelligence/#lab) and [sensitivity study](study.ipynb) explore policy trade-offs with independently written models. Their results do not measure the performance of the original source. The research pipeline uses smoothing and valuation thirds. The source edition uses historical margin per mailing and conditional median splits.

| | Browser simulator | Python campaign pipeline |
|---|---|---|
| Start | Open index.html | Run python pipeline.py |
| Question | How does strategy change with contact cost? | Which owners survive operational constraints? |
| Score | Historical margin per property | Smoothed margin per historical mailing |
| Eligibility | Simulated contact restriction | Region, prior contacts, cooldown, market caps |
| Output | Single-market curves and PDF | Multi-market CSV, models and evaluation JSON |

The browser uses the original precomputed curves. The pipeline uses a separate generator and independent market populations. Its dollar figures cannot be compared directly with the browser's Harbor example.

## Run locally

Use Python 3.13 in a fresh environment and Node 22 for the browser logic test. From the repository root on macOS or Linux:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python pipeline.py train
python pipeline.py score
python -m unittest -v
node test.cjs
```

Run `python pipeline.py` for both stages. No accounts, secrets or external datasets are needed. See [config.json](config.json) for the seed, pricing, caps and eligibility rules. Edit the budget and rerun only scoring. Changes to the seed, market value scale or population size require retraining. Retrain after changing feature code.

## Results from the default synthetic run

Expected contribution in USD equals the sum of selected properties' simulated acquisition probabilities times their conditional margins, less **actual spend**. Each row holds spend and owner count constant across strategies.

| Budget | Spend | Owners | Segments | Equity first | Value first | Random owners |
|---:|---:|---:|---:|---:|---:|---:|
| $30,000 | $30,000 | 2,500 | $166,994 | $60,083 | $161,734 | $52,402 |
| $60,000 | $60,000 | 5,000 | $294,799 | $142,755 | $280,055 | $105,826 |
| $120,000 | $75,600 | 6,300 | $343,426 | $195,051 | $320,541 | $126,939 |

**Decision:** At $12 per contact the three caps total 6,300 owners. Raising the budget above $75,600 buys no additional reach. Check why those caps exist before expanding spend. The allocator fills available capacity even when a marginal contact might be unprofitable.

**Why segments win here:** The generator rewards equity, age, tenure and ownership type, and ties margins to property value. A rule that uses only equity misses information by construction. A different revenue model could reverse the ordering. These are conditional expectations from one seed, without confidence intervals or an untreated group.

## Follow one campaign through the code

1. [Generate](population.py) 20,000 historical and 20,000 evaluation owners per market. Owners belong to a single market. Some hold two properties. Generate one to three historical mailing events per property, including zero-return events. Historical events use a simplified independent response model.
2. [Train](segmentation.py) a scaler and six K-means centers per market. Inputs include log valuation, paid-off status, equity, log ownership duration, missing duration and capped age. Split clusters by occupancy and fitted valuation thirds. Outcomes never enter K-means.
3. Estimate margin per mail as `(total margin + 50 × parent mean) / (mail count + 50)`. Shrink occupancy groups toward the market and valuation tiers toward their group. The 50-mail prior is illustrative. Save numeric parameters and a configuration key in `output/<market>.npz`.
4. [Score](campaign.py) the separate evaluation owners. Exclude out-of-region properties, owners at the touch limit and recently contacted owners. Retain each owner's highest ranked eligible property. Random selection draws one property per owner before assigning a separate owner lottery. Apply market limits, then the shared budget. Bands label score ranges and preserve score order.
5. [Export and evaluate](pipeline.py). Inspect `output/campaign.csv` for market, synthetic owner and property IDs, first contact or follow-up, priority band and expected margin per mailing. Only the evaluator uses true simulated probabilities. Compare three budgets in `output/evaluation.json`. Generated outputs stay local.

Scoring checks the package version and population settings before use. Inspect `output/drift.json` for changes in each feature mean in training standard deviations. A change in response behavior can escape this diagnostic even when a policy deteriorates. Log realized outcomes separately when labels arrive.

[Tests](test_pipeline.py) cover repeated mail, eligibility boundaries, owner uniqueness, budgets, market caps, disjoint samples, invalid configuration, drift, a flat-return control and repeatable scoring. Floating-point and clustering results can vary across platforms.

## Separate simulation study: would I pay to maintain the clustering model?

**I would test a value-only rule first.** In 30 synthetic Harbor trials, segments beat equity by $6.58 per contact. Against sorting by property value, the estimated advantage fell to **−$0.52** (95% interval −$1.21 to +$0.17). Conditional margin increases with property value in this generator, so value is a demanding baseline.

[Read the executed study](study.ipynb) · [Review the evaluation code](research.py)

| Paired comparison | Mean difference per contact | 95% interval |
|---|---:|---:|
| Frozen segments minus value after a 40% price rise | −$1.71 | −$2.77 to −$0.66 |
| Retrained minus frozen segments after the rise | +$1.93 | +$0.67 to +$3.19 |
| Retrained segments minus value after the rise | +$0.22 | −$0.39 to +$0.83 |
| Frozen segments minus equity when only equity drives returns | −$13.23 | −$13.97 to −$12.50 |

Each trial uses 4,000 training owners and 1,000 contacts from a separate 4,000-owner cohort per scenario. Intervals describe variation in the estimated mean over independent synthetic seeds. They cannot establish real-world lift. The default three-market run below answers a different question with different caps and sample sizes.

Run `python research.py` with the shipped settings to reproduce the study. The notebook runs in a Python kernel with the same requirements. Mean adjusted Rand agreement across independent six-cluster refits was 0.735. Varying cluster counts (4, 6, 8) or prior weights (5, 50, 200) did not establish a clear winner.

## What would establish incremental value?

Randomize eligible owners within market and priority band to outreach or a no-contact holdout. Keep assignments stable across repeated months. Predefine an attribution window and measure gross margin minus contact costs per assigned owner, including zero outcomes. Estimate the treatment difference with owner-level uncertainty. To compare ranking policies directly, randomize comparable owner pools to policies with equal budgets. Neither experiment has been run here.

## Reproduce the browser case separately

Run `python model.py` to rebuild curves.js, `node test.cjs` for 27 mock-DOM scenarios and `python report.py` to regenerate the executive PDF. The uncertainty bands reflect conditional response variation only. [metrics.sql](metrics.sql) illustrates the browser's property denominator, independent of the campaign pipeline.
