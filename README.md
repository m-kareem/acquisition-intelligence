# Who gets the next mailing?
**Mohammad Kareem, PhD** · Acquisition analytics

[Interactive simulator](https://m-kareem.github.io/acquisition-intelligence/#lab) · [Executive report](https://m-kareem.github.io/acquisition-intelligence/Acquisition_Report.pdf) · [Download source](https://m-kareem.github.io/acquisition-intelligence/Source.zip)

A property earns a score, but an owner receives a mailing. If three properties belong to one owner, buying three contacts can waste budget. This project shows where eligibility, deduplication and market capacity change the decision.

**Original work.** I built a monthly acquisition workflow that segmented properties by market, evaluated historical returns and produced prioritized owner lists. Its operational design included configurable business rules, Azure storage and parameterized notebook runs.

**Public reconstruction.** All populations, outcomes, thresholds and market names here are invented. The Python implementation below demonstrates the architecture independently. It uses local files and automated tests in place of client infrastructure. It cannot establish historical lift or savings.

## Two ways to explore the decision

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

| Budget | Spend | Owners | Segments | Equity first | Random owners |
|---:|---:|---:|---:|---:|---:|
| $30,000 | $30,000 | 2,500 | $166,994 | $60,083 | $52,402 |
| $60,000 | $60,000 | 5,000 | $294,799 | $142,755 | $105,826 |
| $120,000 | $75,600 | 6,300 | $343,426 | $195,051 | $126,939 |

**Decision:** At $12 per contact the three caps total 6,300 owners. Raising the budget above $75,600 buys no additional reach. Check why those caps exist before expanding spend. The allocator fills available capacity even when a marginal contact might be unprofitable.

**Why segments win here:** The generator rewards equity, age, tenure and ownership type, and ties margins to property value. A rule that uses only equity misses information by construction. A different revenue model could reverse the ordering. These are conditional expectations from one seed, without confidence intervals or an untreated group.

## Follow one campaign through the code

1. [Generate](population.py) 20,000 historical and 20,000 evaluation owners per market. Owners belong to a single market. Some hold two properties. Generate one to three historical mailing events per property, including zero-return events. Historical events use a simplified independent response model.
2. [Train](segmentation.py) a scaler and six K-means centers per market. Inputs include log valuation, paid-off status, equity, log ownership duration, missing duration and capped age. Split clusters by occupancy and fitted valuation thirds. Outcomes never enter K-means.
3. Estimate margin per mail as `(total margin + 50 × parent mean) / (mail count + 50)`. Shrink occupancy groups toward the market and valuation tiers toward their group. The 50-mail prior is illustrative. Save numeric parameters and a configuration key in `output/<market>.npz`.
4. [Score](campaign.py) the separate evaluation owners. Exclude out-of-region properties, owners at the touch limit and recently contacted owners. Retain each owner's highest ranked eligible property. Random selection draws one property per owner before assigning a separate owner lottery. Apply market limits, then the shared budget. Bands label score ranges and preserve score order.
5. [Export and evaluate](pipeline.py). Inspect `output/campaign.csv` for market, synthetic owner and property IDs, first contact or follow-up, priority band and expected margin per mailing. Only the evaluator uses true simulated probabilities. Compare three budgets in `output/evaluation.json`. Generated outputs stay local.

[Tests](test_pipeline.py) cover repeated mail, eligibility boundaries, owner uniqueness, budgets, market caps, disjoint samples and repeatable scoring. Floating-point and clustering results can vary across platforms.

## What would establish incremental value?

Randomize eligible owners within market and priority band to outreach or a no-contact holdout. Keep assignments stable across repeated months. Predefine an attribution window and measure gross margin minus contact costs per assigned owner, including zero outcomes. Estimate the treatment difference with owner-level uncertainty. To compare ranking policies directly, randomize comparable owner pools to policies with equal budgets. Neither experiment has been run here.

## Reproduce the browser case separately

Run `python model.py` to rebuild curves.js, `node test.cjs` for 27 mock-DOM scenarios and `python report.py` to regenerate the executive PDF. The uncertainty bands reflect conditional response variation only. [metrics.sql](metrics.sql) illustrates the browser's property denominator, independent of the campaign pipeline.
