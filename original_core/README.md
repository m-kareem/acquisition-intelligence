# From monthly notebooks to a public source edition

Run `python -m original_core.demo` from the repository root after installing [requirements](../requirements.txt). The demo generates its own inputs and writes local files under `output/original_core/`. There is no upload step.

| File | Origin | Public adaptations |
| --- | --- | --- |
| [training.py](training.py) | Nine functions extracted from the original modelling notebook | Generic acquisition variable names, configurable minimum group sizes and a guard for tied valuation cuts. |
| [scoring.py](scoring.py) | Six functions extracted from the monthly scoring notebook | Zero imputation matches training. Consistent median boundaries and ownership keys. Special campaign overrides removed. |
| [demo.py](demo.py) | New local orchestration | Synthetic frame adapter, sample size, threshold settings, eligibility, tie-breaking, shared budget and CSV export. |
| [Tests](../test_original_core.py) | New verification | Training/scoring agreement, zero outcomes, sparse groups, owner deduplication and budget limits. |

## How to read the outputs

In each market's segment table, AO denotes absentee ownership and OO denotes owner occupancy. AVM is estimated property value. LOO is length of ownership. A group may remain unsplit when it lacks sufficient history or variation.

The original column name `ROI` means **gross margin per historical mailing**, in dollars. For example, two acquisitions worth $60 and $30 across six mailings yield $15 per mailing. This metric does not deduct costs, measure percentage return or estimate incremental lift.

The demo treats historical mailings as exposures. A property can contribute several. For scoring, ownership is unique within each fictional market. Lower priority numbers rank first. A seeded draw resolves ties. The campaign file contains only generated identifiers, ranks and a market label.

## Differences that matter

- The public adapter generates the acquisition subset from successful synthetic mailings. It does not load the operational acquisition ledger or reproduce its joins.
- Training uses right-closed valuation intervals. The public scoring code places the exact median in the lower tier too. It derives ownership keys consistently for both types and rejects unmapped groups.
- The local run passes the fitted scaler, model, valuation edges and priority map in memory. The operational system used separate notebook runs, stored artifacts, Azure storage and Papermill.
- Customer filters, geography, campaign schedules, contact policies, bespoke priority overrides, operational data and credentials are excluded. The demo reads invented policy settings from [config.json](../config.json).
- The [research model](../segmentation.py) and [browser model](../model.py) are separate experiments. Their dollar estimates do not validate the original campaign system.
