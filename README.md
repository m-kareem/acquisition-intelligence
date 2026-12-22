# Who gets the next mailing?
Mohammad Kareem, PhD • Independent acquisition analytics case study

Open index.html locally. Change market, contact cost and budget to compare segment, equity and random property rankings under identical capacity. The included report presents the default scenario. All commercial results are fictional. No cloud keys, client assets or uploads are needed.

## Reproduce
Use Python 3.12 and Node 18+. From this folder run

    python -m pip install -r requirements.txt
    python model.py
    node test.cjs
    python report.py

model.py generates three seeded populations and saves precomputed cumulative curves for 100-contact increments. The usage of the true simulated probabilities for evaluation is possible only because the generator defines them. The bands describe conditional outcome variation. They do not measure ranking uncertainty. test.cjs exercises the renderer using a mock DOM over 27 combinations. metrics.sql illustrates a historical segment metric with one row per property and non-null acquisition margins. It is independent of the simulator.

## Publish
Keep the site files together. Regenerate Source.zip from the source files after edits. Serve the repository root on GitHub Pages from main. The downloadable archive excludes the PDF and itself. Generate the report locally with report.py.
