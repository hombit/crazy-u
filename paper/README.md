# RNAAS draft: cadence and u-band anomaly detection

Research question: how do Rubin LSST cadence choices (baseline_v5.3.7 vs delay_roll,
three_stripes_kr, double_stripes_timing_bands) change our ability to find rare and
hypothetical UV/u-band-distinct transients and variables with anomaly detection?

## Build

```sh
latexmk -pdf main.tex   # TeX Live 2026 ships AASTeX 7.0.1 (aastex701.cls, aasjournalv7.bst)
latexmk -c              # clean
```

The PDF is not committed. CI (`.github/workflows/paper.yml`) builds it on every push to `main`
that touches `paper/`, and stores it as the `paper-pdf` artifact of the run. To get the latest one:

```sh
gh run download -R hombit/crazy-u -n paper-pdf   # newest successful run
```

Or open the latest "Paper PDF" run on the repository's Actions page and download `paper-pdf`.

## Status (2026-12-09)

- Skeleton written: abstract, introduction (numbers only from `../literature_review_uv_u_band.md`),
  methods, and placeholders for results, figure and discussion. It compiles, with about
  620 words in the body (texcount).
- No simulation results exist yet. Nothing in Results or the figure may be filled in before the runs.
- `refs.bib`: 14 entries exported from NASA ADS on 2026-12-09, plus a hand-written LightCurveLynx JOSS entry
  (`Kubica2026`; not in ADS yet; taken from the LightCurveLynx README citation request).
  `Ivezic2019` is in the bib but not cited yet.

## RNAAS limits (journals.aas.org/research-notes, checked 2026-12-09)

- At most 1,500 words. We aim for 1,000 or fewer.
- A single figure or table, not both.
- An abstract is required (since May 2020).
- Keep to about 15 references.

## TODO

- [ ] Authors, ORCIDs, affiliations, emails (AASTeX 7 refuses to compile without an `\email` per author; a placeholder is in).
- [ ] Template: AASTeX 7.0.1 has no `[RNAAS]` option (v6.3.1 had one). Confirm with AAS which template RNAAS wants now.
- [ ] UAT keywords.
- [ ] Verify the "not yet quantified" novelty claim in the introduction against the literature.
- [ ] Describe how each alternative OpSim differs from the baseline (v5.3 release notes); add per-run u-visit statistics.
- [ ] Final model list, priors and rates (from the literature review), plus a "normal" background population.
- [ ] Choose the anomaly-detection method and define the figure of merit.
- [ ] Run simulations; make the single figure; write Results and Discussion.
- [ ] Replace `Kubica2026` with the ADS entry once the JOSS paper is out; check its author list.
- [ ] Acknowledgments and funding (including Rubin and OpSim acknowledgments).
