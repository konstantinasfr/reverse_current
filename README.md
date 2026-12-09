# reverse_current

K+ permeation counting in both directions (SF -> G-loop and G-loop -> SF), gate distances and cavity / SF occupancy for GIRK channels,
taken from GirkAnalyzer: `analysis/` holds the original modules unchanged, `main.py`
is GirkAnalyzer's `main.py` cut down to these analyses.

    python3 main.py --run_number 1

GIRK1/GIRK2 (G12 WT residue numbering, outward-current simulations: same system,
field reversed). Reads `<sim>/RUN<n>/com_4fs.prmtop` and `<sim>/RUN<n>/protein.nc`
(`<sim>` = `/media/ziyue/0ee8ca64-ce91-46ac-a5e9-713084eedfed/outward_current/GIRK12`)
and writes the results to `<sim>/RUN<n>/girk_analyser_results/`.

Outward permeations (G-loop -> SF) are the main results, in `girk_analyser_results/RUN<n>/`:
- `permeation_table.json` / `.csv`: one row per outward permeation (R4 -> R3 -> R2 -> R1 frames)
- `ion_region_tracking.json`, `ion_stages_reached.json`: regions of the ions that came from the G-loop side
- gate distance plots (`hbc_`, `sf_`, `upper_gl_`, `lower_gl_pairs_distances`): vertical lines =
  outward permeations crossing that gate (HBC: last frame below the HBC; SF: last frame in the
  cavity before the SF; G-loop: first frame above the G-loop)
- `cavity_occupancy/`, `sf_occupancy/`, `untracked_cavity_ions/`: at / around the outward permeations
  (`cavity_occupancy/<stage>/residue_combinations.png`: which residues have a K+ within 3 A at each
  permeation, one bar per combination; `subunit_combinations.png` where subunits are defined)
- `residue_proximity_3.5A/`: GirkAnalyzer's residue proximity analysis, frames with any K+ within
  3.5 A of each GLU/ASP and ASN residue (JSONs, timelines, bar plots); cutoff set in `main.py`

`analysis/reverse_permeation.py` runs the original event detection on mirrored regions
(same channels and rules). `girk_analyser_results/RUN<n>/forward_permeation/` holds only the original
SF -> G-loop (forward) permeation files: `permeation_table.json` / `.csv`, `ion_region_tracking.json`,
`ion_stages_reached.json` and `analyzer_state.pkl` (saved results, so the trajectory is not read again).
The gate distance CSVs are in `girk_analyser_results/RUN<n>/`. Results made by older versions are
moved automatically on the next run: forward files to `forward_permeation/`, everything else that was
there (old occupancy folders, gate plots with the forward permeations) to `old_version_results/`
(nothing is deleted; that folder can be removed once checked).

Options: `--force_pkl_generation` (redo the trajectory pass instead of loading
`analyzer_state.pkl`), `--subunit_check_only`, `--skip_subunit_check`, `--skip_pip_check`,
`--verbose` (also print the per-ion tables: every permeation event and every ion's occupancy;
by default the console shows only summaries, the saved files are the same).

Needs: MDAnalysis, numpy, pandas, matplotlib, tqdm.
