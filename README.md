# reverse_current

K+ permeation counting in both directions (SF -> G-loop and G-loop -> SF), gate distances and cavity / SF occupancy for GIRK channels,
taken from GirkAnalyzer: `analysis/` holds the original modules unchanged, `main.py`
is GirkAnalyzer's `main.py` cut down to these analyses.

    python3 main.py --run_number 1

Reads `<output>/RUN<n>/com_4fs.prmtop` and `<output>/RUN<n>/protein.nc`
(`<output>` = `.../Solomon/GIRK2_Wat/4fs (noCLRnoWAT)/output`) and writes the results to
`<output>/girk_analyser_results/RUN<n>/`.

Counts both directions:
- `permeation_table.json`: SF -> G-loop (original GirkAnalyzer counter)
- `reverse_permeation/reverse_permeation_table.json`: G-loop -> SF
  (`analysis/reverse_permeation.py`: same channels and event rules, regions mirrored)

Options: `--force_pkl_generation` (redo the trajectory pass instead of loading
`analyzer_state.pkl`), `--subunit_check_only`, `--skip_subunit_check`.

Needs: MDAnalysis, numpy, pandas, matplotlib, tqdm.
