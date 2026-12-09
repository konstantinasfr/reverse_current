import MDAnalysis as mda
import argparse
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from analysis.channels import Channel
from analysis.ion_analysis import IonPermeationAnalysis

def main():
    parser = argparse.ArgumentParser(description="Run dual-channel ion permeation analysis.")
    parser.add_argument("--channel_type", default="G12")
    parser.add_argument("--run_number", default=1)
    parser.add_argument("--force_pkl_generation", action="store_true",
                        help="ignore analyzer_state.pkl and redo the trajectory pass (ion region tracking, "
                             "permeation events, gate diameters); the new state overwrites the pkl. Also "
                             "reruns the SF-dependent analyses even if their results exist")
    parser.add_argument("--subunit_check_only", action="store_true",
                        help="run the subunit check (writes subunit_check.txt) and exit")
    parser.add_argument("--skip_subunit_check", action="store_true",
                        help="run even if the subunit check fails (gate columns A_C/B_D may then "
                             "not be subunits A-C/B-D, and GIRK1 may not be in B_D)")
    parser.add_argument("--skip_pip_check", action="store_true",
                        help="leave the PIP2 part out of the subunit check (subunit order and "
                             "GIRK1 placement are still checked). Use only for analyses that do "
                             "not use the PIP2s, e.g. --neighbors_resids")
    parser.add_argument("--verbose", action="store_true",
                        help="also print the per-ion tables (every permeation event, every "
                             "ion's occupancy); by default only summaries are printed")
    args = parser.parse_args()
    from analysis import verbosity
    verbosity.VERBOSE = args.verbose
    run_number = args.run_number


    channel_type = args.channel_type
    print(f"Running analysis for channel type: {channel_type}")
    if args.channel_type == "G12" and int(run_number)<21:
        upper1 = [106, 431, 755, 1080]
        lower1 = [101, 426, 750, 1075]  #sf_residues
  
        upper2 = [101, 426, 750, 1075]  #sf_residues
        lower2 = [131,456,780,1105 ]  #asn_residues

        upper3 = [131,456,780,1105 ]
        lower3 = [139,464,788,1113]

        upper4 = [139,464,788,1113]  #hbc_residues
        lower4 = [266,591,915,1240]
        res_324 = [920, 1245, 596, 271]   
        res_315 =[262, 587, 911,1236] 
        res_233 =[180, 505, 829, 1154] 
        res_199 = [795, 1120, 471,146]

        # upper5 = [265, 589, 914 ,1240]
        # lower5 = [259, 583, 908, 1234]

        hbc_residues = [139,464,788,1113]
        hbc_diagonal_pairs = [(788, 1113),(139, 464 )]

        upper_gl_residues = [266,591,915,1240]
        upper_gl_diagonal_pairs = [(1240, 915), (266, 591 )]

        lower_gl_residues = [260,585, 909, 1234 ]
        lower_gl_diagonal_pairs = [(909, 1234), (260, 585 )]

        sf_low_res_residues = [101, 426, 750, 1075] 
        sf_low_res_diagonal_pairs = [(750, 1075), (101, 426 )]

        glu_residues = [99,424,748,1073]
        glu_residues_pairs =[(748,1073), (99,424)]

        asn_residues = [131,456,780,1105 ]
        asn_residues_pairs = [(780,1105), (131,456)]

        frame_duration = 0.075

        subunit_groups = {
            'A': [780, 748],  # GLU and ASN/ASP of subunit A
            'B': [456, 424],
            'C': [1073, 1105],
            'D': [99, 131]
        }
        sf_residues = [101, 426, 750, 1075]  

        mapping_json = "/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/find_pip_residue_mapping/G12/A_B_C/pip_residue_mapping.json"
        pip_mapping = {
                    1301: "2b",
                    1302: "G1",
                    1303: "2c",
                    1304: "2a"
                }
        gly_residues = [127, 452, 776, 1101]

        pip_resids = [1301, 1302, 1303, 1304]

        top_file =    Path(f"/media/ziyue/0ee8ca64-ce91-46ac-a5e9-713084eedfed/outward_current/GIRK12/RUN{run_number}/com_4fs.prmtop")
        traj_file =   Path(f"/media/ziyue/0ee8ca64-ce91-46ac-a5e9-713084eedfed/outward_current/GIRK12/RUN{run_number}/protein.nc")
        results_dir = Path(f"/media/ziyue/0ee8ca64-ce91-46ac-a5e9-713084eedfed/outward_current/GIRK12/girk_analyser_results/RUN{run_number}")
        results_dir.mkdir(parents=True, exist_ok=True)


#########################################################################################


    from analysis.analyzer_utils import save_analyzer_state, load_analyzer_state, restore_analyzer_from_state
    u = mda.Universe(top_file, traj_file)

    # ========== SUBUNIT CHECK ==========
    # Before any distance is computed: are the A_C / B_D columns really subunits
    # A-C / B-D, are the pairs real diagonals, and is GIRK1 subunit D (in B_D)?
    # Report also saved to results_dir/subunit_check.txt.
    from analysis.validate_subunits import validate_subunits, SubunitCheckError
    _cfg = locals()
    _gates = {name: (_cfg.get(res), _cfg.get(pairs)) for name, res, pairs in [
        ("hbc",        "hbc_residues",        "hbc_diagonal_pairs"),
        ("sf_low_res", "sf_low_res_residues", "sf_low_res_diagonal_pairs"),
        ("upper_gl",   "upper_gl_residues",   "upper_gl_diagonal_pairs"),
        ("lower_gl",   "lower_gl_residues",   "lower_gl_diagonal_pairs"),
        ("glu",        "glu_residues",        "glu_residues_pairs"),
        ("asn",        "asn_residues",        "asn_residues_pairs"),
    ]}
    try:
        validate_subunits(u, channel_type, _gates,
                          subunit_groups=_cfg.get("subunit_groups"),
                          asn_residues=_cfg.get("asn_residues"),
                          glu_residues=_cfg.get("glu_residues"),
                          results_dir=results_dir,
                          pip_mapping=None if args.skip_pip_check else _cfg.get("pip_mapping"))
    except SubunitCheckError:
        if not args.skip_subunit_check:
            raise SystemExit("Subunit check failed - see the report above "
                             "(rerun with --skip_subunit_check to ignore it).")
        print("--skip_subunit_check: continuing although the subunit check failed")
    if args.skip_pip_check:
        print("--skip_pip_check: PIP2 sites were NOT checked -- do not trust PIP2 results of this run")
    if args.subunit_check_only:
        raise SystemExit("--subunit_check_only: done.")
    results_dir.mkdir(exist_ok=True)

    start_frame = 0

    end_frame = len(u.trajectory) - 1

    print(f"Using end_frame = {end_frame} (last frame of trajectory)")

    ch1 = Channel(u, upper1, lower1, num=1, radius=2.5)
    ch2 = Channel(u, upper2, lower2, num=2, radius=15.0)
    ch3 = Channel(u, upper3, lower3, num=3, radius=15.0)
    ch4 = Channel(u, upper4, lower4, num=4, radius=10.0)

 # Outward (G-loop -> SF) permeations are the main results of this project (results_dir);
 # the original SF -> G-loop counting goes to results_dir/forward_permeation/.
    from analysis.reverse_permeation import (run_reverse_permeation_analysis, move_old_layout,
                                             tidy_forward_folder, save_forward_table_csv, FORWARD_FOLDER)
    move_old_layout(results_dir)          # results of an older version: forward files -> forward_permeation/
    tidy_forward_folder(results_dir)      # forward_permeation/: only the forward permeation files
    forward_dir = results_dir / FORWARD_FOLDER
    forward_dir.mkdir(exist_ok=True)

 # ========== TRY TO LOAD SAVED STATE ==========
    # --force_pkl_generation: redo the trajectory pass even if analyzer_state.pkl exists
    # (needed after changing the channel / SF residues, which the saved tracking was built with)
    if args.force_pkl_generation:
        print("--force_pkl_generation: ignoring analyzer_state.pkl, it is overwritten after the trajectory pass")
        saved_state = None
    else:
        saved_state = load_analyzer_state(forward_dir)

    if saved_state is not None:
        # Use saved state - SKIP trajectory analysis
        print("\n" + "="*80)
        print("USING SAVED ANALYZER STATE")
        print("="*80)

        analyzer = restore_analyzer_from_state(
            u, saved_state, forward_dir, ch1, ch2, ch3, ch4,
            hbc_residues, hbc_diagonal_pairs,
            sf_low_res_residues, sf_low_res_diagonal_pairs,
            upper_gl_residues, upper_gl_diagonal_pairs,
            lower_gl_residues, lower_gl_diagonal_pairs
        )

    else:
        # No saved state - run full analysis
        print("\n" + "="*80)
        print("RUNNING FULL TRAJECTORY ANALYSIS")
        print("="*80)

        analyzer = IonPermeationAnalysis(
            u, ion_selection="resname K+ K",
            start_frame=start_frame, end_frame=end_frame,
            channel1=ch1, channel2=ch2, channel3=ch3, channel4=ch4,
            hbc_residues=hbc_residues, hbc_diagonal_pairs=hbc_diagonal_pairs,
            sf_low_res_residues=sf_low_res_residues,
            sf_low_res_diagonal_pairs=sf_low_res_diagonal_pairs,
            upper_gl_residues=upper_gl_residues,
            upper_gl_diagonal_pairs=upper_gl_diagonal_pairs,
            lower_gl_residues=lower_gl_residues,
            lower_gl_diagonal_pairs=lower_gl_diagonal_pairs,
            results_dir=forward_dir,
            count_ions=True
        )

        analyzer.gate_dir = results_dir       # gate distance CSVs: main results folder
        analyzer.make_gate_plots = False      # gate plots are made with the outward permeations
        analyzer.run_analysis()
        analyzer.print_results()

        # SAVE STATE for future runs
        save_analyzer_state(analyzer, forward_dir)

    # OUTWARD PERMEATION: ions that enter from the G-loop side and leave through the SF
    # (the counter above only counts SF -> G-loop). Same channels, regions mirrored.
    # -> results_dir: permeation_table.json/.csv, ion_region_tracking.json, ion_stages_reached.json,
    #    gate distance CSVs and plots with the outward permeations as vertical lines
    reverse_events = run_reverse_permeation_analysis(
        u, ch1, ch2, ch3, ch4, start_frame, end_frame, results_dir, forward_dir,
        force_rerun=args.force_pkl_generation,
    )
    print(f"\nPermeations G-loop -> SF (outward): {len(reverse_events)}   "
          f"SF -> G-loop (forward_permeation/): {len(analyzer.permeation_events)}")
    save_forward_table_csv(forward_dir, analyzer.permeation_events)

    from analysis.untracked_cavity_ions import run_untracked_cavity_ions

    run_untracked_cavity_ions(
        u           = u,
        channel2    = ch2,
        results_dir = results_dir,
        start_frame = start_frame,
        end_frame   = end_frame,
        frame_duration = frame_duration,
    )

    # (uses the SF cylinder ch1: rerun after an SF residue fix, e.g. with --force_pkl_generation)
    from analysis.cavity_occupancy_analysis import run_cavity_occupancy_analysis
    run_cavity_occupancy_analysis(
        u, ch2, reverse_events,
        asn_residues, glu_residues, subunit_groups,
        channel_type=args.channel_type,
        results_dir=results_dir,   # base RUN*/ dir — subfolder created automatically
        start_frame=start_frame, end_frame=end_frame, frame_duration=frame_duration,
        channel3=ch3, hbc_residues=hbc_residues,
        channel1=ch1, sf_residues=sf_residues,
        force_rerun=args.force_pkl_generation,
    )

    # RESIDUE PROXIMITY (from GirkAnalyzer): frames with any K+ within the cutoff of each
    # GLU/ASP and ASN residue. -> residue_proximity_<cutoff>A/ (JSONs, timelines, bar plots).
    # Reads the trajectory once; afterwards the saved proximity_details.json is reused
    # (rerun with --force_pkl_generation). Change the cutoff here (3.0 A = GirkAnalyzer's).
    from analysis.residue_proximity_analysis import run_residue_proximity_analysis
    run_residue_proximity_analysis(
        u, glu_residues, asn_residues, start_frame, end_frame,
        results_dir=results_dir, channel_type=args.channel_type, cutoff=3.5,
        force_rerun=args.force_pkl_generation,
    )

    # SF OCCUPANCY: K+ in the SF (ch1, region 1) at every frame, from analyzer.ion_region_tracking
    # (no trajectory reading), and the frame each permeating ion leaves the SF (end_1).
    # The forward tracking holds every ion that was ever in the SF (whatever side it came from),
    # so the occupancy is complete; the marks are the outward permeations leaving the top of the SF.
    # -> sf_occupancy/ (per-frame CSV, summary JSON, time series). Aggregate over runs with
    # aggregate_sf_occupancy.py (mean occupancy vs permeations, occupancy distribution, 50 ns windows).
    # (needs analyzer.permeation_events: the saved-state / IonPermeationAnalysis block above)
    from analysis.sf_occupancy import run_sf_occupancy_analysis
    run_sf_occupancy_analysis(
        ion_region_tracking=analyzer.ion_region_tracking,
        permeation_events=reverse_events,
        start_frame=analyzer.start_frame,
        end_frame=analyzer.end_frame,
        run=run_number,
        results_dir=results_dir,
        frame_duration=frame_duration,
        force_rerun=args.force_pkl_generation
    )

if __name__ == "__main__":
    main()
