"""
reverse_permeation.py
=====================
Permeations in the OUTWARD direction: ions that come from the intracellular
side (G-loop) and leave through the selectivity filter. In this project these
are the main results; the original SF -> G-loop counting goes to
results_dir/forward_permeation/.

IonPermeationAnalysis (ion_analysis.py) only counts ions going
    region 1 (SF) -> 2 (cavity) -> 3 (Asn->HBC) -> 4 (HBC->G-loop) -> out,
because it only starts tracking an ion once it is in region 1. Here the same
code is used with the regions mirrored (region r -> 5 - r): an outward ion
4 -> 3 -> 2 -> 1 -> out becomes 1 -> 2 -> 3 -> 4 -> out, which is exactly what
the original detect_permeation_events / extract_permeation_events count.
Nothing of the original logic is changed; only
  - tracking starts when an ion enters region 4 (or is in region 3 at the
    first frame), mirroring "region 1 (or region 2 at the first frame)", and
  - the regions are mirrored before the original event detection runs.
The channels (cylinders, radii, offsets) are the same ch1-ch4.

Events are returned in REAL region numbers, with the same keys as
IonPermeationAnalysis.permeation_events, so the rest of the code can use them:
    start_k / end_k = first / last frame in real region k (k = 1..4)
    order for an outward ion: start_4 .. end_4 -> start_3 .. end_3 ->
                              start_2 .. end_2 -> start_1 .. end_1 (leaves the SF)
    total_time = end_1 - start_4

Results (in results_dir, the main results of this project):
    permeation_table.json / .csv   one row per outward permeation, real regions in
                                   the order the ion passes them:
                                   ion_id, R4_start, R4_end, R3_start, R3_end,
                                   R2_start, R2_end, R1_start, R1_end, total_time
    ion_region_tracking.json       real region of every tracked ion in every frame
                                   (read by untracked_cavity_ions / cavity_occupancy)
    ion_stages_reached.json        stretches of every tracked ion, real regions
    permeation_direction.txt       "reverse" (marks the results as outward)
    hbc / sf / upper_gl / lower_gl _distances.csv and _pairs_distances plots,
                                   vertical lines = outward permeations crossing that gate:
                                   HBC  : end_4   (last frame below the HBC)
                                   SF   : end_2   (last frame in the cavity before the SF)
                                   G-loop: start_4 (first frame above the G-loop)
"""
import csv
import json
import shutil
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from analysis import verbosity
from analysis.ion_analysis import IonPermeationAnalysis

DIRECTION_FILE = "permeation_direction.txt"
FORWARD_FOLDER = "forward_permeation"
OLD_FOLDER = "old_version_results"     # analyses made by older versions, moved out of the way

# gate distance files written by IonPermeationAnalysis: (csv, plot base, title, reverse line key)
GATE_PLOTS = [
    ("hbc_distances.csv", "hbc_pairs_distances.png",
     "HBC Residue Pair Distances Over Time", "end_4"),
    ("sf_distances.csv", "sf_pairs_distances.png",
     "SF Residue Pair Distances Over Time", "end_2"),
    ("upper_gl_distances.csv", "upper_gl_pairs_distances.png",
     "Upper G-Loop Residue Pair Distances Over Time", "start_4"),
    ("lower_gl_distances.csv", "lower_gl_pairs_distances.png",
     "Lower G-Loop Residue Pair Distances Over Time", "start_4"),
]


def _mirror(region):
    return 5 - region if region else 0


class ReverseIonPermeationAnalysis(IonPermeationAnalysis):
    """IonPermeationAnalysis for ions that enter from the G-loop side."""

    def __init__(self, universe, ion_selection, start_frame, end_frame,
                 channel1, channel2, channel3, channel4, results_dir):
        # the gate-diameter arguments are not used here (no run_analysis())
        super().__init__(universe, ion_selection, start_frame, end_frame,
                         channel1, channel2, channel3, channel4,
                         None, None, None, None, None, None, None, None,
                         results_dir, count_ions=True)

    def ion_counter(self, ts):
        # same as IonPermeationAnalysis.ion_counter, with the start condition
        # mirrored: region 4, or region 3 at the first frame
        self.channel1.compute_geometry(1)
        self.channel2.compute_geometry(2)
        self.channel3.compute_geometry(3)
        self.channel4.compute_geometry(4)

        for ion in self.ions:
            ion_id = ion.resid
            pos = ion.position
            current_region = self._determine_ion_region(pos)
            if current_region == 4 or (ts.frame == self.start_frame and current_region == 3):
                if ion_id not in self.ions_that_entered_region1:   # = "entered region 4" here
                    self.ions_that_entered_region1.add(ion_id)
                    self.ion_region_tracking[ion_id] = {ts.frame: current_region}
            if ion_id in self.ions_that_entered_region1:
                self.ion_region_tracking[ion_id][ts.frame] = current_region

    def count(self):
        for ts in tqdm(self.u.trajectory[self.start_frame:self.end_frame + 1],
                       total=(self.end_frame - self.start_frame + 1),
                       desc="Reverse counting", unit="frame"):
            self.ion_counter(ts)

    def detect_reverse_events(self):
        """Original detect_permeation_events on the mirrored tracking.
        Returns the events in real region numbers (start_k / end_k)."""
        real_tracking = self.ion_region_tracking
        self.ion_region_tracking = {
            ion_id: {fr: _mirror(r) for fr, r in seq.items()}
            for ion_id, seq in real_tracking.items()
        }
        try:
            self.detect_permeation_events()
        finally:
            self.ion_region_tracking = real_tracking

        # mirrored stage m = real region 5 - m
        self.reverse_events = []
        for e in self.permeation_events:
            ev = {"ion_id": e["ion_id"]}
            for m in range(1, 5):
                ev[f"start_{5 - m}"] = e[f"start_{m}"]
                ev[f"end_{5 - m}"] = e[f"end_{m}"]
            ev["total_time"] = e["total_time"]
            self.reverse_events.append(ev)
        return self.reverse_events

    def save(self, results_dir):
        results_dir = Path(results_dir)
        table = [{"ion_id": e["ion_id"],
                  "R4_start": e["start_4"], "R4_end": e["end_4"],
                  "R3_start": e["start_3"], "R3_end": e["end_3"],
                  "R2_start": e["start_2"], "R2_end": e["end_2"],
                  "R1_start": e["start_1"], "R1_end": e["end_1"],
                  "total_time": e["total_time"]} for e in self.reverse_events]
        with open(results_dir / "permeation_table.json", "w") as f:
            json.dump(table, f, indent=2)
        with open(results_dir / "permeation_table.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["ion_id", "R4_start", "R4_end", "R3_start", "R3_end",
                                              "R2_start", "R2_end", "R1_start", "R1_end", "total_time"])
            w.writeheader()
            w.writerows(table)
        with open(results_dir / "ion_region_tracking.json", "w") as f:
            json.dump({str(i): {str(fr): r for fr, r in s.items()}
                       for i, s in self.ion_region_tracking.items()}, f, indent=2)
        with open(results_dir / "ion_stages_reached.json", "w") as f:
            json.dump({str(i): [{**st, "state": _mirror(st["state"])} for st in s]
                       for i, s in self.ion_stages_reached.items()}, f, indent=2)
        (results_dir / DIRECTION_FILE).write_text("reverse\n")
        return table

    def plot_gate_distances(self, results_dir, forward_dir):
        """Gate distance CSVs (written by the trajectory pass in results_dir)
        plotted with the outward permeations as vertical lines (original
        plot_residue_distances). forward_dir is not used any more (kept for
        callers); tidy_forward_folder() moves CSVs left there by older versions."""
        results_dir = Path(results_dir)
        self.permeation_events = self.reverse_events       # used by plot_residue_distances
        for csv_name, plot_base, title, key in GATE_PLOTS:
            src = results_dir / csv_name
            if not src.exists():
                print(f"  {src} not found - no {plot_base} plot")
                continue
            data = pd.read_csv(src).to_dict("records")
            self.plot_residue_distances(data, results_dir, plot_base,
                                        title + " (outward permeations)", key)


def move_old_layout(results_dir):
    """Results written before the outward permeations became the main ones
    (forward files in results_dir, reverse_permeation/ subfolder): move the
    forward files and the analyses made with them to forward_permeation/,
    and take the outward tracking from reverse_permeation/. Nothing is deleted."""
    results_dir = Path(results_dir)
    forward_dir = results_dir / FORWARD_FOLDER
    if (results_dir / DIRECTION_FILE).exists() or not (results_dir / "analyzer_state.pkl").exists():
        return
    print(f"\nOld results layout in {results_dir}: moving the forward (SF -> G-loop) "
          f"results to {forward_dir}")
    forward_dir.mkdir(parents=True, exist_ok=True)
    # only the forward permeation files go to forward_permeation/; the analyses
    # made with them by the old version go to old_version_results/ (see tidy_forward_folder)
    names = ["analyzer_state.pkl", "ion_region_tracking.json", "ion_stages_reached.json",
             "permeation_table.json"]
    old_dir = results_dir / OLD_FOLDER
    for name in ["untracked_cavity_ions", "cavity_occupancy", "sf_occupancy"] + \
                [p.name for p in results_dir.glob("*_pairs_distances.png_*.png")]:
        src = results_dir / name
        if src.exists() and not (old_dir / name).exists():
            old_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(old_dir / name))
            print(f"  moved {name} to {OLD_FOLDER}/")
    for name in names:
        src = results_dir / name
        if src.exists() and not (forward_dir / name).exists():
            shutil.move(str(src), str(forward_dir / name))
            print(f"  moved {name}")
    old_rev = results_dir / "reverse_permeation" / "reverse_ion_region_tracking.json"
    if old_rev.exists():
        shutil.copy(old_rev, results_dir / "ion_region_tracking.json")
        (results_dir / DIRECTION_FILE).write_text("reverse\n")
        print(f"  outward tracking taken from {old_rev} (reverse_permeation/ can be deleted)")


def tidy_forward_folder(results_dir):
    """
    forward_permeation/ holds only the forward (SF -> G-loop) permeation files:
    permeation_table.json/.csv, ion_region_tracking.json, ion_stages_reached.json
    and analyzer_state.pkl (saved forward results, so the trajectory is not read again).
    Anything else left there by older versions is moved, nothing is deleted:
      gate distance CSVs           -> results_dir (where they are written now); a copy
                                      already in results_dir with the same content is
                                      kept and the forward one removed
      gate distance plots with the
      forward permeations, and the
      old cavity_occupancy/, sf_occupancy/,
      untracked_cavity_ions/       -> results_dir/old_version_results/forward_permeation/
    """
    results_dir = Path(results_dir)
    forward_dir = results_dir / FORWARD_FOLDER
    if not forward_dir.is_dir():
        return
    old_dir = results_dir / OLD_FOLDER / FORWARD_FOLDER
    moved = []
    for csv_name, *_ in GATE_PLOTS:
        src = forward_dir / csv_name
        if not src.exists():
            continue
        dst = results_dir / csv_name
        if not dst.exists():
            shutil.move(str(src), str(dst))
            moved.append(f"{csv_name} -> {results_dir.name}/")
        elif dst.read_bytes() == src.read_bytes():
            src.unlink()                       # identical copy already in results_dir
        else:
            old_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(old_dir / csv_name))
            moved.append(f"{csv_name} -> {OLD_FOLDER}/{FORWARD_FOLDER}/")
    others = [p for p in forward_dir.glob("*_pairs_distances*.png")]
    others += [forward_dir / n for n in ("cavity_occupancy", "sf_occupancy", "untracked_cavity_ions")]
    for src in others:
        if src.exists():
            old_dir.mkdir(parents=True, exist_ok=True)
            dst = old_dir / src.name
            if dst.exists():
                continue
            shutil.move(str(src), str(dst))
            moved.append(f"{src.name} -> {OLD_FOLDER}/{FORWARD_FOLDER}/")
    if moved:
        print(f"\nforward_permeation/ now holds only the forward permeation files; moved:")
        for m in moved:
            print(f"  {m}")


def save_forward_table_csv(forward_dir, permeation_events):
    """permeation_table.csv for the forward (SF -> G-loop) permeations, next to the JSON."""
    rows = [{"ion_id": e["ion_id"],
             "R1_start": e["start_1"], "R1_end": e["end_1"], "R2_start": e["start_2"], "R2_end": e["end_2"],
             "R3_start": e["start_3"], "R3_end": e["end_3"], "R4_start": e["start_4"], "R4_end": e["end_4"],
             "total_time": e["total_time"]} for e in permeation_events]
    with open(Path(forward_dir) / "permeation_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ion_id", "R1_start", "R1_end", "R2_start", "R2_end",
                                          "R3_start", "R3_end", "R4_start", "R4_end", "total_time"])
        w.writeheader()
        w.writerows(rows)


def run_reverse_permeation_analysis(u, ch1, ch2, ch3, ch4, start_frame, end_frame,
                                    results_dir, forward_dir, ion_selection="resname K+ K",
                                    force_rerun=False):
    """Count outward permeations; returns the events (real region numbers).
    Reuses results_dir/ion_region_tracking.json if it is the outward tracking
    (no trajectory pass), unless force_rerun."""
    results_dir = Path(results_dir)
    rev = ReverseIonPermeationAnalysis(u, ion_selection, start_frame, end_frame,
                                       ch1, ch2, ch3, ch4, results_dir)
    tracking_file = results_dir / "ion_region_tracking.json"

    print("\n" + "=" * 80)
    print("OUTWARD PERMEATION (ions entering from the G-loop side, leaving through the SF)")
    print("=" * 80)
    if (results_dir / DIRECTION_FILE).exists() and tracking_file.exists() and not force_rerun:
        print(f"Using the saved outward tracking {tracking_file} "
              f"(--force_pkl_generation to redo the trajectory pass)")
        with open(tracking_file) as f:
            raw = json.load(f)
        rev.ion_region_tracking = {int(i): {int(fr): int(r) for fr, r in s.items()}
                                   for i, s in raw.items()}
    else:
        rev.count()

    events = rev.detect_reverse_events()
    table = rev.save(results_dir)
    rev.plot_gate_distances(results_dir, forward_dir)

    if verbosity.VERBOSE:
        print(f"{'Ion':<8} {'R4_start':<10} {'R4_end':<10} {'R3_start':<10} {'R3_end':<10} "
              f"{'R2_start':<10} {'R2_end':<10} {'R1_start':<10} {'R1_end':<10} {'Total':<10}")
        for e in table:
            print(f"{e['ion_id']:<8} {e['R4_start']:<10} {e['R4_end']:<10} {e['R3_start']:<10} "
                  f"{e['R3_end']:<10} {e['R2_start']:<10} {e['R2_end']:<10} {e['R1_start']:<10} "
                  f"{e['R1_end']:<10} {e['total_time']:<10}")
    print(f"Total outward permeation events: {len(events)}")
    print(f"Saved to {results_dir}")
    return events
