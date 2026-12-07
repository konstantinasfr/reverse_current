"""
reverse_permeation.py
=====================
Count permeations in the OPPOSITE direction: ions that come from the
intracellular side (G-loop) and leave through the selectivity filter.

IonPermeationAnalysis (ion_analysis.py) only counts ions going
    region 1 (SF) -> 2 (cavity) -> 3 (Asn->HBC) -> 4 (HBC->G-loop) -> out,
because it only starts tracking an ion once it is in region 1. An ion coming
from below is not tracked until it reaches the SF, so it can never be counted.

Here the same code is used with the regions mirrored (region r -> 5 - r):
an outward ion 4 -> 3 -> 2 -> 1 -> out becomes 1 -> 2 -> 3 -> 4 -> out, which is
exactly what the original detect_permeation_events / extract_permeation_events
count. Nothing of the original logic is changed; only
  - tracking starts when an ion enters region 4 (or is in region 3 at the
    first frame), mirroring "region 1 (or region 2 at the first frame)", and
  - the regions are mirrored before the original event detection runs.
The channels (cylinders, radii, offsets) are the same ch1-ch4 as for the
forward count.

Results (results_dir/reverse_permeation/), in REAL region numbers:
    reverse_permeation_table.json / .csv   one row per outward permeation:
        ion_id, R4_start, R4_end, R3_start, R3_end, R2_start, R2_end,
        R1_start, R1_end (in the order the ion passes them), total_time
    reverse_ion_region_tracking.json       real region of every tracked ion
                                           in every frame
    reverse_ion_stages_reached.json        stretches, in MIRRORED numbering
                                           (state k = real region 5 - k)

Called from main.py:
    from analysis.reverse_permeation import run_reverse_permeation_analysis
    reverse_events = run_reverse_permeation_analysis(
        u, ch1, ch2, ch3, ch4, start_frame, end_frame, results_dir,
        force_rerun=args.force_pkl_generation)
"""
import csv
import json
from pathlib import Path

from tqdm import tqdm

from analysis.ion_analysis import IonPermeationAnalysis

OUT_FOLDER = "reverse_permeation"
TABLE_JSON = "reverse_permeation_table.json"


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
        # run the ORIGINAL detect_permeation_events on the mirrored tracking
        real_tracking = self.ion_region_tracking
        self.ion_region_tracking = {
            ion_id: {fr: _mirror(r) for fr, r in seq.items()}
            for ion_id, seq in real_tracking.items()
        }
        try:
            self.detect_permeation_events()
        finally:
            self.ion_region_tracking = real_tracking

        # mirrored stage k = real region 5 - k
        self.reverse_table = []
        for e in self.permeation_events:
            self.reverse_table.append({
                "ion_id": e["ion_id"],
                "R4_start": e["start_1"], "R4_end": e["end_1"],
                "R3_start": e["start_2"], "R3_end": e["end_2"],
                "R2_start": e["start_3"], "R2_end": e["end_3"],
                "R1_start": e["start_4"], "R1_end": e["end_4"],
                "total_time": e["total_time"],
            })
        return self.reverse_table

    def save(self, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / TABLE_JSON, "w") as f:
            json.dump(self.reverse_table, f, indent=2)
        cols = ["ion_id", "R4_start", "R4_end", "R3_start", "R3_end",
                "R2_start", "R2_end", "R1_start", "R1_end", "total_time"]
        with open(out_dir / "reverse_permeation_table.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(self.reverse_table)
        with open(out_dir / "reverse_ion_region_tracking.json", "w") as f:
            json.dump({str(i): {str(fr): r for fr, r in s.items()}
                       for i, s in self.ion_region_tracking.items()}, f, indent=2)
        with open(out_dir / "reverse_ion_stages_reached.json", "w") as f:
            json.dump({str(i): s for i, s in self.ion_stages_reached.items()}, f, indent=2)


def run_reverse_permeation_analysis(u, ch1, ch2, ch3, ch4, start_frame, end_frame,
                                    results_dir, ion_selection="resname K+ K",
                                    force_rerun=False):
    """Count outward permeations; returns the list of events (real region numbers).
    Skips the trajectory pass if the table already exists (unless force_rerun)."""
    out_dir = Path(results_dir) / OUT_FOLDER
    table_file = out_dir / TABLE_JSON
    if table_file.exists() and not force_rerun:
        with open(table_file) as f:
            table = json.load(f)
        print(f"\nReverse permeation: {table_file} exists, loaded "
              f"({len(table)} outward events). Use --force_pkl_generation to recount.")
        return table

    print("\n" + "=" * 80)
    print("REVERSE PERMEATION (ions entering from the G-loop side, leaving through the SF)")
    print("=" * 80)
    rev = ReverseIonPermeationAnalysis(u, ion_selection, start_frame, end_frame,
                                       ch1, ch2, ch3, ch4, results_dir)
    rev.count()
    table = rev.detect_reverse_events()
    rev.save(out_dir)

    print(f"{'Ion':<8} {'R4_start':<10} {'R4_end':<10} {'R3_start':<10} {'R3_end':<10} "
          f"{'R2_start':<10} {'R2_end':<10} {'R1_start':<10} {'R1_end':<10} {'Total':<10}")
    for e in table:
        print(f"{e['ion_id']:<8} {e['R4_start']:<10} {e['R4_end']:<10} {e['R3_start']:<10} "
              f"{e['R3_end']:<10} {e['R2_start']:<10} {e['R2_end']:<10} {e['R1_start']:<10} "
              f"{e['R1_end']:<10} {e['total_time']:<10}")
    print(f"Total outward (reverse) permeation events: {len(table)}")
    print(f"Saved to {out_dir}")
    return table
