"""
residue_proximity_analysis.py
=============================
Taken from GirkAnalyzer (analysis/residue_proximity_analysis.py), same
definition: at every frame, a residue counts as "close" if ANY K+ ion (anywhere
in the system) is within `cutoff` of ANY atom of that residue (no periodic
images, as in the original).

Changes from the GirkAnalyzer version (results are the same for the same cutoff):
  - cutoff is a parameter of run_residue_proximity_analysis (main.py uses 3.5 A);
    results go to results_dir/residue_proximity_<cutoff>A/ so cutoffs do not overwrite
  - distances computed per residue with one array operation instead of a Python
    loop over ions (faster), frame lookups with sets (faster timeline plots)
  - residue type in the labels taken from the topology (e.g. ASP 173.G1, which
    the original labelled ASN), not hard-coded
  - skipped if proximity_details.json exists (plots are redrawn from it);
    force_rerun=True recomputes
  - per-residue selection check printed with --verbose only
"""
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from MDAnalysis.lib.distances import distance_array

from analysis import verbosity

class ResidueProximityAnalysis:
    def __init__(self, universe, ion_selection, glu_residues, asn_residues, 
                 start_frame, end_frame, results_dir, channel_type, cutoff=3.0):
        """
        Analyzes how many frames have ions within cutoff distance of specific residues.
        """
        self.u = universe
        self.ion_selection = ion_selection
        self.glu_residues = glu_residues
        self.asn_residues = asn_residues
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.results_dir = results_dir
        self.channel_type = channel_type
        self.cutoff = cutoff
        
        # Import converter function
        from .converter import convert_to_pdb_numbering
        self.convert_to_pdb = convert_to_pdb_numbering
        
        self.ions = self.u.select_atoms(self.ion_selection)
        
        # Create atom groups for each individual residue (ALL ATOMS)
        self.glu_atom_groups = {resid: self.u.select_atoms(f"resid {resid}") 
                                for resid in glu_residues}
        self.asn_atom_groups = {resid: self.u.select_atoms(f"resid {resid}") 
                                for resid in asn_residues}
        
        # Verify selections
        if verbosity.VERBOSE:
            print(f"\n{'='*60}")
            print("RESIDUE SELECTION VERIFICATION:")
            print(f"{'='*60}")
            print(f"Total ions selected: {len(self.ions)}")
            for resid, atoms in self.glu_atom_groups.items():
                print(f"GLU/ASP residue {resid}: {len(atoms)} atoms, resname: {atoms.resnames[0] if len(atoms) > 0 else 'NONE'}")
            for resid, atoms in self.asn_atom_groups.items():
                print(f"ASN/ASP residue {resid}: {len(atoms)} atoms, resname: {atoms.resnames[0] if len(atoms) > 0 else 'NONE'}")
            print(f"{'='*60}\n")

        # residue type for the labels, from the topology
        self.resname = {}
        for groups in (self.glu_atom_groups, self.asn_atom_groups):
            for resid, atoms in groups.items():
                self.resname[resid] = atoms.resnames[0] if len(atoms) > 0 else "?"
        
        # Results storage for individual residues
        self.glu_close_frames = {resid: [] for resid in glu_residues}
        self.asn_close_frames = {resid: [] for resid in asn_residues}
        
        # Detailed tracking: which ions are close at each frame for each residue
        self.glu_close_details = {resid: {} for resid in glu_residues}
        self.asn_close_details = {resid: {} for resid in asn_residues}
        
        # Aggregate results
        self.any_glu_close_frames = []
        self.any_asn_close_frames = []
        self.any_residue_close_frames = []
    
    def run_analysis(self):
        """Run the proximity analysis over all frames."""
        print(f"\nRunning residue proximity analysis (cutoff = {self.cutoff} Å)...")
        
        for ts in tqdm(self.u.trajectory[self.start_frame:self.end_frame+1],
                      total=(self.end_frame - self.start_frame + 1),
                      desc="Analyzing proximity", unit="frame"):
            
            frame = ts.frame
            
            # Track if ANY ion is close to ANY GLU/ASN this frame
            any_glu_close = False
            any_asn_close = False
            
            ion_pos = self.ions.positions
            ion_resids = self.ions.resids

            # Check each GLU residue
            for glu_resid, glu_atoms in self.glu_atom_groups.items():
                # min distance of every ion to any atom of this residue
                d = distance_array(glu_atoms.positions, ion_pos).min(axis=0)
                close_ions = [int(r) for r in ion_resids[d <= self.cutoff]]
                ion_is_close = bool(close_ions)

                # If an ion was close, count this frame
                if ion_is_close:
                    self.glu_close_frames[glu_resid].append(frame)
                    self.glu_close_details[glu_resid][frame] = close_ions
                    any_glu_close = True
            
            # Check each ASN residue
            for asn_resid, asn_atoms in self.asn_atom_groups.items():
                d = distance_array(asn_atoms.positions, ion_pos).min(axis=0)
                close_ions = [int(r) for r in ion_resids[d <= self.cutoff]]
                ion_is_close = bool(close_ions)

                # If an ion was close, count this frame
                if ion_is_close:
                    self.asn_close_frames[asn_resid].append(frame)
                    self.asn_close_details[asn_resid][frame] = close_ions
                    any_asn_close = True
            
            # Store aggregate results
            if any_glu_close:
                self.any_glu_close_frames.append(frame)
            if any_asn_close:
                self.any_asn_close_frames.append(frame)
            if any_glu_close or any_asn_close:
                self.any_residue_close_frames.append(frame)

    def print_results(self):
        """Print summary of proximity analysis."""
        total_frames = self.end_frame - self.start_frame + 1
        
        print(f"\n{'='*70}")
        print("RESIDUE PROXIMITY ANALYSIS SUMMARY")
        print(f"{'='*70}")
        print(f"Cutoff distance: {self.cutoff} Å")
        print(f"Total frames analyzed: {total_frames}")
        print(f"\n{'-'*70}")
        print("INDIVIDUAL GLU/ASP RESIDUES:")
        for resid in self.glu_residues:
            count = len(self.glu_close_frames[resid])
            pdb_label = self.convert_to_pdb(resid, self.channel_type)
            # Determine actual residue type
            print(f"  {self.resname[resid]} {pdb_label}: {count} frames ({count/total_frames*100:.2f}%)")
        
        print(f"\n{'-'*70}")
        print("INDIVIDUAL ASN/ASP RESIDUES:")
        for resid in self.asn_residues:
            count = len(self.asn_close_frames[resid])
            pdb_label = self.convert_to_pdb(resid, self.channel_type)
            print(f"  {self.resname[resid]} {pdb_label}: {count} frames ({count/total_frames*100:.2f}%)")
        
        print(f"\n{'-'*70}")
        print("AGGREGATE RESULTS:")
        any_glu = len(self.any_glu_close_frames)
        any_asn = len(self.any_asn_close_frames)
        any_res = len(self.any_residue_close_frames)
        
        print(f"Frames with ion close to ANY GLU/ASP: {any_glu} ({any_glu/total_frames*100:.2f}%)")
        print(f"Frames with ion close to ANY ASN: {any_asn} ({any_asn/total_frames*100:.2f}%)")
        print(f"Frames with ion close to ANY residue: {any_res} ({any_res/total_frames*100:.2f}%)")
        print(f"{'-'*70}")
    
    def save_results(self):
        """Save proximity analysis results to JSON files."""
        
        # Summary statistics
        total_frames = self.end_frame - self.start_frame + 1
        summary = {
            "cutoff_angstroms": float(self.cutoff),
            "total_frames": int(total_frames),
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "glu_residues": [int(r) for r in self.glu_residues],
            "asn_residues": [int(r) for r in self.asn_residues],
            "individual_glu_counts": {
                int(resid): int(len(self.glu_close_frames[resid])) 
                for resid in self.glu_residues
            },
            "individual_asn_counts": {
                int(resid): int(len(self.asn_close_frames[resid])) 
                for resid in self.asn_residues
            },
            "frames_close_to_any_glu": int(len(self.any_glu_close_frames)),
            "frames_close_to_any_asn": int(len(self.any_asn_close_frames)),
            "frames_close_to_any_residue": int(len(self.any_residue_close_frames)),
            "percentage_any_glu": float(len(self.any_glu_close_frames) / total_frames * 100),
            "percentage_any_asn": float(len(self.any_asn_close_frames) / total_frames * 100),
            "percentage_any_residue": float(len(self.any_residue_close_frames) / total_frames * 100),
        }
        
        summary_file = self.results_dir / "proximity_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        # Detailed frame lists - convert all numpy types to Python types
        details = {
            "glu_close_frames": {
                str(k): [int(f) for f in v] 
                for k, v in self.glu_close_frames.items()
            },
            "asn_close_frames": {
                str(k): [int(f) for f in v] 
                for k, v in self.asn_close_frames.items()
            },
            "glu_close_details": {
                str(resid): {
                    str(frame): [int(ion) for ion in ions] 
                    for frame, ions in frames.items()
                }
                for resid, frames in self.glu_close_details.items()
            },
            "asn_close_details": {
                str(resid): {
                    str(frame): [int(ion) for ion in ions] 
                    for frame, ions in frames.items()
                }
                for resid, frames in self.asn_close_details.items()
            },
            "any_glu_close_frames": [int(f) for f in self.any_glu_close_frames],
            "any_asn_close_frames": [int(f) for f in self.any_asn_close_frames],
            "any_residue_close_frames": [int(f) for f in self.any_residue_close_frames],
        }
        
        details_file = self.results_dir / "proximity_details.json"
        with open(details_file, 'w') as f:
            json.dump(details, f, indent=2)
    
    def plot_individual_glu_timelines(self):
        """Plot timeline for each of the 4 GLU residues."""
        glu_sets = {r: set(v) for r, v in self.glu_close_frames.items()}
        asn_sets = {r: set(v) for r, v in self.asn_close_frames.items()}
        any_sets = (set(self.any_glu_close_frames), set(self.any_asn_close_frames),
                    set(self.any_residue_close_frames))
        fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
        
        frames = range(self.start_frame, self.end_frame + 1)
        
        for idx, (ax, resid) in enumerate(zip(axes, self.glu_residues)):
            presence = [1 if f in glu_sets[resid] else 0 for f in frames]
            ax.fill_between(frames, 0, presence, alpha=0.6, color='red')
            
            # Use PDB numbering and correct residue type
            pdb_label = self.convert_to_pdb(resid, self.channel_type)
            ax.set_ylabel(f'{self.resname[resid]} {pdb_label}', fontsize=10)
            ax.set_ylim(-0.1, 1.1)
            ax.grid(True, alpha=0.3)
            ax.set_yticks([0, 1])
            
            # Add count to ylabel
            count = len(self.glu_close_frames[resid])
            total = self.end_frame - self.start_frame + 1
            ax.text(0.02, 0.5, f'{count} frames ({count/total*100:.1f}%)', 
                   transform=ax.transAxes, fontsize=9, va='center')
        
        axes[-1].set_xlabel('Frame', fontsize=12)
        fig.suptitle(f'Ion Proximity to Individual GLU/ASP Residues (≤{self.cutoff} Å)', 
                    fontsize=14, y=0.995)
        
        plt.tight_layout()
        plot_file = self.results_dir / "proximity_glu_individual.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_individual_asn_timelines(self):
        """Plot timeline for each of the 4 ASN residues."""
        glu_sets = {r: set(v) for r, v in self.glu_close_frames.items()}
        asn_sets = {r: set(v) for r, v in self.asn_close_frames.items()}
        any_sets = (set(self.any_glu_close_frames), set(self.any_asn_close_frames),
                    set(self.any_residue_close_frames))
        fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
        
        frames = range(self.start_frame, self.end_frame + 1)
        
        for idx, (ax, resid) in enumerate(zip(axes, self.asn_residues)):
            presence = [1 if f in asn_sets[resid] else 0 for f in frames]
            ax.fill_between(frames, 0, presence, alpha=0.6, color='blue')
            
            # Use PDB numbering
            pdb_label = self.convert_to_pdb(resid, self.channel_type)
            ax.set_ylabel(f'{self.resname[resid]} {pdb_label}', fontsize=10)
            ax.set_ylim(-0.1, 1.1)
            ax.grid(True, alpha=0.3)
            ax.set_yticks([0, 1])
            
            # Add count to ylabel
            count = len(self.asn_close_frames[resid])
            total = self.end_frame - self.start_frame + 1
            ax.text(0.02, 0.5, f'{count} frames ({count/total*100:.1f}%)', 
                   transform=ax.transAxes, fontsize=9, va='center')
        
        axes[-1].set_xlabel('Frame', fontsize=12)
        fig.suptitle(f'Ion Proximity to Individual ASN Residues (≤{self.cutoff} Å)', 
                    fontsize=14, y=0.995)
        
        plt.tight_layout()
        plot_file = self.results_dir / "proximity_asn_individual.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_all_residues_combined(self):
        """Plot all 8 residues together in one figure."""
        glu_sets = {r: set(v) for r, v in self.glu_close_frames.items()}
        asn_sets = {r: set(v) for r, v in self.asn_close_frames.items()}
        any_sets = (set(self.any_glu_close_frames), set(self.any_asn_close_frames),
                    set(self.any_residue_close_frames))
        fig, axes = plt.subplots(8, 1, figsize=(14, 12), sharex=True)
        
        frames = range(self.start_frame, self.end_frame + 1)
        total = self.end_frame - self.start_frame + 1
        
        # Plot GLU residues (top 4)
        for idx, resid in enumerate(self.glu_residues):
            ax = axes[idx]
            presence = [1 if f in glu_sets[resid] else 0 for f in frames]
            ax.fill_between(frames, 0, presence, alpha=0.6, color='red')
            
            # Use PDB numbering and correct residue type
            pdb_label = self.convert_to_pdb(resid, self.channel_type)
            ax.set_ylabel(f'{self.resname[resid]} {pdb_label}', fontsize=9)
            ax.set_ylim(-0.1, 1.1)
            ax.grid(True, alpha=0.3)
            ax.set_yticks([0, 1])
            
            count = len(self.glu_close_frames[resid])
            ax.text(0.02, 0.5, f'{count} ({count/total*100:.1f}%)', 
                   transform=ax.transAxes, fontsize=8, va='center')
        
        # Plot ASN residues (bottom 4)
        for idx, resid in enumerate(self.asn_residues):
            ax = axes[4 + idx]
            presence = [1 if f in asn_sets[resid] else 0 for f in frames]
            ax.fill_between(frames, 0, presence, alpha=0.6, color='blue')
            
            # Use PDB numbering
            pdb_label = self.convert_to_pdb(resid, self.channel_type)
            ax.set_ylabel(f'{self.resname[resid]} {pdb_label}', fontsize=9)
            ax.set_ylim(-0.1, 1.1)
            ax.grid(True, alpha=0.3)
            ax.set_yticks([0, 1])
            
            count = len(self.asn_close_frames[resid])
            ax.text(0.02, 0.5, f'{count} ({count/total*100:.1f}%)', 
                   transform=ax.transAxes, fontsize=8, va='center')
        
        axes[-1].set_xlabel('Frame', fontsize=12)
        fig.suptitle(f'Ion Proximity to All Residues (≤{self.cutoff} Å)', 
                    fontsize=14, y=0.995)
        
        plt.tight_layout()
        plot_file = self.results_dir / "proximity_all_residues.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()

    def get_residue_label(self, resid, is_glu_group):
        """Get the correct residue label including amino acid type."""
        pdb_num = self.convert_to_pdb(resid, self.channel_type)
        return f"{self.resname[resid]} {pdb_num}"
    
    def plot_aggregate_comparison(self):
        """Create a summary plot comparing GLU vs ASN vs ALL."""
        glu_sets = {r: set(v) for r, v in self.glu_close_frames.items()}
        asn_sets = {r: set(v) for r, v in self.asn_close_frames.items()}
        any_sets = (set(self.any_glu_close_frames), set(self.any_asn_close_frames),
                    set(self.any_residue_close_frames))
        fig, ax = plt.subplots(figsize=(14, 6))
        
        frames = range(self.start_frame, self.end_frame + 1)
        
        # Create binary arrays
        any_glu = [1 if f in any_sets[0] else 0 for f in frames]
        any_asn = [1 if f in any_sets[1] else 0 for f in frames]
        any_res = [1 if f in any_sets[2] else 0 for f in frames]
        
        # Plot with offset for visibility
        ax.fill_between(frames, 0, any_glu, alpha=0.5, label='Any GLU/ASP', color='red')
        ax.fill_between(frames, -1, [-x for x in any_asn], alpha=0.5, label='Any ASN', color='blue')
        ax.fill_between(frames, 1.5, [x*0.5 + 1.5 for x in any_res], alpha=0.3, label='Any Residue', color='green')
        
        ax.set_xlabel('Frame', fontsize=12)
        ax.set_ylabel('Ion Presence', fontsize=12)
        ax.set_title(f'Aggregate Ion Proximity (≤{self.cutoff} Å)', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add statistics text
        total = self.end_frame - self.start_frame + 1
        stats_text = (f"Any GLU/ASP: {len(self.any_glu_close_frames)} frames ({len(self.any_glu_close_frames)/total*100:.1f}%)\n"
                     f"Any ASN: {len(self.any_asn_close_frames)} frames ({len(self.any_asn_close_frames)/total*100:.1f}%)\n"
                     f"Any Residue: {len(self.any_residue_close_frames)} frames ({len(self.any_residue_close_frames)/total*100:.1f}%)")
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
               fontsize=10, va='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plot_file = self.results_dir / "proximity_aggregate.png"
        plt.savefig(plot_file, dpi=300)
        plt.close()

    def plot_individual_residue_bar_chart(self):
        """Bar chart showing frame counts for each individual residue."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        total_frames = self.end_frame - self.start_frame + 1
        
        # GLU bar chart
        glu_counts = [len(self.glu_close_frames[resid]) for resid in self.glu_residues]
        glu_percentages = [(count/total_frames)*100 for count in glu_counts]
        glu_labels = [self.get_residue_label(resid, True).replace(' ', '\n') for resid in self.glu_residues]
        
        bars1 = ax1.bar(range(len(self.glu_residues)), glu_counts, color='red', alpha=0.7, edgecolor='black')
        ax1.set_xticks(range(len(self.glu_residues)))
        ax1.set_xticklabels(glu_labels)
        ax1.set_ylabel('Number of Frames', fontsize=12)
        ax1.set_title(f'Ion Proximity to GLU/ASP Residues (≤{self.cutoff} Å)', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, count, pct in zip(bars1, glu_counts, glu_percentages):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{count}\n({pct:.1f}%)',
                    ha='center', va='bottom', fontsize=10)
        
        # ASN bar chart
        asn_counts = [len(self.asn_close_frames[resid]) for resid in self.asn_residues]
        asn_percentages = [(count/total_frames)*100 for count in asn_counts]
        asn_labels = [self.get_residue_label(resid, False).replace(' ', '\n') for resid in self.asn_residues]
        
        bars2 = ax2.bar(range(len(self.asn_residues)), asn_counts, color='blue', alpha=0.7, edgecolor='black')
        ax2.set_xticks(range(len(self.asn_residues)))
        ax2.set_xticklabels(asn_labels)
        ax2.set_ylabel('Number of Frames', fontsize=12)
        ax2.set_title(f'Ion Proximity to ASN Residues (≤{self.cutoff} Å)', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, count, pct in zip(bars2, asn_counts, asn_percentages):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{count}\n({pct:.1f}%)',
                    ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plot_file = self.results_dir / "proximity_bar_individual.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_all_residues_bar_chart(self):
        """Bar chart showing all 8 residues together."""
        fig, ax = plt.subplots(figsize=(12, 7))
        
        total_frames = self.end_frame - self.start_frame + 1
        
        # Combine GLU and ASN data
        all_residues = list(self.glu_residues) + list(self.asn_residues)
        all_counts = ([len(self.glu_close_frames[resid]) for resid in self.glu_residues] +
                     [len(self.asn_close_frames[resid]) for resid in self.asn_residues])
        all_percentages = [(count/total_frames)*100 for count in all_counts]
        
        # Labels with PDB numbering and colors
        labels = ([self.get_residue_label(resid, True) for resid in self.glu_residues] +
                [self.get_residue_label(resid, False) for resid in self.asn_residues])
        colors = ['red']*len(self.glu_residues) + ['blue']*len(self.asn_residues)
        
        # Create bars
        bars = ax.bar(range(len(all_residues)), all_counts, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        
        ax.set_xticks(range(len(all_residues)))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_ylabel('Number of Frames', fontsize=12)
        ax.set_xlabel('Residue', fontsize=12)
        ax.set_title(f'Ion Proximity to All Residues (≤{self.cutoff} Å)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, count, pct in zip(bars, all_counts, all_percentages):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{count}\n({pct:.1f}%)',
                   ha='center', va='bottom', fontsize=9)
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='red', alpha=0.7, edgecolor='black', label='GLU/ASP'),
                          Patch(facecolor='blue', alpha=0.7, edgecolor='black', label='ASN')]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
        
        plt.tight_layout()
        plot_file = self.results_dir / "proximity_bar_all_residues.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_aggregate_bar_chart(self):
        """Bar chart comparing aggregate statistics."""
        fig, ax = plt.subplots(figsize=(10, 7))
        
        total_frames = self.end_frame - self.start_frame + 1
        
        categories = ['Any GLU/ASP', 'Any ASN', 'Any Residue']
        counts = [
            len(self.any_glu_close_frames),
            len(self.any_asn_close_frames),
            len(self.any_residue_close_frames)
        ]
        percentages = [(count/total_frames)*100 for count in counts]
        colors = ['red', 'blue', 'green']
        
        bars = ax.bar(categories, counts, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
        
        ax.set_ylabel('Number of Frames', fontsize=12)
        ax.set_title(f'Aggregate Ion Proximity Statistics (≤{self.cutoff} Å)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, count, pct in zip(bars, counts, percentages):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{count} frames\n({pct:.1f}%)',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # Add total frames reference line
        ax.axhline(y=total_frames, color='gray', linestyle='--', linewidth=1, alpha=0.5, label=f'Total frames ({total_frames})')
        ax.legend(loc='upper right', fontsize=10)
        
        plt.tight_layout()
        plot_file = self.results_dir / "proximity_bar_aggregate.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_percentage_comparison_bar_chart(self):
        """Bar chart showing percentages for easy comparison."""
        fig, ax = plt.subplots(figsize=(12, 7))
        
        total_frames = self.end_frame - self.start_frame + 1
        
        # All individual residues
        all_residues = list(self.glu_residues) + list(self.asn_residues)
        all_percentages = ([(len(self.glu_close_frames[resid])/total_frames)*100 for resid in self.glu_residues] +
                          [(len(self.asn_close_frames[resid])/total_frames)*100 for resid in self.asn_residues])
        
        labels = ([self.get_residue_label(resid, True) for resid in self.glu_residues] +
                [self.get_residue_label(resid, False) for resid in self.asn_residues])
        colors = ['red']*len(self.glu_residues) + ['blue']*len(self.asn_residues)
        
        bars = ax.bar(range(len(all_residues)), all_percentages, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        
        ax.set_xticks(range(len(all_residues)))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_ylabel('Percentage of Frames (%)', fontsize=12)
        ax.set_xlabel('Residue', fontsize=12)
        ax.set_title(f'Percentage of Frames with Ion Proximity (≤{self.cutoff} Å)', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add percentage labels on bars
        for bar, pct in zip(bars, all_percentages):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{pct:.1f}%',
                   ha='center', va='bottom', fontsize=9)
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='red', alpha=0.7, edgecolor='black', label='GLU/ASP'),
                          Patch(facecolor='blue', alpha=0.7, edgecolor='black', label='ASN')]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
        
        plt.tight_layout()
        plot_file = self.results_dir / "proximity_bar_percentages.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
    def load_results(self):
        """Fill the frame lists from proximity_details.json (no trajectory pass)."""
        with open(self.results_dir / "proximity_details.json") as f:
            d = json.load(f)
        self.glu_close_frames = {r: d["glu_close_frames"][str(r)] for r in self.glu_residues}
        self.asn_close_frames = {r: d["asn_close_frames"][str(r)] for r in self.asn_residues}
        self.glu_close_details = {r: {int(fr): v for fr, v in d["glu_close_details"][str(r)].items()}
                                  for r in self.glu_residues}
        self.asn_close_details = {r: {int(fr): v for fr, v in d["asn_close_details"][str(r)].items()}
                                  for r in self.asn_residues}
        self.any_glu_close_frames = d["any_glu_close_frames"]
        self.any_asn_close_frames = d["any_asn_close_frames"]
        self.any_residue_close_frames = d["any_residue_close_frames"]


def run_residue_proximity_analysis(u, glu_residues, asn_residues, start_frame, end_frame,
                                   results_dir, channel_type, cutoff=3.5,
                                   ion_selection="resname K+ K", force_rerun=False):
    """
    GirkAnalyzer's residue proximity analysis (frames with any K+ within cutoff of
    each GLU/ASP and ASN residue). Writes to results_dir/residue_proximity_<cutoff>A/:
      proximity_summary.json, proximity_details.json,
      proximity_glu_individual.png, proximity_asn_individual.png, proximity_all_residues.png,
      proximity_aggregate.png, proximity_bar_individual.png, proximity_bar_all_residues.png,
      proximity_bar_aggregate.png, proximity_bar_percentages.png
    If proximity_details.json exists the trajectory is not read again (plots are redrawn),
    unless force_rerun.
    """
    out_dir = Path(results_dir) / f"residue_proximity_{cutoff:g}A"
    out_dir.mkdir(parents=True, exist_ok=True)
    analyzer = ResidueProximityAnalysis(u, ion_selection, glu_residues, asn_residues,
                                        start_frame, end_frame, out_dir, channel_type, cutoff)
    print("\n" + "=" * 70)
    print(f"RESIDUE PROXIMITY ANALYSIS (cutoff {cutoff:g} A)")
    print("=" * 70)
    if (out_dir / "proximity_details.json").exists() and not force_rerun:
        print(f"  Using saved {out_dir / 'proximity_details.json'} (force_rerun to recompute)")
        analyzer.load_results()
    else:
        analyzer.run_analysis()
        analyzer.save_results()
    analyzer.print_results()
    analyzer.plot_individual_glu_timelines()
    analyzer.plot_individual_asn_timelines()
    analyzer.plot_all_residues_combined()
    analyzer.plot_aggregate_comparison()
    analyzer.plot_individual_residue_bar_chart()
    analyzer.plot_all_residues_bar_chart()
    analyzer.plot_aggregate_bar_chart()
    analyzer.plot_percentage_comparison_bar_chart()
    print(f"  Results and plots saved to: {out_dir}")
    return analyzer
