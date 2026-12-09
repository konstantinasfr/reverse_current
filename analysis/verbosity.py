"""
Console verbosity switch shared by the analysis modules.

VERBOSE = False (default): only summaries are printed (number of permeations,
means, where results were saved). main.py --verbose sets it to True, which
also prints the per-ion tables (every permeation event, every ion's cavity
occupancy). The saved files are the same either way.
"""
VERBOSE = False
