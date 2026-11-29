Synthetic two-CAP example for NCVD Tool

synthetic_two_cap_example_4cm.csv / .xlsx hold one simulated pair of compound
action potentials (columns: time, cap1, cap2; time in ms, 0.02 ms steps).
The pair is noise-free output of this repository's forward model and contains
no laboratory recording.

It was made with an earlier state of the code, with the rat sciatic reference
settings of scripts/run_rat_sciatic_reference.ps1 (8000 fibres, bundle radius
650 um, near distance 0 cm, far distance 4 cm, seed 42). The present code with
the same settings gives a similar but not identical pair (correlation of the
near CAPs 0.95), so regenerate the pair if you need one that matches the
current code exactly.

Input mode: standard
Time unit: ms
Distance to enter in the program: 4 cm
