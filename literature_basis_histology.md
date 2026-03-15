# Literature Basis for Histology Reconstruction

This note records the main literature-driven choices currently used for the histological
bundle model in the rebuilt thesis code.

## Main sources informing the current profile

- Rat sciatic nerve fiber composition:
  Schmalbruch H. *Fiber composition of the rat sciatic nerve.* Anat Rec. 1986.
- Peripheral nerve mean myelinated and unmyelinated fiber areas:
  Winn HR, et al. *Rat peripheral nerve contains distinct classes of sensory neurons.*
  J Comp Neurol. 1985.
- Myelinated fiber diameter / conduction relation:
  Waxman SG. *Determinants of conduction velocity in myelinated nerve fibers.* Muscle Nerve. 1980.
- Classical action-potential biophysics:
  Hodgkin AL, Huxley AF. J Physiol. 1952.

## How those sources are currently reflected in code

- Myelinated fibers are generated as a three-class mixture:
  - small
  - medium
  - large
- Unmyelinated fibers are generated around a narrow small-diameter mode centered near
  the equivalent diameter implied by reported unmyelinated fiber area.
- Myelinated fiber velocity uses a Hursh-like diameter relation consistent with the
  thesis Table 3.1 ranges.
- Unmyelinated fiber velocity is kept in a much lower range.
- Unmyelinated extracellular contribution is down-weighted in the forward CAP model,
  because the recorded compound response is dominated by larger myelinated fibers.

## Important limitation

These values are literature-based calibrations, not yet a claim of exact identity with
the lost original PNBA code from the thesis. Further tuning is still required so that:

- simulated histology,
- simulated CAP signals,
- and recovered NCVD

match the thesis outputs more closely.
