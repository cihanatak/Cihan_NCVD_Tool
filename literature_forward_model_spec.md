# Literature-Based Forward Model Specification

## Purpose

This document fixes a thesis-compatible, literature-based definition of the forward
model used to generate `BAP1/CAP1` and `BAP2/CAP2` from a simulated histological
nerve bundle.

The goal is not to claim that the lost original PNBA equations have been recovered
exactly. The goal is to keep the implementation aligned with the thesis workflow:

`histology -> CAP pair -> convolution / FFT -> NCVD`

while making each modeling choice explicit and supportable from primary sources.

## Why this is thesis-compatible

The thesis describes:

- a circular-fiber histological bundle model,
- user-defined bundle radius, axon count, and myelinated/unmyelinated proportions,
- generation of `BAP1` and `BAP2` from the same bundle at different distances,
- and recovery of `SIHD/NCVD` from the two BAP signals using convolution and FFT.

The thesis does not present a full cable-equation or Hodgkin-Huxley-per-fiber
implementation. Therefore, a reduced but physiology-grounded forward model is
compatible with the thesis, as long as:

- myelinated and unmyelinated fibers are explicitly distinguished,
- diameter and conduction velocity are linked by physiological rules,
- CAP signals are generated as delayed single-fiber contributions from the same
  bundle,
- and the final inverse step remains the two-CAP convolution / frequency-domain
  NCVD estimation described in the thesis.

## Selected literature basis

### 1. Histological composition

- Rat sciatic bundle composition and axon-type counts:
  [Schmalbruch, 1986](https://pubmed.ncbi.nlm.nih.gov/3706794/)
- Thesis fiber-diameter and conduction-velocity ranges:
  [Cihan_Tez.pdf](G:/NCVD_Tez/NCVD_Çalışmalar/Cihan_Tez.pdf), Table 3.1

Implementation rule:

- bundle geometry is circular
- fibers are modeled as circles in cross-section
- users specify bundle radius, total axon count, and `p_A / p_C`
- diameters are sampled from physiologically bounded distributions

### 2. Diameter-to-velocity relation

- Theoretical effect of fiber size and myelin:
  [Rushton, 1951](https://pmc.ncbi.nlm.nih.gov/articles/PMC1392008/)
- Experimental relation for myelinated fibers:
  [Ritchie, 1982](https://pubmed.ncbi.nlm.nih.gov/6131421/)

Implementation rule:

- myelinated fibers follow a Hursh/Rushton-style near-linear diameter-to-velocity
  relation anchored to the thesis Table 3.1 ranges
- unmyelinated fibers are constrained to the low-velocity C-fiber range described
  in the thesis and peripheral nerve literature

### 3. Single-fiber action-potential waveform

- Classical membrane action potential model:
  [Hodgkin and Huxley, 1952](https://pubmed.ncbi.nlm.nih.gov/12991237/)
- Myelinated action-potential basis for future extension:
  [Frankenhaeuser and Huxley, 1964](https://pmc.ncbi.nlm.nih.gov/articles/PMC1368893/)

Implementation rule:

- the current code uses an HH-generated membrane spike as the physiological basis
- a recording template is derived from that spike for bundle-level CAP synthesis
- this is a reduced observation model, not a full double-cable or node-by-node
  spatial propagation model

### 4. CAP forward model

- CAP as a weighted sum of delayed single-fiber action potentials:
  [Cummins et al., 1979](https://pubmed.ncbi.nlm.nih.gov/87308/)

Implementation rule:

- for each fiber `i`, define:
  - conduction velocity `v_i`
  - amplitude weight `A_i`
  - single-fiber template `s_i(t)`
- then:

`CAP_d(t) = sum_i A_i * s_i(t - tau_i(d))`

where:

- `d` is stimulus distance
- `tau_i(d) = t0 + d / v_i`

### 5. Two-CAP NCVD recovery

- Frequency-domain DCV / NCVD estimation from two CAPs:
  [Hirose et al., 1986](https://pubmed.ncbi.nlm.nih.gov/2417820/)
- Sampled CAP deconvolution / delay-sequence formulation:
  [Gu et al., 1996](https://pubmed.ncbi.nlm.nih.gov/9216155/)

Implementation rule:

- `CAP1` and `CAP2` are generated from the same bundle
- their distance difference is known
- the recovered delay/latency sequence is mapped back to velocity space to obtain
  NCVD

## Practical modeling choices for this project

The current implementation should be described as:

- thesis-compatible
- literature-informed
- reduced biophysical forward modeling

It should not be described as:

- exact recovery of the lost PNBA code
- full cable-equation modeling of every axon
- complete Hodgkin-Huxley simulation at every node and internode

## What is currently implemented

- literature-based histological bundle generation
- explicit myelinated/unmyelinated proportions
- diameter-based velocity assignment
- HH-based single-fiber recording template generation
- CAP synthesis at two stimulation distances
- two-CAP NCVD recovery

## What remains optional future work

- separate myelinated and unmyelinated single-fiber waveform families
- node/internode geometry for myelinated fibers
- extracellular lead-field weighting based on recording geometry
- full double-cable or MRG-style myelinated axon modeling

## Recommended wording for the article

Use wording like:

"A literature-informed forward model consistent with the thesis workflow was used
to generate a histological peripheral nerve bundle, synthesize two compound action
potentials at different stimulation distances, and recover the nerve conduction
velocity distribution from the CAP pair."

Avoid wording like:

"The original PNBA code and all underlying biophysical equations were exactly
reproduced."
