# GNSSentinel — Multi-GNSS Positioning with RAIM Integrity Monitoring

A from-scratch multi-constellation GNSS positioning engine (GPS + GLONASS +
Galileo) built directly from real broadcast RINEX 3 data, with classical
RAIM (Receiver Autonomous Integrity Monitoring) fault detection and an
ML-augmented layer for the multi-fault case classical RAIM is known to
struggle with.

This is real GNSS estimation-theory engineering — orbital mechanics,
weighted least squares, hypothesis testing on residuals — not a thin
wrapper around a library. The only third-party dependency doing "GNSS work"
is `georinex`, and only for the observation file and GLONASS navigation
file (its Galileo/BeiDou nav parsing turned out to be broken for this
dataset — see below). Satellite orbit computation, the position solver, and
RAIM are all implemented here.

## Why this project

A GNSS receiver gives you a position — but not, by itself, whether that
position is trustworthy. If one satellite's signal is corrupted (multipath,
RF interference, a receiver glitch, or worse), the position can be wrong
with no obvious sign. RAIM is the classical answer: use the redundancy in
having more satellites than the minimum needed, and test whether the extra
measurements are statistically consistent with each other. This project
implements that end to end, on real satellite data, with a real recovered
position error against real known ground-truth coordinates.

## Results (headline numbers, honestly reported)

- **Position accuracy:** 7–20 m against the station's real surveyed ECEF
  coordinates, using GPS+GLONASS+Galileo combined, single-frequency
  code-only positioning (no ionosphere/troposphere correction, no
  carrier-phase). This is the expected, realistic accuracy class for this
  method — not RTK/PPP-level, and not claimed to be.
- **Value of multi-GNSS over GPS-only**, measured directly on the same real
  epochs (`compare_gps_vs_multignss.py`):

  |  | mean error (m) | mean HPL (m) | mean satellites |
  |---|---|---|---|
  | GPS only | 10.26 | 8.34 | 10.5 |
  | GPS+GLONASS+Galileo | 8.94 | 6.31 | 26.2 |

  12.9% lower position error, 24.4% tighter (better) protection level, from
  2.5x the satellite count. This is the concrete, measured case for why
  multi-constellation matters here, not an assertion.
- **Horizontal Protection Level (HPL):** the classical "slope method"
  (Brown, 1992) is implemented (`gnss/raim.py::horizontal_protection_level`)
  — not just fault detection, but a bound on how far an *undetected* fault
  could push the horizontal position, at a stated false-alarm probability.
  See the docstring for the exact (disclosed) simplifications relative to
  a full aviation-grade treatment.
- **Classical RAIM:** correctly detects and excludes injected single-
  satellite faults ≥~100 m; after exclusion, position error returns to the
  clean-data baseline.
- **ML fault layer vs. classical RAIM**, evaluated on held-out real epochs
  with injected synthetic faults:

  | simultaneous faults | method    | precision | recall |
  |---|---|---|---|
  | 1 | classical RAIM | 0.57 | 0.57 |
  | 1 | ML layer       | 0.62 | 0.80 |
  | 2 | classical RAIM | 0.84 | 0.42 |
  | 2 | ML layer       | 0.51 | 0.73 |

  The honest takeaway: the ML layer catches more real faults (higher
  recall) in both cases, especially with two simultaneous faults where
  classical single-exclusion RAIM is structurally limited to ever flagging
  one satellite — but it does so at a real cost in precision (more false
  alarms). This is a genuine, reportable trade-off, not a "the ML layer
  wins" claim.

## ⚠️ Data provenance — read before presenting this anywhere

- **Real:** the observation file and GPS/GLONASS/Galileo navigation files
  are real RINEX 3 data from **OPEC**, a real IGS/Kartverket (Norwegian
  Mapping Authority) station, 2022-01-01. The station's ECEF coordinates
  used as ground truth (`OPEC_TRUE_ECEF` in `gnss/data_loader.py`) are the
  real surveyed position from the file's own header.
- **Synthetic, always disclosed where used:** injected pseudorange faults
  (`gnss/fault_injection.py`), used only because real data has no labeled
  fault ground truth to evaluate detection against — the same approach
  used in this author's other project, SentinelOps, for the same reason.
- **Excluded: BeiDou.** The bundled BeiDou navigation file was checked the
  same way GLONASS's bug was found — predicting a satellite's position
  forward from one real broadcast and comparing it to the *next* real
  broadcast for the same satellite, which must closely agree for real,
  correct data. BeiDou fails this by thousands of km; GPS, GLONASS, and
  Galileo from the same file/station all pass it to a few meters. Given a
  filename hint ("_croped" in an earlier version of the source test
  fixture this data was drawn from), this looks like a corrupted/modified
  test file, not a bug in this project's BeiDou code — `gnss/keplerian.py`
  still implements BeiDou's Keplerian + GEO/IGSO special-case math
  correctly and is unit-tested; it's simply not fed data through the
  active pipeline (`ACTIVE_SYSTEMS` in `gnss/constants.py`). Plugging in a
  verified-clean BeiDou nav file needs no code changes.

## Two real bugs found and fixed here (and how)

Both were caught the same way: by predicting a satellite's position
forward from one real broadcast ephemeris and checking it against the
*next* real broadcast for the same satellite — a self-consistency check
that needs no ground truth and no ML, just physics.

1. **GLONASS: missing Coriolis/centrifugal terms.** GLONASS ephemeris
   propagation requires numerically integrating the satellite's equations
   of motion — but the ICD's version of that equation is written in the
   *rotating* ECEF frame, not an inertial one, and this first draft
   integrated only the two-body gravity + J2 oblateness terms. Error over
   30 minutes: hundreds of km. Fixed by adding the `ω²x`/`ω²y` centrifugal
   and `2ω·v` Coriolis terms (`gnss/glonass.py`). After the fix: 1–3 m
   over the same interval. A reversibility check (forward + backward
   integration returning to the start) had passed the whole time — that
   only validates the integrator's arithmetic, not the physics model, and
   didn't catch this.
2. **BeiDou GEO/IGSO satellites need a different final rotation.** A
   PRN-based exclusion list for "GEO satellites needing special handling"
   was built from an outdated BDS-2 PRN assignment and missed a real
   geosynchronous satellite under a newer PRN, silently computing it with
   the ordinary MEO formula (~8,000 km error). Fixed by detecting
   geosynchronous orbits from the *computed semi-major axis* instead of a
   PRN list, and implementing the BDS-SIS-ICD's actual GEO/IGSO procedure
   (`gnss/keplerian.py`). (This code path is validated but currently
   unused, per the BeiDou data-quality issue above.)

## Architecture

| Module | What it does |
|---|---|
| `gnss/keplerian.py` | GPS/Galileo/BeiDou satellite position from Keplerian broadcast ephemeris (IS-GPS-200 algorithm), including BeiDou GEO/IGSO special case |
| `gnss/glonass.py` | GLONASS satellite position via RK4 numerical integration (different physics — GLONASS broadcasts state vectors, not orbital elements) |
| `gnss/rinex_nav_parser.py` | Direct RINEX 3 nav-message parser for G/E/C (georinex silently returns all-NaN for this dataset's Galileo/BeiDou files) |
| `gnss/time_systems.py` | GPST/UTC/BDT conversions needed to combine systems with different broadcast time references |
| `gnss/pipeline.py` | Per-epoch orchestration: light-time iteration, Sagnac (Earth-rotation) correction, ties orbit computation to the solver |
| `gnss/positioning.py` | Multi-system weighted least-squares solver (position + one clock offset per constellation), elevation-based weighting |
| `gnss/raim.py` | Classical chi-square RAIM, single-fault detection and exclusion, and Horizontal Protection Level (slope method) |
| `gnss/ml_raim.py` | Logistic-regression fault-probability layer (features: normalized residual, elevation, C/N0, redundancy) |
| `gnss/fault_injection.py` | Synthetic fault injection for evaluation (clearly disclosed, not passed off as real) |

## Quickstart

```bash
pip install -r requirements.txt

# CLI demo (5 minutes of real data, with synthetic fault injection):
python run_demo.py --start 06:00:00 --minutes 5 --inject

# train (or retrain) the ML fault layer:
python train_ml_raim.py

# classical vs ML comparison table (the numbers in "Results" above):
python compare_raim_vs_ml.py

# GPS-only vs multi-GNSS comparison (the other table in "Results"):
python compare_gps_vs_multignss.py

# interactive dashboard:
streamlit run dashboard.py

# tests:
pytest tests/ -v
```

## Tests

17 tests, including the exact regression tests for both bugs above
(`tests/test_glonass.py::test_acceleration_includes_coriolis_and_centrifugal_terms`,
`tests/test_keplerian.py::test_consecutive_*_broadcasts_are_self_consistent`),
synthetic noiseless-recovery tests for the WLS solver (recovers exact
position and per-system clock offsets to numerical precision), RAIM
fault-injection/exclusion tests, and HPL sanity checks (positive/finite,
grows with worse geometry).

## Master's-application framing note

This project is deliberately built as classical GNSS engineering (orbital
mechanics, weighted least squares, hypothesis testing) with a lighter,
honestly-evaluated ML layer on top — not an "AI wrapper." If asked in an
interview: the mathematics in `keplerian.py`, `glonass.py`, `positioning.py`,
and `raim.py` is standard estimation theory, implemented and debugged by
hand against real data; Claude was used as an AI pair-programmer throughout
(writing code from specified requirements, which this author then ran,
tested against real ground truth, and directed the debugging of — including
finding both bugs above by designing the self-consistency checks that
caught them). That's a legitimate, disclosable way to describe the
development process.
