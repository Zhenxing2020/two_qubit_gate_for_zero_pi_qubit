# Single-qubit X-gate error budget

This directory contains the leakage-inclusive error budget for the **older
parameter rows** of the two starred single-qubit gates. The current manuscript
Table II still prints these older detunings, but its revised fidelities come
from August 2026 reoptimized pulses. See `table_ii_reconciliation.md` before
using these bars as a breakdown of the current table values. The pulse
parameters in this budget are fixed:

- `n_phi`: Table II row `(t_g, A_1, A_2, delta_1, delta_2) =`
  `(180.006237 ns, 0.211080, 0.084566, 0.335734 GHz, 0.360590 GHz)`,
  with 160 retained states selected from the lowest 300.
- `n_theta`: Table II row `(t_g, A_1, A_2, delta_1, delta_2) =`
  `(25.020473 ns, 0.180208, 0.046132, -0.003789 GHz, 0.001544 GHz)`,
  with 157 retained states selected from the lowest 300.

The four plotted cases are the two gates at `T1 = Tphi = 30 us` and `300 us`.
The bar colors and marks match the CZ error-budget figure:

- red: coherent leakage-inclusive error;
- orange: excess logical dephasing error;
- purple: excess logical decay error;
- teal: excess combined nonlogical decay and dephasing error;
- short black mark: full-model error;
- blue dotted mark: full-noise idle error after removing deterministic idle
  phase by comparing with the corresponding coherent idle evolution.

Logical states are `{0, 2}`.  Collapse operators are classified by their bare
single-qubit state before construction: a decay belongs to the logical group
when its source is 0 or 2, and a dephasing projector belongs to the logical
group when its state is 0 or 2.  All rates retain their nominal values; runs
only switch whole groups on or off.  Relaxation is calibrated on `9->4` for
the `n_phi` model and `7->4` for the `n_theta` model.  Dephasing is calibrated
to the `0<->2` coherence using the saved sweet-spot flux-curvature ratios.

Fidelity uses the trace-decreasing, leakage-inclusive average channel formula
without renormalization.  The driven X gates are scored directly against X,
as in the paper; no extra phase correction is fitted.  The grouped sparse
Lindblad matrices used by the runner are algebraically identical to the sum of
the original rank-one collapse-operator dissipators.

Key outputs after completion:

- `xgate_error_budget.csv`: one row per simulation;
- `additivity_checks.csv`: additive estimates and full-model mismatches;
- `xgate_error_budget_four_cases.png` and `.pdf` (also saved as
  `xgate_error_budget_side_by_side.*`): one-row, two-column comparison with
  separate `n_phi` and `n_theta` scales and one shared legend;
- `xgate_error_budget_n_phi.png` and `.pdf`: `n_phi` figure with its own scale
  and separate nonlogical decay/dephasing segments;
- `xgate_error_budget_n_theta.png` and `.pdf`: `n_theta` figure with its own
  scale and separate nonlogical decay/dephasing segments;
- `xgate_error_budget_n_theta_nonlogical_split.csv`: the separate `n_theta`
  contributions and the raw full-model and idle errors used for the chart;
- `xgate_error_budget_n_phi_nonlogical_split.png`, `.pdf`, and `.csv`: the
  `n_phi` budget with nonlogical decay and dephasing shown separately, plus
  the values used to make that plot;
- `summary.txt`: concise numerical summary;
- `channels/`: projected logical superoperators and coherent projected gates;
- `rows/` and `logs/`: resumable point results and logs;
- `status.json`: current campaign progress.

Validation notes for the completed 36-point campaign:

- The selected-basis coherent errors are `0.00344174` for `n_phi` and
  `0.00242562` for `n_theta`. A separate full 1000-state coherent calculation
  gives `0.00340503` for `n_phi`, reproducing Table II's `99.659%` coherent
  fidelity to the reported precision. The selected 160-state value rounds to
  `99.656%`, so it should not be called an exact reproduction of that entry.
- At `T=30 us`, the calculated full errors are `0.04082688` (`n_phi`) and
  `0.00286329` (`n_theta`). The latter agrees with Table II's `F_open=99.713%`;
  the former is larger than the error `0.03817` inferred from Table II's
  `F_open=96.183%`. The August archive shows that the table's revised
  fidelities were computed for different reoptimized pulse parameters; the
  agreement in `n_theta` is only at the table's reported precision. An
  independent check of the August `n_phi` pulse gave `F=95.918661%`, still
  below the archived Table II value `96.182808%`. The parameter mismatch is
  real but does not explain the noisy-fidelity gap; see
  `table_ii_reconciliation.md` for the ongoing solver/model check.
- The `n_phi` logical-decay group has one transition with rate
  `1.64e-32 ns^-1` at `T=30 us`, so its physical contribution is negligible.
  Its reported excess error of `-3.79e-5`, and the slightly negative isolated
  nonlogical-dephasing excess at `T=300 us`, are solver differences at the
  small-error scale. Keep the raw CSV values for reproducibility; do not
  interpret these negative excesses as a physical improvement.

The split `n_phi` figure uses the effectively zero-noise logical-decay run as
the common noisy-solver reference. This removes a `3.7862e-5` discrepancy
between the noisy and coherent solvers without changing any simulated
channels. The isolated nonlogical decay and dephasing excesses are respectively
`0.03533393` and `0.00007444` at `T=30 us`, and `0.00361987` and
`0.00000746` at `T=300 us`. Their sum differs from the combined nonlogical
run by `-3.52e-6` and `-5.09e-8`, respectively. The split figure shifts the
full-model mark by the same solver baseline difference; the original raw
full-model values remain in `xgate_error_budget.csv`.

Run or resume with:

```bash
/home/eweissler/anaconda3/envs/zp2q/bin/python3.11 \
  xgate/scripts/run_xgate_error_budget_campaign.py \
  --concurrency 4 --workers 4
```
