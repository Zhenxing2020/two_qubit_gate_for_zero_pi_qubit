# Single-qubit X-gate error budget handoff

This folder contains the completed 36-run leakage-inclusive error budget for the two starred X gates at T1 = Tphi = 30 and 300 microseconds. It includes raw per-run CSVs, projected channels, summary tables, ready-made figures, plotting scripts, the numerical runner, and its saved input spectrum and dephasing data.

Start with `repo/xgate/data/xgate_error_budget/README.md` for definitions and `repo/xgate/data/xgate_error_budget/table_ii_reconciliation.md` for the manuscript discrepancy. The budget uses the older pulse parameters printed in Table II. The current Table II and Fig. 5 fidelities came from later August reoptimized pulses. An independent noisy calculation with the August n_phi pulse still differs from the archived Table II value, so the budget bars must not be presented as a decomposition of that archived fidelity. The August checks are kept separately in `repo/xgate/data/xgate_error_budget_august_reoptimized/`.

## Recreate the figures from saved results

From a writable directory, run `/data/single_qubit_gate_error_budget/replot.sh` (or the equivalent path to this bundle). It reads `repo/xgate/data/xgate_error_budget/xgate_error_budget.csv` and regenerates the side-by-side, n_phi, n_theta, and split n_phi figures in `./xgate_error_budget_replotted/`. Set `OUTPUT_DIR` to choose another destination. Existing figures are included for immediate use. The plots need Python with NumPy, pandas, and Matplotlib.

## Rerun the numerical budget

From a writable directory, run `/data/single_qubit_gate_error_budget/rerun_numerics.sh` (or the equivalent path to this bundle). It writes a new, separate `./xgate_error_budget_recomputed/` folder, preserving the supplied results. Set `OUTPUT_DIR` to choose another destination. The campaign uses the bundled input files in `repo/input/3ncut_one_zeropi/` and `repo/data/data_flux_derivative_q0_eval_500.npz`. The numerical environment also needs QuTiP 4, SciPy, scqubits, pandas, NumPy, and joblib. On Hal the default Python binary is `/home/eweissler/anaconda3/envs/zp2q/bin/python3.11`; set `PYTHON_BIN` to use another environment. The full campaign is computationally expensive.

The two source plotting programs are `repo/xgate/scripts/plot_xgate_error_budget_four_cases.py` and `repo/xgate/scripts/plot_xgate_n_phi_nonlogical_split.py`. The numerical programs are `run_xgate_error_budget_campaign.py` and `xgate_error_budget_point.py` in the same folder, with `repo/utils_2Q_gate_zp.py` as their helper library. The `check_xgate_phi_*` scripts are diagnostic checks. The files are a snapshot of the current working scripts, including uncommitted work in the repository.
