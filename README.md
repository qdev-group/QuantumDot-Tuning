# Data for "Physical Learning for Autonomous Tuning of Spin Qubits in Electrostatically Defined Quantum Dots"

Data and plotting code behind Figs. 2–5 of:

> L. Gaytan, B. Lloyd, P. Kliewer, C. Wilburn, L. D. Carr, A. N. McCaughan, S. M. Buckley and M. Singh,
> "Physical Learning for Autonomous Tuning of Spin Qubits in Electrostatically Defined Quantum Dots,"
> submitted to *IEEE Transactions on Quantum Engineering* (2026).

All results come from a two-sided multiplexed gradient descent (MGD) controller running on an FPGA,
in a closed loop with an emulated double quantum dot (hardware in the loop). Each iteration takes two
1 ms measurements, so one iteration corresponds to 2 ms.

## Reproducing the figures

```
pip install -r requirements.txt
python figures/fig2_scaling.py
python figures/fig3_noise_sweep.py
python figures/fig4_drift.py
python figures/fig5_jumps.py
```

Each script runs on its own, from any folder: it reads its data from `data/` and writes a `.pdf` and a
`.png` of its figure to `paper_figures/`.

## What is in `data/`

| Figure | Folder | Files | Contents |
|---|---|---|---|
| Fig. 2 (a) | `drift/` | `drift_log_*_n11_*_rate0.03_trial1.npz` | acquisition trajectory shown in panel (a) |
| Fig. 2 (b)–(d) | `scaling/` | `board_scaling_eps500uV_n11_snr16.7.npz` | iterations to converge on the FPGA vs number of gates and κ |
| Fig. 3 | `noise/` | `hil_sweep_eps500uV_n{9,10,11}_2s_acquire.npz` | convergence and time in tolerance vs SNR for n = 9, 10, 11 |
| Fig. 4 | `drift/` | `drift_log_*_rate{0.03,0.1,0.3}_trial1.npz`, `drift_sweep_*.npz` | drift-tracking time series and summary statistics |
| Fig. 5 | `jumps/` | `pulse_log_jumps_abs_*_trial1.npz`, `pulse_jumps_abs_*.npz` | charge-jump recovery time series and summary statistics |

All files are NumPy `.npz` archives; open them with `numpy.load(path)`. File names give the probe
amplitude (`eps500uV` = ε = 0.5 mV), the learning-rate shift `n`, the amplitude SNR, the drift rate in mV/s
and the trial number.

### Main arrays

**Time-series logs** (`drift_log_*.npz`, `pulse_log_*.npz`), one row per iteration:

| Array | Meaning |
|---|---|
| `base_virtual` | baseline virtual-gate voltages V̂₁, V̂₂ (mV) |
| `opt_virtual` / `target_virtual` | target (optimal) virtual-gate voltages (mV) |
| `base_gates` | physical gate voltages, all gates (mV), drift logs only |
| `measured_adc` | the two noisy cost measurements of each iteration (ADC units) |
| `dt` | time per measurement (s) |
| `n`, `eps_uv`, `snr`, `gamma` | learning-rate shift, probe amplitude (µV), SNR, gate-coupling length |
| `drift_start` | iteration at which the target starts to drift |

**Drift summaries** (`drift_sweep_*.npz`): `rates_mv_per_s`, `thresholds_uv` (tolerances, µV),
`eff` (% of time within each tolerance, rate × trial × tolerance), `lag_uv` and `rms_uv` (rate × trial).

**Jump summaries** (`pulse_jumps_*.npz`): `jumps_mv` (jump sizes), `settle` (iterations to return within
tolerance), `eff`, `rms_uv`.

**Noise sweep** (`hil_sweep_*.npz`): `snr` (amplitude SNR of each point), `acquired_iter` (iterations to
converge, SNR × trial; negative = did not converge), `pct_in_tol` (% of scored time within tolerance),
`rms_uv`, `tol_uv`.

**Scaling** (`board_scaling_*.npz`): `N` (number of gates), `kappa`,
`iters` (iterations to converge, N × κ × trial), `done` (converged flag), `max_iters` (iteration limit).

## Code

`figures/` holds one plotting script per figure; `paper_style.py` sets the shared style and output folder.
The scripts only read and plot the measured data in `data/`; they run no simulations.

## License

[License to be chosen by the authors, e.g. CC BY 4.0 for the data and MIT for the code.]

## Contact

[Corresponding author, email]
