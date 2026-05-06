# Joint LPV Karimi–Krob Residual Robust Synthesis

MATLAB implementation of a joint Linear-Parameter-Varying (LPV) frequency-domain LMI synthesis for a residual robustifying controller (`Krob`) for Series Elastic Actuators (SEAs) under Calanca-style model-based compensation.

The synthesis is **data-driven** (uses FRF data, no parametric closed-loop model is assumed) and follows **Path A**: `Krob` is designed as a *residual protector* against compensation mismatch, not as a behavior shaper. Robust stability against multiplicative compensation residuals is enforced by a small-gain LMI channel.

---

## What this code does

Given FRF measurements of an SEA at multiple scheduling vertices `ρ ∈ {ρ_1, …, ρ_N}` (typically reflecting load-inertia variation), the script:

1. Identifies a parametric SEA model (`Jm, Bm, Ks, Jl(ρ), Bl(ρ)`).
2. Constructs an *expected* compensated plant `H_rec` and an *implemented* compensated plant `H_meas` (using intentionally mismatched compensation parameters `id_comp`).
3. Computes the multiplicative residual `Δ_m = H_meas / H_rec − 1` and a frequency-dependent uncertainty envelope `W_Δ = safety · max_i |Δ_m^(i)|`.
4. Solves a **single joint SDP** for per-vertex controller parameters `θ^(i) ∈ ℝ³` and a shared performance level `γ`, with four LMI channels:
   - `|W_S · S| ≤ γ` — sensitivity shaping
   - `|W_u · F₁ · S| ≤ γ` — control effort
   - `|W_T · T| ≤ γ` — HF complementary sensitivity rolloff
   - `|W_Δ · T| ≤ γ_RS` — small-gain robust stability against `Δ_m`
5. Enforces **closed-loop Hurwitz stability** at every synthesis vertex via a common-Lyapunov LMI in a P–K alternation loop.
6. Validates the synthesized controller on **held-out vertices** via barycentric LPV interpolation `θ(ρ) = ∑ α_i(ρ) θ^(i)`.
7. Generates a 4×4 diagnostic figure and a transfer-function summary file.

---

## Theory summary

### Plant and compensation

The two-mass SEA with motor-side and load-side dynamics is compensated by a Calanca-style block that injects model-based feedback to flatten the closed-loop torque transfer function. The compensated (*residual*) plant satisfies

```
H(s) = G_τ(s) / (1 − α(s))
```

where `α(s)` is the compensation injection. With perfect parameters, `H` collapses to a clean second-order target. With mismatched parameters, `H_meas ≠ H_rec`, and the multiplicative residual is

```
Δ_m(jω) = H_meas(jω) / H_rec(jω) − 1.
```

### Karimi LMI synthesis (data-driven, frequency-domain)

The controller has fixed-denominator structure `F₁(s) = N₁(s) / D_c(s)` with `N₁(s) = a₀ + a₁ s + a₂ s²` and user-chosen `D_c(s)` (poles in `cfg.Dc_poles`). Around a current iterate `θ_c`, each frequency-wise quadratic constraint `|W · H(θ)|² ≤ γ² |Φ(θ)|²` is convexified by replacing `|Φ(θ)|²` with its tangent linearization `2 Re(Φ_c* · Φ(θ)) − |Φ_c|²` (Karimi's iterative scheme). This is wrapped in a bisection on `γ` and a trust-region update on `θ`.

### Joint LPV with shared `γ`

All vertices `ρ_i` are stacked in one SDP with per-vertex `θ^(i)` decision variables and a **single shared** `γ`. This prevents vertex bias: no single vertex can drive `γ` down at the cost of degrading another.

### Path A: residual robust stability

The fourth LMI channel enforces

```
|W_Δ(jω) · T_r(jω)| < 1   ∀ω, ∀ρ ⇒ γ_RS < 1
```

i.e. the small-gain theorem against the multiplicative compensation residual. Achieving `γ_RS < 1` certifies that `Krob` preserves stability for **any** compensation parameter perturbation within the `W_Δ` envelope.

### P–K alternation for closed-loop Hurwitz

The K-step (Karimi LMI) is augmented with an affine Lyapunov constraint `A_cl(θ)ᵀ P + P A_cl(θ) ≼ −εI` using a fixed `P` from the previous P-step. The P-step solves a common Lyapunov LMI for fixed `θ`. The closed-loop is realized in a **6-state reduced coordinates** (`θ_e = θ_m − θ_l`) to remove uncontrollable rigid-body modes that would otherwise make strict Lyapunov LMIs infeasible.

---

## Requirements

- **MATLAB** R2020a or newer
- **YALMIP** (any recent release) — [yalmip.github.io](https://yalmip.github.io)
- **MOSEK** (recommended) or **SDPT3** as the SDP solver

`lsqnonlin` from the Optimization Toolbox is used for system identification.

---

## Usage

Clone or download the repository, add YALMIP and MOSEK to your MATLAB path, then run:

```matlab
main_krob_synthesis_pk_subplot_export
```

The script is self-contained and runs the full pipeline end-to-end with default settings. Outputs:

| File / directory | Description |
|---|---|
| `krob_results.mat` | All synthesis variables, identified parameters, certificates, held-out validation. |
| `krob_results.png` | Combined 4×4 diagnostic figure (sensitivity, complementary sens., effort, residual envelope, robust-stability margin, held-out). |
| `krob_results_subplots/` | Each of the 16 diagnostic panels exported as a standalone 300-DPI PNG (e.g. `01_sensitivity_magnitude.png`, `12_robust_stability_margin.png`). Useful for paper figures. |
| `krob_Gn_comparison.png` | Compensated-only vs. compensated+Krob closed-loop magnitude/phase (compact 2-panel figure). |
| `krob_Gn_subplots/` | The two `G_n` panels exported individually (`01_Gn_magnitude.png`, `02_Gn_phase.png`). |
| `tf_summary.txt` | Per-vertex `F₁(s)` polynomials, certificates, held-out validation summary. |

Typical runtime: ~30–60 s on a modern laptop with MOSEK, depending on `cfg.freq_lmi` size and `cfg.pk.n_outer`.

---

## Configuration parameters

All parameters are set in the `config()` function near the top of the file. Key knobs:

### Plant and scheduling

| Parameter | Description |
|---|---|
| `cfg.true.{Jm, Bm, Ks, Jl_nom, Bl_nom}` | Ground-truth plant parameters used to *generate* the synthetic FRF data (replace with your measured FRF in real use). |
| `cfg.rho_vertices` | Synthesis vertices for the LPV scheduling parameter `ρ` (e.g. load-inertia ratio). |
| `cfg.rho_heldout` | Held-out vertices for validation, typically between synthesis vertices. |
| `cfg.freq_id` | Frequency grid for FRF data and identification. |
| `cfg.freq_lmi` | Subsampled frequency grid used in the LMI (smaller = faster, coarser). |
| `cfg.noise_std` | Multiplicative noise level on the synthetic FRF data. |

### Controller structure

| Parameter | Description |
|---|---|
| `cfg.Dc_poles` | Poles of the fixed denominator `D_c(s)`. The numerator coefficients `(a₀, a₁, a₂)` are the LMI decision variables. |
| `cfg.init.omega_c` | Crossover frequency for the initial lead controller (only used if `cfg.pk.use_init_zero = false`). |

### Performance weights

Each weight has the form `(s/M + ω_b) / (s + ω_b·ε)` (or its high-pass counterpart for `W_T`, `W_u`).

| Parameter | Role |
|---|---|
| `cfg.W_S`  | Low-frequency sensitivity bound (DC gain ≈ `1/(M·ε)`). |
| `cfg.W_u`  | High-frequency control-effort bound on `F₁`. |
| `cfg.W_T`  | High-frequency rolloff bound on the complementary sensitivity `T`. |

### Compensation mismatch (Path A)

| Parameter | Description |
|---|---|
| `cfg.comp_mismatch_pct.Jm`, `.Bm`, `.Bl` | Scalar mismatch percentages applied to the compensation parameters. `Bm` and `Bl` should be `≤ 0` (positive overestimation is destabilizing). |
| `cfg.comp_mismatch_pct.Jl` | Scalar **or** per-vertex vector (length = `n_vertices`). Per-vertex values capture additional mismatch *on top of* the LPV-scheduled nominal range. |
| `cfg.WDelta_safety` | Safety multiplier on the residual envelope `W_Δ`. |

### Synthesis loop

| Parameter | Description |
|---|---|
| `cfg.n_outer`     | Karimi inner outer iterations per K-step. |
| `cfg.n_bisect`    | Bisection steps on `γ` per outer iteration. |
| `cfg.gamma_tol`   | Bisection tolerance. |
| `cfg.tr_init_frac`, `cfg.tr_grow`, `cfg.tr_shrink`, `cfg.tr_min` | Trust-region update parameters. |
| `cfg.theta_sim_lambda` | Tikhonov-style penalty encouraging similar `θ` across adjacent vertices (set very small by default). |

### P–K alternation

| Parameter | Description |
|---|---|
| `cfg.pk.n_outer`     | Maximum P–K outer iterations. |
| `cfg.pk.eps_lyap`    | Lyapunov decay margin. |
| `cfg.pk.eps_P`       | `P ≽ ε_P · I` positivity margin. |
| `cfg.pk.eps_retry`   | Sequence of progressively relaxed `ε_lyap` values used by the P-step if the strictest one is infeasible. |
| `cfg.pk.use_init_zero` | If `true`, start from `θ = 0` (debug; closed loop must already be Hurwitz, which it is **not** under Calanca compensation alone). |

---

## Pipeline (high-level)

```
FRF data  ──▶  System ID  ──▶  Apply mismatch  ──▶  H_rec, H_meas
                                                          │
                                                          ▼
                                                   Δ_m, W_Δ envelope
                                                          │
                                                          ▼
              ┌───────────────────────────────────────────┘
              │
              ▼
     P–K alternation:
       K-step (Karimi LMI, 4 channels + Lyapunov-LMI for Hurwitz)
       P-step (common Lyapunov LMI, fixed θ)
              │
              ▼
     Joint θ^(i), γ, γ_S, γ_u, γ_T, γ_RS
              │
              ▼
     Held-out validation (barycentric LPV interpolation)
              │
              ▼
     Diagnostics + summary
```

---

## Output interpretation

After running, check the console output:

- **`gamma_RS < 1`** — robust stability against compensation mismatch is **certified** by the small-gain theorem.
- **`gamma_RS ≥ 1`** — `W_Δ` is too aggressive for the current controller structure; either reduce mismatch, increase `W_Δ` budget (relax other channels), or enrich `D_c(s)`.
- **`max Re(eig) < 0`** at every synthesis vertex — closed-loop Hurwitz verified post-synthesis.
- **Held-out `γ` values close to training `γ`** — the LPV interpolation transports the synthesis result to off-vertex `ρ` cleanly.

---

## File structure

```
.
├── main_krob_synthesis_pk_subplot_export.m   # Single-file implementation (run this)
├── README.md                                 # This file
├── krob_results.mat                          # Generated after first run
├── krob_results.png                          # Combined 4×4 diagnostic
├── krob_results_subplots/                    # 16 individual panels (300 DPI)
├── krob_Gn_comparison.png                    # Compact G_n comparison
├── krob_Gn_subplots/                         # 2 individual G_n panels
└── tf_summary.txt                            # Synthesis summary
```

---

## Notes on Path A vs. behavior shaping

This implementation deliberately positions `Krob` as a **residual protector**: the closed-loop target shape is set by the upstream Calanca compensation, and `Krob` only adds a robustness margin against compensation imperfection. This is the conservative choice and avoids the common pitfall where the robustifying controller silently undoes the model-based work it was meant to protect. If full closed-loop reshaping is desired, replace the `H_rec` target in the LMI channels with the desired reference shape and increase the `W_S` budget accordingly.
