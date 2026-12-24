# Audit report on the original notebook project (2026-12-24)

This read-only audit was done before the rebuild. It is kept unchanged below, because the
B1 to B16 finding numbers used across the repo refer to it. Two files it names have since moved:

- `NOTEBOOK_NW.ipynb` is now `legacy/NOTEBOOK_NW_original.ipynb`
- `requirements.txt` is now `legacy/requirements_original.txt`

The notebook does not run from top to bottom (finding B4) and its headline numbers do not hold
up (B3, B5, B9). Do not quote results from it.

---

**References.** A = `D:\PROJECTS\EV_Tarrif_AgenAI`, B = `D:\PROJECTS\EV_Tarrif_AgenAIn`. `C41:L139` means 0-based cell 41, line 139 of that cell, in `NOTEBOOK_NW.ipynb`; it applies to A's root copy and B's copy, which are byte-identical. `README:36` is line 36 of B's `readme.md`. "Replay" marks a number I recomputed from A's data files, with no training. Everything else is read directly from the files unless labelled an assumption.

**Bottom line.** The project has no optimizer. Its three headline results (R² 0.93, −2.17% and +28.27% revenue) do not hold up. Nearly all the lost code can be rebuilt from surviving outputs.

### 1. Project Snapshot & Dual-Folder Diff

**What the project does.** One Jupyter notebook (50 cells, about 1,150 code lines) forecasts charging demand for 247 Shenzhen zones with a random forest, and separately re-prices 14,999 finished Caltech charging sessions with a fixed multiplier table. The README describes a multi-agent system with an RL loop (README:10); the code has no optimizer, agent, RL loop or price elasticity. The stack is pandas, NumPy, scikit-learn and matplotlib. Maturity: exploratory prototype that fails on a clean run.

**Entry points & execution flow.** The two pipelines never meet:

```
UrbanEV CSVs → C10 long table (2,134,080 rows) → C29/C32 lags → C33 split → C35 random forest → C36 .pkl (never used again)
ACN XLSX → C39 session features → C41 price rules + KPIs → C43 CSV → C46 (source lost) → C48/C49 monitoring CSVs
```

**Directory tree comparison**

```
A\                                 root is NOT a git repo
├── NOTEBOOK_NW.ipynb     [SAME]   identical to B (SHA-256 56844af8…, saved 2026-06-07 23:09)
├── requirements.txt      [SAME]
├── .gitignore            [DIFFER] newer in A (06-07 22:56): adds models/, *.pkl; comments out data/
├── .ipynb_checkpoints\   [A only] equals commit f61df49, nothing new
├── data\raw\             [A only] UrbanEV (9 CSVs, 64 MB), ACN_Data (1 XLSX)
├── data\processed\       [A only] 6 CSVs
├── models\               [A only] stage2_rf_demand_model.pkl, 1.42 GB
└── EV_Tarrif_AgenAI\     stale nested clone at b5f7e89; its notebook [DIFFER], older
B\                                 root is an accidental, empty `git init`
└── EV_Tarrif_AgenAI\     the real repo, at 29dafab
    ├── NOTEBOOK_NW.ipynb, requirements.txt  [SAME]
    ├── .gitignore        [DIFFER] older rules
    └── readme.md         [B only] 2026-06-08 00:32
```

**Canonical-folder verdict: B's nested repo for code, A's root for data**

| | A root | A nested clone | B nested repo |
|---|---|---|---|
| Files (no `.git`) | 21 | 3 | 4 |
| Newest file | 06-07 23:09 | 06-08 00:07 (clone time) | 06-08 00:32 |
| Unique content | Data, model, better `.gitignore` | None | `readme.md`, commits e3a360b and 29dafab |
| Git state | None | Clean, 2 commits behind | Clean, level with `origin/master` as last pushed |
| Action | Merge data into B | Delete after merge | **Keep as canonical** |

Merge in this order before deleting anything:
1. Add A's `models/` and `*.pkl` ignore rules to B, keeping B's `data/` rule.
2. Move `A\data\` into B. It exists nowhere else on these two paths.
3. Move the model only if you want it. It is retrainable and loses to a one-line baseline (B5 below).
4. A's nested clone, the checkpoint and B's outer `.git` are then redundant.

**Dependencies & environment.** `requirements.txt` lists six unpinned packages. It omits openpyxl, tqdm, xgboost and lightgbm; the last two are imported (C2:L15–16) but never used. The kernel was Python 3.12.13, and the pickle was written by scikit-learn 1.6.0 with NumPy 2.x. No solver, licence or GPU is required. Paths are relative and portable, but B has no `data/`, so the notebook cannot run there today. If the code moves to scripts, printing `₹` or `✓` can fail on a Windows cp1252 console.

### 2. Git & Lost-`.ipynb` Forensics

- **Remote:** `github.com/KaustubhSingh01/EV_Tarrif_AgenAI`, with only `master` known locally. None of the three repos has other branches, stashes, ignored files or unreachable objects.
- **Reflogs** begin at the re-clones (2026-06-08 00:07:56 in A, 00:09:44 in B). A's original `.git` is gone, so the deleted branch left no trace in either folder.
- **B's outer repo** has no commits, only a staged link to b5f7e89.
- **`83311cf`** (2026-06-07 21:20) is the only copy of the gradient boosting, small random forest and Keras models. `b5f7e89`, 46 minutes later, deleted them.
- **`e3a360b`** (2026-06-08 00:12, ".ipynb RECOVERED") is the current notebook. Cell 46 was already empty when it was committed.
- **Likely cause (assumption):** the model was saved at 22:23, `models/` was ignored at 22:56, and the re-clone came at 00:07. That fits a push rejected over the 1.42 GB file, followed by a reset.

**What was lost, and what can be rebuilt**

| Lost piece | Recovered logic | Confidence |
|---|---|---|
| `FEATURE_COLS` (execution 28) | hour, month, is_weekend, hour_sin, hour_cos, dow_sin, dow_cos, is_cbd, demand_lag_24, demand_lag_48, demand_lag_168, demand_roll24_mean, utilization_lag_24 | Confirmed: names read from the pickle's bytes; count matches C32's output |
| `TARGET_COL` | `demand_volume_kWh` | Inferred from 83311cf and C36:L50 |
| Elasticity simulation | Base $0.25; UTC hours 0–5 −30%, hours 8–10 and 17–19 +50%; demand × (1 − 0.4 × price change) | Exact: replay of `dynamic_pricing_output.csv` gives −2.171% |
| C46 `status` | Charging fraction ≥0.78 "High Congestion", ≤0.22 "Underutilized", else "Healthy" | Exact on all 14,999 rows |
| C46 "Customer Response Rate" 35.32% | Equals the share of "Healthy" sessions (5,297) | Inferred |
| C46 "Waiting Time Reduction" 17.0 | Not recoverable, probably a constant | None |

**Notebook health**

| Notebook | Cell Count | Exec Order Issues | Orphaned Outputs / Lost-Code Clues | Key Results Visible | Extractable to src/ |
|---|---|---|---|---|---|
| `NOTEBOOK_NW.ipynb` (A root = B) | 50 | C39–C43 (49–51) ran after C46–C49 (46–48); counts 35–45 missing; C4, C12, C18, C48 have outputs but no count | C46 is empty with three outputs | RF R² 0.9297; gain 28.27% | C10 loader, C29 features, C41 pricing |
| A's nested copy (b5f7e89) | 29 | Same early gaps | Model cells removed | Exploration only | Superseded |
| Version at 83311cf | 28 | C1–C3 hold saved import errors | Text claims R² 0.9962, output says 0.9316 | GBM 0.9316, RF 0.9279, DNN 0.8854 | C16 GBM and timestamp split |
| `NOTEBOOK-checkpoint.ipynb` | 6 | None | None | ACN preview | Nothing |

### 3. Optimization Formulation & Solver / Agentic Audit

**Paradigm: a deterministic rule table.** There is no LP, MILP, DP, RL, bandit or gradient method, so there are no decision variables, objective, constraints or solver. For each finished session *i*, C39 and C41 compute:

```
m_i    = util(u_i) · peak(h_i) · tou(h_i) · weekend(d_i)      u_i = charging hours / plugged-in hours
p_i    = 12.5 + 3.5 · (m_i − min m) / (max m − min m)         ₹/kWh, min and max over the whole batch
idle_i = min(180, rate(h_i, u_i) · 60 · max(0, idle_hours_i − 0.75))    ₹
gain   = Σ(E_i · p_i + idle_i) / Σ(13.5 · E_i) − 1            E_i = energy delivered, held fixed
```

Multipliers: util 0.85/1.00/1.08/1.15; peak 1.18 (hours 16–20); time-of-use 0.92 (9–15) or 1.10 (17–21); weekend 1.05. My replay matches every saved price. The only index is the session: no station, time slot or horizon.

**Claims versus code**

| Claim | Actual code |
|---|---|
| Elasticity −0.4, base $0.25 (README:36) | No demand response; base ₹13.5 (C41:L159) |
| RL loop with revenue/congestion reward (README:39–42, marked "Current Phase") | Not started in code |
| Gradient Boosting, TensorFlow/Keras (README:30, 49) | Random forest (C35); the others exist only in 83311cf |
| "Next hour" forecast, 24-hour-safe lags (README:29–31, C29:L18) | 5-minute target, 2-hour lag |
| Queue proxy uses adjacency (README:26) | Adjacency is only plotted (C8) |
| 248 nodes (README:16) | 247; the 248th column is the timestamp |
| `src/`, four notebooks (README:63–68) | None exist |
| "Strategic Recommendations" (C43:L133–139) | Hardcoded text citing ₹450 idle fees (cap: ₹180) and a 1.08x weekend uplift (actual: 1.05x) |

**Formulation, unit and scaling issues**
- **Bounds are a side effect.** Min–max scaling puts some session on the ₹12.5 floor and another on the ₹16 ceiling in every batch (C41:L122–149). Nothing limits ramps: the average price jumps ₹1.25 at hour 16.
- **No physical constraints:** charger power, grid capacity, departure times and state of charge are absent.
- **Three currencies:** $0.25 (C12:L1), ₹13.5 on Californian sessions (C41:L159), and UrbanEV prices that look like yuan (mean 0.96).
- **Three peak windows:** 16–20 (C39:L104), 17–21 (C39:L117), 16–21 (C41:L62). The 2,038 sessions at hour 16 are both "peak" and "off_peak".
- **Undocumented constants:** every multiplier, idle rate, the 45-minute grace period and the ₹180 cap.
- **The README's design is degenerate.** With linear demand and the same elasticity in every hour (ε = −0.4 at the base price), revenue always peaks at (ε−1)/(2ε) = 1.75 × the base price. Any optimizer or RL agent built on it would sit at the price cap all day.
- **Solver status, tolerances, duals, warm starts:** N/A, no solver.

### 4. Confirmed Bugs & High-Risk Issues

Cell references apply to both A (root) and B.

| ID | Severity | Folder & File:Line / Cell | Issue | Impact / Failure Mode | Root-Cause Evidence |
|---|---|---|---|---|---|
| B1 | CRITICAL | C29:L20–31 | 5-minute rows shifted as if hourly | "24 h" lag is 2 h, "1 week" is 14 h; the model never sees yesterday | `time.csv` steps 5 min; C29's first usable row is 14:00 on day one |
| B2 | CRITICAL | C39:L73–85, C12:L6 | UTC hours used as local time | 89.5% of time-of-use labels are wrong; README's −2.17% becomes **+10.1%** on local time, and 97% of current session prices change (replay) | Raw strings end in `GMT`; `timezone` is America/Los_Angeles |
| B3 | CRITICAL | C41:L161–197 | 28.27% gain assumes no customer reaction and adds idle fees the baseline lacks | Of the gain, 23.3 points are idle fees, 4.6 a higher average price, 0.4 time variation (replay) | Same `energy_delivered` on both sides |
| B4 | CRITICAL | C31, C33, C46, C48, C49 | Four names are never defined | Clean run stops at C31 with `NameError` | C46 source is empty |
| B5 | HIGH | C35 | Random forest loses to "same time yesterday" | 1.42 GB model adds nothing, despite using data 22 h fresher than the baseline | Replay on the same 418,517 test rows |
| B6 | HIGH | C39:L61–71, C41:L1–11 | Price depends on how the session ended, and rewards idling | Cannot be quoted at plug-in; on average, "low" sessions idle 9.3 h and pay ₹13.05/kWh, "critical" ones idle 0.15 h and pay ₹14.53 | Uses done and disconnect times |
| B7 | HIGH | C41:L112–149 | Price depends on the rest of the batch | A single session gives `NaN` (replay) | Batch min/max |
| B8 | HIGH | C36, C39 | Forecasts never reach pricing | Forecast quality cannot affect any tariff | `rf_model` last used in C36; no price feature |
| B9 | HIGH | C41:L238–283 | KPIs hardcoded or mislabelled | Dashboard shows unmeasured results | 0.932 is the deleted GBM's R²; "UrbanEV" utilization 69.16% is ACN's (UrbanEV's is 28.0%) |
| B10 | MEDIUM | B `.gitignore` | No `models/` or `*.pkl` rule | Once A's model is copied in, `git add .` stages 1.42 GB | Compare A `.gitignore:17–24` |
| B11 | MEDIUM | `requirements.txt:1–6` | Four packages missing, none pinned | Fresh install fails | Errors saved in 83311cf |
| B12 | MEDIUM | C33:L3–5 | Split by row count, not time | One timestamp is split: 148 nodes train, 99 test | C33 output; 83311cf did this correctly |
| B13 | MEDIUM | C3, C39 | Bad sessions silently clipped | 765 finish charging after unplugging; 151 exceed 24 h; one implies 1,033 kW | Replay |
| B14 | MEDIUM | C39:L24–29 | 1,305 dropped rows are user-input revisions, not bad sessions | Requested energy and departure (2,232 sessions) go unused | Only user-input columns are filled |
| B15 | LOW | C10:L60, C24:L1 | `queue_proxy` is utilization ÷ 100; clipping hides overload | 159 over-capacity readings at one node | Replay |
| B16 | LOW | A `data\processed\` | `monitoring_output.csv` duplicates `dynamic_pricing_output.csv` | That stage monitored nothing | Same SHA-256 |

Snippets are condensed; `# audit:` comments are mine.

```python
# B1
df_ml['demand_lag_24']  = df_ml.groupby('node_id')['demand_volume_kWh'].shift(24)   # audit: 2 h
df_ml['demand_lag_168'] = df_ml.groupby('node_id')['demand_volume_kWh'].shift(168)  # 1 week  (audit: 14 h)
```
```python
# B2
df_sim['hour'] = pd.to_datetime(df_acn['connectionTime'], utc=True, errors='coerce').dt.hour.values
if 9 <= hour <= 15: return "solar_discount"   # audit: 2-8 am in California (PDT)
elif 17 <= hour <= 21: return "peak_grid"     # audit: 10 am-2 pm
```
```python
# B3
df_sim['baseline_revenue']  = (df_sim['energy_delivered'] * BASE_TARIFF).round(2)
df_sim['optimized_revenue'] = (df_sim['energy_delivered'] * df_sim['new_dynamic_price']).round(2)  # audit: same kWh
df_sim['optimized_revenue_with_idle'] = (df_sim['optimized_revenue'] + df_sim['idle_penalty']).round(2)
```
```python
# B4
missing_cols = [col for col in FEATURE_COLS if col not in df_ml.columns]  # C31
y_train = train_df[TARGET_COL]    # C33
waiting_time_reduction,           # C48:L41
status_summary['Status'],         # C49:L14
```
```python
# B5: V = volume.csv, one column per node
yhat = V.shift(288)   # RMSE 25.01, R² 0.9448, MAE 8.74
# random forest (C35)   RMSE 28.24, R² 0.9297, MAE 8.73
```
```python
# B6
util_map = {'low': 0.85, 'medium': 1.00, 'high': 1.08, 'critical': 1.15}  # audit: low = mostly idle
# B7
df_sim['score_norm'] = (df_sim['pricing_score'] - score_min) / (score_max - score_min)
```
```python
# B8
joblib.dump(rf_model, "models/stage2_rf_demand_model.pkl")               # C36, last use
df_acn = pd.read_excel("data/raw/ACN_Data/acndata_sessions.json.xlsx")   # C39 restarts from raw
# B9
avg_waiting_time_reduction = 18; customer_response_rate = 35; r2_demand = 0.932
```

### 5. Data, Leakage, Coupling & Evaluation Audit

- **Temporal / spatial split hygiene & leakage: PARTIAL.** The split is chronological and lags use only past rows, so I found no future leakage. UrbanEV has no gaps, duplicates or NaNs. Weak points: B12, a single 6-day test window, no validation set, and no unseen-station test. Pooled R² also flatters: a constant mean per node already scores 0.749 (replay).
- **Elasticity realism & endogeneity: FAIL.** None exists now; the lost version hardcoded −0.4 for all hours. UrbanEV prices do vary over time at 108 nodes (57 flagged `dynamic_pricing`), but `tariff_rate` is loaded (C10:L45) and never used.
- **Train / simulate / serve consistency: FAIL.** Features are built inline in C29 and again in C32:L41–51. ACN is processed twice (C1–C3, C39).
- **Predict-then-optimize alignment & circularity: FAIL.** Nothing is coupled (B8). The lost simulation was circular: it scored prices on its own assumed demand equation.
- **Baseline fairness & oracle gap: FAIL.** Without idle fees or demand response, a flat ₹16 earns +18.5% against +5.0% for the rules. It still wins for any elasticity weaker than about −0.83 (replay). No oracle exists.
- **Feasibility, solver status & guardrails: FAIL.** No capacity checks, step limits or fallback tariff.
- **Robustness / uncertainty: FAIL.** None. Replayed energy-only gain: +5.0% at ε = 0, +2.7% at −0.4, −0.7% at −1.0, −3.5% at −1.5.
- **Reproducibility & tracking: PARTIAL.** The model is seeded, and rerunning C39–C43 reproduced earlier outputs exactly. A clean run fails and no experiments are logged.

### 6. Production Readiness Scorecard

| Area | Score (1–5) | Current State | Top Gap Blocking Production |
|---|---|---|---|
| Dual-Folder & Git Hygiene | 2 | Code is on GitHub; data is only in A | One repo with correct ignore rules |
| Optimization Formulation & Math | 1 | Rule table | No objective or constraints |
| Solver/Engine Performance | 1 | No solver; row-wise `apply` is fine at 15,000 rows; forest trains in 7.4 min on 16 threads | Nothing to benchmark |
| Data & Leakage Hygiene | 2 | Clean grid data, no leakage | B1 and B2 |
| Simulation/Eval Rigor | 1 | One scenario, fixed demand | Demand response and baselines |
| Architecture & Modularity | 1 | One notebook, four functions, global state; no type hints, logging or error handling | Importable modules and config |
| Testing & CI | 1 | None in any commit; 411a284 ("file actions on GH") adds only an HTML export, no workflow | Invariant tests |
| Serving/Scheduler/Guardrails | 1 | None | Fallback tariff and price caps |
| Packaging/Docker & Reproducibility | 1 | Incomplete, unpinned requirements | Lockfile and clean run |
| Observability/Drift & Documentation | 2 | Clear README that describes unbuilt features | Honest docs, then monitoring |

Security: no secrets, tokens or `.env` files in either folder or in git history. The pickle can execute code when loaded, so load only your own copy.

### 7. Top Refactoring & Upgrade Priorities

**Recover & fix now**
1. Consolidate into B's nested repo, using the merge order in section 1.
2. Restore the lost logic from section 2 and get one clean top-to-bottom run.
3. Fix time handling: aggregate UrbanEV to hourly (or use lags 288 and 2016) and convert ACN to America/Los_Angeles. Then recompute every published number.
4. Remove hardcoded KPIs and correct the README.

**Upgrade optimization & ML rigor**

5. Rebuild the forecast with an hourly target, true daily and weekly lags, capacity and price features, and rolling-origin validation. Require it to beat persistence, then add quantile forecasts.
6. Estimate elasticity from UrbanEV's 57 dynamic-price nodes, using static nodes as controls. Tariffs follow the clock, so control for node and time of day. Report confidence intervals and include shifting between hours.
7. Formulate the real problem: choose a day-ahead price per zone and hour to maximize margin minus a peak penalty, subject to price caps, a maximum step and zone capacity. With linear demand this is a small convex problem (247 × 24 = 5,928 prices) that CVXPY with an open-source solver can handle. Check solver status every time.
8. Benchmark against flat, flat-at-cap, time-of-use and perfect-foresight tariffs, on a demand model different from the one being optimized. Consider a bandit or RL only if it beats this optimizer.

**Productionize & differentiate**

9. Extract `src/` modules, typed config, a lockfile, Docker and GitHub Actions. Test invariants: prices stay in bounds, higher prices never raise demand, equal inputs give equal prices, and hours are local.
10. Publish tariffs from a daily batch job with a read-only API, hard caps, a static fallback tariff, shadow mode, and alerts on forecast error and constraint violations.

### 8. Unverified Items, Missing Evidence & Questions for Me

**Unverified**
- **Dataset identity (assumption):** the files match my recollection of the public ST-EVCDP release (5-minute data, 247 zones, 18,061 chargers), not the hourly UrbanEV dataset. That would explain B1. Not verifiable from repo alone.
- **Units:** kWh per 5-minute interval and yuan are inferred; neither folder has a data dictionary.
- **Model metrics** come from saved outputs. I did not load the pickle, retrain, or decode chart images.
- **GitHub state:** other remote branches and changes since 2026-06-08 were not checked. The repository's Activity page may show the deleted branch's last commit if it was ever pushed.
- **Original lost source:** IPython history (`%USERPROFILE%\.ipython\profile_default\history.sqlite`) and VS Code Local History (`%APPDATA%\Code\User\History`) may hold it. Both are outside the audited folders and were not opened.
- **Target latency, grid limits, energy costs, deployment target:** Not verifiable from repo alone.

**Questions**
1. Is this for a portfolio, research, or a real operator?
2. Should tariffs be set day-ahead by the hour, or in real time?
3. Which market should it model? I suggest Shenzhen, which has real price variation. Caltech has no price data and suits a separate charging-schedule problem.
4. What matters most: profit, peak load or fairness? Do you have energy costs or grid limits?
5. Can you obtain longer datasets, or only what is on disk?
6. Must RL and "multi-agent" stay, or would a well-tested optimizer do? What compute do you have?

---

### How the audit was checked

- **File identity:** both current notebooks hash to `56844af8…`; both nested clones report a clean `git status`; no file in either folder has changed since the audit began.
- **Pricing replay:** reimplementing C41 reproduces all 14,999 saved prices and the 28.27% gain. The recovered elasticity rule reproduces −2.171%.
- **Baseline check:** computed two ways. The second rebuilt the notebook's own table and split, matching its row counts exactly (2,092,584 total, 1,674,067 train, 418,517 test).
- **To re-check B1 quickly:** the first two rows of `A\data\raw\UrbanEV\time.csv` are 5 minutes apart.
