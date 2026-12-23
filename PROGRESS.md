# EV Tariff Optimization - Remastered: progress ledger

Status, evidence and decisions for the rebuild described in [PLAN.md](PLAN.md). Times are local
(UTC+05:30). Numbers are pasted from command output.

## Resume anchor

| | |
|---|---|
| **Current phase and step** | Phase 3, step 3.1: forecast splits, features and baselines |
| **Last completed gate** | Gate 2, 2026-12-24 03:13, committed as `feat(remastered): add price-response audit and decision rule` (Gate 1: `53130a9`) |
| **Next exact action** | Write `forecasting/splits.py`, `features/build.py` and `forecasting/baselines.py`, then their leakage tests |
| **Active blockers** | None |
| **Pending approvals** | Deletions (see the last section); Docker install, needed only for a live image build |

Every new shell starts with:

```powershell
. .\scripts\env_d_drive.ps1
```

## Phase checklist

`[ ]` pending, `[~]` in progress, `[x]` verified, `[!]` blocked

- [x] **Phase 0** Environment discovery and consolidation (`fe46cfb`)
- [x] **Phase 1** Environment, scaffold, data contracts (`53130a9`)
- [x] **Phase 2** Elasticity and identification audit
- [ ] **Phase 3** Leak-free probabilistic forecasting
- [ ] **Phase 4** Optimization and independent benchmark
- [ ] **Phase 5** Artifacts, daily job, monitoring, API
- [ ] **Phase 6** Packaging, CI, full regression
- [ ] **Phase 7** Documentation and handoff

## Drive space audit

Limit: stop if `C:` drops by more than 0.3 GB (0.322e9 bytes) from the start.

| When | `C:` free (bytes) | `D:` free (bytes) | Note |
|---|---|---|---|
| 2026-12-24, start | 4,684,955,648 | 134,781,374,464 | Before any file was written |
| 2026-12-24 02:58, Phase 0 | 4,695,863,296 | 134,779,736,064 | After caches and repo consolidation |
| 2026-12-24 03:06, Phase 1 | 4,694,466,560 | 134,019,883,008 | After installing 59 packages. `C:` has 9.5 MB more free than at the start |
| 2026-12-24 03:13, Phase 2 | 4,690,685,952 | 134,044,012,544 | `C:` has 5.7 MB more free than at the start |

## Environment and dependency audit

Python installations found:

| Location | Python | Decision |
|---|---|---|
| `D:\ANACONDA` (base) | 3.12.7 | Reuse only as the interpreter behind the new venv. Not modified |
| `D:\ANACONDA\envs\btc` | 3.11.15 | Run as is for the neural rung. Belongs to another project, nothing installed into it |
| `D:\ANACONDA\envs\env_EV_Agen_conda` | 3.12.13 | Not used. Has only NumPy and LightGBM of its own |
| `D:\ANACONDA\envs\ChecK_env`, `pytorch_env`, `env_LLM` | 3.12, 3.10, 3.11 | Not used |
| Two installs on `C:` | 3.12 | Never used |

| Package | Required for | Existing copy (all on `D:`) | Decision |
|---|---|---|---|
| uv | Lockfile and installs | None | Install inside `.venv` |
| numpy | Everything | base 1.26.4, btc 2.4.6 | Install in `.venv` |
| pandas | Data handling | base 2.2.2, btc 3.0.3 | Install in `.venv` |
| scipy | Statistics, sparse matrices | base 1.13.1, btc 1.17.1 | Install in `.venv` |
| pyarrow | Parquet files | base 16.1.0, btc 24.0.0 | Install in `.venv` |
| scikit-learn | LightGBM interface | base 1.5.1, btc 1.9.0 | Install in `.venv` |
| lightgbm | Forecasting | env_EV_Agen_conda 4.6.0, btc 4.7.0 | Install in `.venv` |
| statsmodels | Cross-checks of the regressions | base 0.14.2, btc 0.14.6 | Install in `.venv` |
| cvxpy, clarabel, osqp, scs | Optimization | None | Install in `.venv` |
| pydantic, pyyaml | Validated configuration | base 2.8.2 / 6.0.1, btc 2.13.4 / 6.0.3 | Install in `.venv` |
| fastapi, uvicorn, httpx | API and its tests | env_LLM 0.136.3 / 0.49.0, btc httpx | Install in `.venv` |
| plotly | HTML report | base 5.24.1, btc 6.9.0 | Install in `.venv` |
| pytest, mypy | Tests, type checks | base 7.4.4 / 1.11.2, btc pytest 9.1.1 | Install in `.venv` |
| ruff | Lint and formatting | None | Install in `.venv` |
| torch | Optional neural rung | btc 2.6.0+cu124, CUDA works | Reuse btc, no install |
| tensorflow, xgboost, catboost, streamlit, duckdb, matplotlib | Not needed | Various | Skip |

No existing environment could be reused whole: none has CVXPY or a QP solver, and they serve other
projects. uv hardlinks files from its cache on `D:` into the venv, so each wheel is stored once. pip
would copy them.

## Metrics evolution

Filled in by later phases from saved artifacts. Audit figures below were recomputed from the raw files.

| Stage | Model or policy | Data | Result |
|---|---|---|---|
| Audit | Original random forest, as saved in the notebook | 5-minute rows, 13-18 July | RMSE 28.241, MAE 8.727, R2 0.9297 |
| Audit | Same time yesterday, one line of code | The same 418,517 rows | RMSE 25.014, MAE 8.742, R2 0.9448 |
| Audit | Notebook's "+28.27% revenue" | ACN sessions, fixed demand | 23.27 of the points are idle fees the baseline lacks |
| Phase 2 | E1, loose price-response model | 247 zones, 19 June-12 July | -0.46, 95% interval -0.73 to -0.19 (association only) |
| Phase 2 | E1-strict, the deciding model | Same | -1.26, 95% interval -3.30 to 0.78 (inconclusive) |

## Gate evidence

### Phase 0

**0.1 Drives and temp paths.** After `. .\scripts\env_d_drive.ps1` in a fresh PowerShell process:

```
> python -c "import tempfile; print(tempfile.gettempdir())"
D:\DEV_CACHE\tmp
> python -m pip cache dir
d:\dev_cache\pip
> python -c "import sys; print(sys.pycache_prefix)"
D:\DEV_CACHE\pycache
User-level TEMP variable afterwards: unchanged (nothing global was set)
```

**0.3 Consolidation.** The history was copied, not moved.

```
.git files copied: 37 of 37; differing: 0
readme hash match: True
> git rev-parse HEAD
29dafab96b72575742aca45089136f2602412ea4
> git fsck --full
(no output) exit 0
> git remote -v
origin  https://github.com/KaustubhSingh01/EV_Tarrif_AgenAI.git (fetch)
origin  https://github.com/KaustubhSingh01/EV_Tarrif_AgenAI.git (push)
> git status --ignored -s        (before anything was added)
 M .gitignore
?? scripts/
!! .ipynb_checkpoints/
!! EV_Tarrif_AgenAI/
!! data/
!! models/
```

Archive move, SHA-256 before and after:

```
56844af828e89a9e340ebdde4e897e65f5d1f37aeef6de686d55f048e14a29d5  NOTEBOOK_NW.ipynb
56844af828e89a9e340ebdde4e897e65f5d1f37aeef6de686d55f048e14a29d5  legacy/NOTEBOOK_NW_original.ipynb
1d4e2283e830cd37622f1565689d3656115f3d31dad12504abfa9c12c18dfa26  requirements.txt
1d4e2283e830cd37622f1565689d3656115f3d31dad12504abfa9c12c18dfa26  legacy/requirements_original.txt
```

**Gate 0 passed.** Checks after commit `fe46cfb`:

```
branch: feat/remastered
parent is 29dafab: OK
> git fsck --full
dangling blob ae547f0758071feeea556f863bfc0ad04b4c1316      (ledger draft replaced before the commit)
fsck exit 0
uncommitted files: 0
tracked data/models: 0
edition misnamed: 0
```

### Phase 1

**1.0 Environment and smoke test.** The venv was created with `D:\ANACONDA\python.exe -m venv .venv`, uv was
installed only inside it, and the packages were installed from the lockfile.

```
> pip install --cache-dir D:\DEV_CACHE\pip uv==0.14.0          exit 0
> uv sync --frozen                                             exit 0   (Installed 59 packages in 919ms)
ssl          D:\ANACONDA\Lib\ssl.py
numpy 2.5.5  pandas 3.1.2  lightgbm 4.7.0  statsmodels 0.15.0  cvxpy 1.10.0
clarabel 0.11.1  osqp 1.1.3  fastapi 0.168.4                   all under .venv\Lib\site-packages
modules loaded: 1557 | module or path entries on C: []
solvers: ['CLARABEL', 'SCS', 'SCIPY', 'HIGHS', 'OSQP']
SMOKE TEST OK
C: free 4693532672, change since start 0.008 GB (limit is a drop of 0.3)
D: used by this install: 544 MB
```

Anaconda base kept the same 725 folders in `site-packages`. `fsutil hardlink list` shows installed files
sharing storage with `D:\DEV_CACHE\uv`.

**1.1 Units, proven from the raw files** (`artifacts/data_quality_report.json`). Dataset: ST-EVCDP,
2022-06-19 00:00 to 2022-07-18 23:55, 8,640 timestamps.

| File | Unit | Proof | Hourly rule |
|---|---|---|---|
| `volume.csv` | kWh per 5 min | Energy per active pile-hour in 158 slow-only zones has a median of 7.000 kW and a 99th percentile of 7.000 kW | Sum |
| `duration.csv` | Pile-hours per 5 min | Hours where active time exceeds the pile count: 0 of 177,840 | Sum |
| `occupancy.csv` | Piles in use | Every reading is a whole number | Mean and max |
| `price.csv` | CNY per kWh | Range 0.25 to 1.47; unit documented by the dataset authors | Volume-weighted, plus a simple mean |
| `distance.csv` | km | Median ratio to map distance 0.9989 | Not applicable |

Price moves within 1.6% of zone-hours. Weighted and simple hourly prices differ by 0.00008 on average and
0.20 at most. Timestamps behave like local time: dynamic zones are cheapest from 00:00 to 07:59 and dearest
at 10-11 and 14-16.

**1.2 Quality flags.** Nothing is clipped. 159 over-capacity readings, all in zone 715 (15 zone-hours). The
first interval of 19 June holds 54% of a normal load. Zones 987 and 1160 have no energy in more than half
of their hours. 70 zones have a constant run of 12 hours or more. Zone 1032 is listed as slow-only but
delivers more power than slow chargers can.

**Gate 1 passed.**

```
> python scripts/run_pipeline.py --stages ingest               exit 0, twice
21977ef1b6a595c9  zone_adjacency.parquet
e4e3a159cbb3a81c  zone_hour_panel.parquet
9ac02fe4e52da5cb  zones_metadata.parquet
identical across runs: True
panel rows 177840 = 247 zones x 720 hours, missing values 0
> ruff check src tests
All checks passed!                                             exit 0
> mypy src
Success: no issues found in 9 source files                     exit 0
> pytest tests/test_data_contracts.py -v
18 passed in 1.89s                                             exit 0
raw files changed today: 0
```

### Phase 2

**2.1 How much does price really vary?** (`artifacts/elasticity_report.json`)

- 108 zones have any price change; 57 are flagged `dynamic_pricing`. All 57 flagged zones have a real daily
  swing (median 0.28 CNY/kWh). The other 51 have a median daily swing of 0.00: their prices drift slightly
  but have no daily shape. Ignoring changes under 0.005 CNY leaves 107 zones, 50 of them unflagged.
- Price is not a pure function of the clock: 102 of the 107 zones change their schedule across calendar
  days, 5 repeat the same day, and none differs only between weekdays and weekends.
- But schedule changes are small and concentrated. Once habits are removed, little is left:

| Fixed effects | Residual SD of log price | Effective zones | Slope (SE) |
|---|---|---|---|
| zone | 0.1334 | 17.5 | -0.776 (0.134) |
| zone + hour of week (E1) | 0.1245 | 18.8 | -0.463 (0.137) |
| zone + date x hour | 0.1244 | 18.8 | -0.467 (0.136) |
| zone x hour + date | 0.0264 | 6.1 | -1.263 (1.029) |
| **zone x hour + date x hour (E1-strict)** | **0.0264** | **6.1** | **-1.259 (1.030)** |
| zone x hour of week + date x hour | 0.0249 | 6.1 | -1.234 (0.933) |

**2.2 Specifications.** 247 zones, 19 June-12 July. The interval is the wider of zone-clustered and day-block
bootstrap (500 draws).

| Spec | Estimate | 95% interval |
|---|---|---|
| E1, demand + 1 | -0.463 | -0.734 to -0.191 |
| E1, demand + 0.1 | -0.488 | -0.820 to -0.156 |
| E1, positive demand only | -0.388 | -0.587 to -0.188 |
| E1, Poisson | -0.313 | -0.492 to -0.134 |
| **E1-strict (decides)** | **-1.259** | **-3.302 to 0.784** |
| E1-strict, Poisson (robustness only) | -0.520 | -1.442 to 0.401 |
| E2, extra response in price-peak hours | +0.319 | -0.015 to 0.654 |
| E2, extra response in load-peak hours | -0.105 | -0.378 to 0.169 |
| E2, extra response in CBD zones | +2.630 | 1.746 to 3.514 |
| E3, same hour, given neighbouring prices | -0.675 | -0.860 to -0.490 |
| E3, price 1 h earlier / 1 h later | -0.186 / -0.068 | -0.310 to -0.061 / -0.176 to 0.039 |
| E3, price 2 h earlier / 2 h later | +0.293 / +0.409 | 0.094 to 0.491 / 0.263 to 0.555 |
| E4, linear, relative to zone mean | -0.464 | -0.698 to -0.231 |
| E4-strict, linear, relative to zone-hour mean | -0.492 | -1.609 to 0.626 |

**Reading.** E1 looks precise but cannot be read as cause and effect. It compares zones with different daily
habits, and E2 shows the problem: it implies that demand *rises* with price in CBD zones. E3 shows no clean
shifting pattern, because the 1-hour neighbours have the wrong sign. The strict model is clean but could only
detect an elasticity beyond about -2.9. Linear and log-log slopes agree (-0.464 and -0.463), so the linear
demand used by the optimizer is a fair local approximation.

**2.3 Decision.**

```
every_step_is_identified            true
negative_with_interval_below_zero   false
enough_price_variation_left         false   (0.0264, the rule needs 0.05)
placebo_finds_nothing               true    (weak evidence: +1.54, SE 1.75)
sign_survives_dropping_any_zone     true    (-2.10 to -0.41)
source: assumed_band   own: [-0.8, -0.2]   adjacent hours: [0.0, 0.25]
```

| Parameter used by the optimizer | Value | Status |
|---|---|---|
| Own-price elasticity | -0.8 to -0.2 | **Assumed.** E1's association (-0.46) lies inside it |
| Adjacent-hour cross-elasticity | 0 to 0.25 | **Assumed** |

**Gate 2 passed.**

```
> python scripts/run_pipeline.py --stages elasticity           exit 0, 30.8 s
b8251a95d43a70ff  artifacts/elasticity_report.json
> ruff check src tests scripts
All checks passed!                                             exit 0
> mypy src
Success: no issues found in 11 source files                    exit 0
> pytest tests/test_elasticity.py -v
26 passed in 5.40s                                             exit 0
edition misnamed: 0
```

The tests include a city where night discounts coincide with night habits and price has no effect at all. The
loose model reports -0.55 there and calls it significant; the strict model reports 0.00.

## Decision log

**D-001, 2026-12-24. One repository, history copied.** The real history was in
`D:\PROJECTS\EV_Tarrif_AgenAIn\EV_Tarrif_AgenAI`, the data and model in `D:\PROJECTS\EV_Tarrif_AgenAI`.
The `.git` folder was copied into the data folder. *Alternatives:* a new clone (needs the network and
moves the data), or moving the folder (not reversible). *Impact:* the old folders stay as a backup until
deletion is approved.

**D-002, 2026-12-24. New virtual environment.** Built from the Anaconda interpreter on `D:`, with uv
installed only inside it. *Alternatives:* reuse `btc` (serves another project, lacks a QP solver) or
install into Anaconda base (not allowed). *Impact:* about 160 MB of downloads, all cached on `D:`.

**D-003, 2026-12-24. Anchored ignore rules.** `/data/`, `/models/`, `/artifacts/` and
`/EV_Tarrif_AgenAI/`. *Reason:* a plain `data/` rule would also hide `src/ev_tariff/data/`, so the ingest
code would never be committed.

**D-004, 2026-12-24. Shenzhen only.** Caltech ACN sessions are excluded. *Reason:* another market and
currency, no price data, UTC timestamps. *Impact:* the raw file stays untouched and is described in
PLAN.md as a separate project.

**D-005, 2026-12-24. Elasticity decision rule fixed in advance.** The rule is in PLAN.md section 6. A
quick first pass had already given -0.46 (SE 0.125) for the simple model and -0.85 (SE 0.99) when the
same zone and hour are compared across days, so the rule was written knowing those two numbers.
*Impact:* the stricter model decides; if it is inconclusive, the optimizer uses a labelled assumption.

**D-006, 2026-12-24. Tuning folds and a locked holdout.** Tuning on 4-12 July, one scoring of 13-18 July.
*Alternative:* iterate on all folds, which would overfit them. *Impact:* interval calibration uses
4-12 July only and never touches the holdout.

**D-007, 2026-12-24. A harder forecast gate.** The same-hour mean of the last 7 days already beats lag
24 h and lag 168 h, so the winning model must beat all three.

**D-008, 2026-12-24. The fairness cap equals each zone's average price** before the optimizer took over.
*Alternative:* a cap a few percent higher, which would mix a price rise into the gains. *Impact:*
`flat_reference` sits exactly at the cap, so it is also the cap-respecting flat control. The cap limits
the average posted price, not what customers pay per kWh, so the price actually paid is reported for every
policy and a stricter bill-neutral cap is tested as an ablation.

**D-009, 2026-12-24. Assumed grid limit of 0.9 x each zone's training peak.** *Reason:* the physical limit
from the number of chargers is never reached on 13-18 July, so overload risk would never matter. 6.3% of
those zone-hours exceed the assumed limit. *Impact:* labelled as an assumption and swept from 0.8 to 1.1.

**D-010, 2026-12-24. Bounds and ramp limits come from observed prices, per zone.** *Reason:* a citywide
5th-percentile floor of 0.69 CNY is above the average price in 4 zones.

**D-011, 2026-12-24. The oracle optimizes the simulator's own response** under the same constraints as the
other policies, starting from each of them. *Reason:* otherwise it is not an upper bound and regret could
be negative.

**D-012, 2026-12-24. Docker image build is blocked.** Docker is not installed. The Dockerfile is written
and checked statically: `[BLOCKED: Confirm Docker disk image is on D:\]`.

**D-013, 2026-12-24. Column name.** The brief calls the pricing flag `time_based_pricing`. The data calls
it `dynamic_pricing`, which is used here.

**D-014, 2026-12-24. Extra modules beyond the target layout:** `pipeline.py`, `daily.py`, `reporting/`
and `scripts/neural_rung.py`. *Reason:* keeps the command-line scripts thin, so their logic is covered by
tests and type checks. The neural rung is a standalone script because it runs in another environment.

**D-015, 2026-12-24. Wholesale cost is an assumption.** A public search did not find Shenzhen's 2022
time-of-use schedule for these users. The cost curve takes its period boundaries from the tariffs in the
data and its levels are labelled as assumed and varied.

**D-016, 2026-12-24. Smaller dependency set.** scikit-learn is not installed: LightGBM's own training
interface does not need it. statsmodels, httpx, mypy, pytest, ruff and uv are development-only. *Impact:* a
leaner runtime image.

**D-017, 2026-12-24. Posted price and paid price are kept apart.** The volume-weighted price is used for
billing. Elasticity, features and tariff limits use the plain hourly average of the posted price.
*Reason:* the weighted price depends on demand, which would bias a demand regression. *Impact:* both are
matrices of `data/panel.py`, a module added to the target layout.

**D-018, 2026-12-24. Elasticity is estimated on 19 June-12 July.** *Alternative:* all 30 days. *Reason:* an
estimate that reaches the optimizer must not have seen the holdout. *Impact:* the 30-day result is still
reported for comparison.

**D-019, 2026-12-24. The optimizer uses the assumed elasticity band.** The rule from D-005 was applied as
written. *Alternative:* use E1's -0.46, which would present an association as a causal effect. *Impact:*
every result that depends on price response is conditional on this assumption, so Phase 4 reports a sweep
from -1.5 to 0. For scale, a published difference-in-differences study of public charging in Beijing found
-0.95 overall and -0.46 for private drivers.

**D-020, 2026-12-24. An unidentified model is a finding, not a crash.** If prices do not vary enough, the
report says so, logs a warning and uses the band. *Reason:* tests showed that rounding noise in a price
series could otherwise pass as variation and give an "elasticity" of 1.7e14.

## Ready to delete, awaiting user confirmation

Nothing here has been deleted or changed. Each item was checked before it was listed.

| Item | Size | Why it is redundant |
|---|---|---|
| `D:\PROJECTS\EV_Tarrif_AgenAIn` | 2.47 MB, 60 files | Its history, readme, notebook and requirements are all in this repo now (hashes match) |
| `D:\PROJECTS\EV_Tarrif_AgenAI\EV_Tarrif_AgenAI` | 1.30 MB, 31 files | Stale clone, two commits behind, clean, nothing unique |
| `D:\PROJECTS\EV_Tarrif_AgenAI\.ipynb_checkpoints` | 0.02 MB, 1 file | Identical to the notebook in commit `f61df49` |
| `D:\PROJECTS\EV_Tarrif_AgenAI\models\stage2_rf_demand_model.pkl` | 1,353 MB | Old random forest. Less accurate than "same time yesterday" and not used by the new code |

`data\processed\` also holds six CSVs from the old notebook (14 MB). They are kept: the audit report
refers to them, and they are not redundant copies of anything in git.
