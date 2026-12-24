# EV Tariff Optimization - Remastered: progress ledger

Status, evidence and decisions for the rebuild described in [PLAN.md](PLAN.md). Times are local
(UTC+05:30). Numbers are pasted from command output.

## Resume anchor

| | |
|---|---|
| **Current phase and step** | **COMPLETE — released to `master` with [pull request 1](https://github.com/KaustubhSingh01/EV_Tarrif_AgenAI/pull/1)** |
| **Last completed gate** | Gate 7, then the release and the approved cleanup on 2026-12-24 (see the end of the evidence) |
| **Next exact action** | None. New work starts from `master` |
| **Active blockers** | None. The image is built and started on GitHub (`docker-smoke`). A local build still waits for Docker with its disk image on `D:` |
| **Pending approvals** | None |

Every new shell starts with:

```powershell
. .\scripts\env_d_drive.ps1
```

## Phase checklist

`[ ]` pending, `[~]` in progress, `[x]` verified, `[!]` blocked

- [x] **Phase 0** Environment discovery and consolidation (`fe46cfb`)
- [x] **Phase 1** Environment, scaffold, data contracts (`53130a9`)
- [x] **Phase 2** Elasticity and identification audit (`d6344a2`)
- [x] **Phase 3** Leak-free probabilistic forecasting (`f361bbf`)
- [x] **Phase 4** Optimization and independent benchmark (`4eb6ffc`)
- [x] **Phase 5** Artifacts, daily job, monitoring, API (`8e7ca91`)
- [x] **Phase 6** Packaging, CI, full regression (`daea83a`). Live image build: done on GitHub. On this machine: `[BLOCKED: Confirm Docker disk image is on D:\]`
- [x] **Phase 7** Documentation and handoff (`c024296`, closed with `cf497c0`)
- [x] **Release** Live tour, audit, push, CI, `docker-smoke` (`0577ecc`, `5236016`, closed with this entry)

## Drive space audit

Limit: stop if `C:` drops by more than 0.3 GB (0.322e9 bytes) from the start.

| When | `C:` free (bytes) | `D:` free (bytes) | Note |
|---|---|---|---|
| 2026-12-24, start | 4,684,955,648 | 134,781,374,464 | Before any file was written |
| 2026-12-24 02:58, Phase 0 | 4,695,863,296 | 134,779,736,064 | After caches and repo consolidation |
| 2026-12-24 03:06, Phase 1 | 4,694,466,560 | 134,019,883,008 | After installing 59 packages. `C:` has 9.5 MB more free than at the start |
| 2026-12-24 03:13, Phase 2 | 4,690,685,952 | 134,044,012,544 | `C:` has 5.7 MB more free than at the start |
| 2026-12-24 03:30, Phase 3 | 4,199,104,512 | 134,014,091,264 | **Over the limit:** `C:` has 486 MB less than at the start, all of it one crash dump (D-023) |
| 2026-12-24, start of Phase 4 | 4,651,225,088 | not recorded | Crash dump deleted with approval. `C:` has 33.7 MB less than at the start |
| 2026-12-24 14:57, Phase 4 | 4,620,095,488 | 134,000,746,496 | `C:` has 64.9 MB less than at the start |
| 2026-12-24 15:20, Phase 5 | 4,603,547,648 | 133,951,983,616 | `C:` has 81.4 MB less than at the start |
| 2026-12-24 15:25, Phase 6 | 4,602,380,288 | 133,847,121,920 | `C:` has 82.6 MB less than at the start. A clean clone and an image dry run are on `D:` |
| 2026-12-24 16:03, Phase 7 | 4,616,339,456 | 133,642,780,672 | `C:` has 68.6 MB less than at the start, `D:` 1.14 GB less |
| 2026-12-24 19:50, before the release | 4,535,844,864 | 133,650,071,552 | No project command ran in between |
| 2026-12-24 20:13, release | 4,516,192,256 | 133,654,380,544 | `C:` has 168.8 MB less than at the start, `D:` 1.13 GB less |
| 2026-12-24 21:29, after the cleanup | 4,514,803,712 | 135,431,278,592 | `C:` has 170.2 MB less than at the start, `D:` 0.65 GB more |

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
| Phase 3 | lag 24 h | Hourly demand, 13-18 July | WAPE 19.04%, RMSE 262.4 kWh |
| Phase 3 | lag 168 h | Hourly demand, 13-18 July | WAPE 22.25%, RMSE 348.6 kWh |
| Phase 3 | 7-day same-hour mean | Hourly demand, 13-18 July | WAPE 16.98%, RMSE 241.8 kWh |
| Phase 3 | recency-weighted same-hour mean | Hourly demand, 13-18 July | WAPE 16.51%, RMSE 227.5 kWh |
| Phase 3 | LightGBM, residual | Hourly demand, 13-18 July | WAPE 15.63%, RMSE 223.7 kWh |
| Phase 3 | 80% interval, calibrated | Same | Covers 84.1% |
| Phase 4 | flat_reference | Simulated holdout, 200 random worlds | Operating value vs historical +14.5% (+11.9% to +16.6%) |
| Phase 4 | point_qp | Same | +31.5% (+25.0% to +36.9%) |
| Phase 4 | stochastic_cvar_qp | Same | +30.4% (+25.5% to +34.8%); vs flat +13.8% (+11.2% to +16.5%) |
| Phase 4 | stochastic_cvar_qp | Central case | Customers pay +11.3% per kWh; reaches 80% of the gain possible with perfect foresight |
| Phase 4 | Same, usual bill held constant | Central case | Operating value +1.8%, energy over the assumed limit -42% |
| Phase 7 | stochastic_cvar_qp, source of the gain | Central case | Nights +1,976, other hours -630, peaks and overloads +244 thousand CNY |
| Phase 7 | Everything, rebuilt in a fresh clone | Raw files | 3,768 report values identical. Only solve times and the optional neural entry differ |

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

### Phase 3

Source: `artifacts/forecast_report.json`. Demand in kWh per zone-hour. Tuning = 4-12 July, holdout = 13-18 July.

**3.1 Splits**

| Block | Train | Score | Training rows | Scored rows | Shared days |
|---|---|---|---|---|---|
| fold 1 | 2022-06-26 to 2022-07-03 | 2022-07-04 to 2022-07-06 | 47,424 | 17,784 | 0 |
| fold 2 | 2022-06-26 to 2022-07-06 | 2022-07-07 to 2022-07-09 | 65,208 | 17,784 | 0 |
| fold 3 | 2022-06-26 to 2022-07-09 | 2022-07-10 to 2022-07-12 | 82,992 | 17,784 | 0 |
| holdout | 2022-06-26 to 2022-07-12 | 2022-07-13 to 2022-07-18 | 100,776 | 35,568 | 0 |

**3.2 Ladder**

| Model | Tuning WAPE | Tuning RMSE | Holdout WAPE | Holdout RMSE |
|---|---|---|---|---|
| zone mean | 40.26% | 568.1 | 40.69% | 617.9 |
| lag 24 h | 21.14% | 272.7 | 19.04% | 262.4 |
| lag 168 h | 23.79% | 350.4 | 22.25% | 348.6 |
| weekday-aware persistence | 21.29% | 299.5 | 18.92% | 278.3 |
| mean of lags 24 and 168 | 19.00% | 257.9 | 17.71% | 249.6 |
| 7-day same-hour mean | 18.95% | 266.9 | 16.98% | 241.8 |
| recency-weighted same-hour mean | 18.52% | 245.6 | 16.51% | 227.5 |
| LightGBM, direct | 17.74% | 249.4 | 15.71% | 226.9 |
| LightGBM, residual, no zone identity | 17.47% | 238.7 | 15.64% | 221.4 |
| **LightGBM, residual** | 17.41% | 238.4 | 15.63% | 223.7 |
| GRU | 18.18% | 252.7 | not scored | not scored |

How much the winner cuts the total absolute error, with 95% intervals from resampling whole days:

| Against | Tuning | Better on days | Holdout | Better on days |
|---|---|---|---|---|
| lag 24 h | 17.7% (12.5% to 22.7%) | 9 of 9 | 17.9% (12.1% to 23.9%) | 6 of 6 |
| lag 168 h | 26.8% (19.7% to 33.9%) | 9 of 9 | 29.8% (20.1% to 38.4%) | 6 of 6 |
| 7-day same-hour mean | 8.1% (3.7% to 13.1%) | 9 of 9 | 8.0% (3.6% to 12.1%) | 5 of 6 |
| recency-weighted same-hour mean | 6.0% (2.3% to 8.9%) | 8 of 9 | 5.4% (2.2% to 7.6%) | 5 of 6 |

Winner on the holdout: MAE 76.2, pooled R2 0.969, within-zone R2 0.843, median zone WAPE
21.0%, 90th percentile 48.4%.

**3.3 80% intervals**

| Block | Coverage, raw | Coverage, calibrated | Same, weighted by energy | Mean width |
|---|---|---|---|---|
| fold 1 | 70.8% | not calibrated | | |
| fold 2 | 71.7% | 79.7% | 71.6% | 219 |
| fold 3 | 75.2% | 83.2% | 82.3% | 275 |
| Folds 2 and 3 | 73.4% | 81.5% | 77.1% | 247 |
| **Holdout** | 77.0% | 84.1% | 82.2% | 252 |

**3.4 Zones hidden from training** (49 zones)

| Model | Tuning WAPE | Tuning RMSE | Holdout WAPE | Holdout RMSE |
|---|---|---|---|---|
| model that never saw these zones | 16.55% | 259.1 | 16.14% | 270.9 |
| same, without zone identity | 16.33% | 254.9 | 16.05% | 269.5 |
| model trained on all zones | 16.49% | 260.2 | 16.12% | 270.2 |
| recency-weighted same-hour mean | 16.84% | 257.4 | 16.76% | 278.0 |
| 7-day same-hour mean | 16.99% | 270.0 | 17.65% | 298.4 |
| lag 24 h | 20.27% | 308.1 | 18.85% | 316.0 |
| lag 168 h | 22.14% | 379.6 | 23.06% | 392.5 |

**3.5 Holdout slices** (WAPE / RMSE)

| Slice | LightGBM, residual | recency-weighted same-hour mean | lag 24 h |
|---|---|---|---|
| load peak hours | 11.5% / 230 | 11.8% / 231 | 13.5% / 265 |
| other hours | 19.0% / 221 | 20.4% / 226 | 23.6% / 261 |
| weekday | 14.9% / 212 | 15.4% / 215 | 18.9% / 263 |
| weekend | 17.1% / 246 | 18.7% / 250 | 19.4% / 261 |
| CBD zones | 20.0% / 157 | 21.0% / 159 | 21.9% / 167 |
| other zones | 15.0% / 242 | 15.9% / 246 | 18.7% / 287 |
| dynamic-price zones | 13.8% / 358 | 14.9% / 387 | 17.8% / 468 |
| static-price zones | 19.4% / 163 | 20.0% / 150 | 21.7% / 154 |

**3.6 Neural rung.** A GRU with 30,137 weights, trained in 14.2 s on the NVIDIA GeForce RTX 4050 Laptop GPU, scored
18.18% WAPE and 252.7 RMSE: 4.5% and 6.0% worse than LightGBM. Not promoted. It gives up two
training days for early stopping, which costs it something on so little data.

**Weak spots**

- The model forecasts too little energy in total: -4.9% on the tuning folds, -2.2% on the holdout. Demand was
  growing, and a median forecast sits below the mean when errors are skewed.
- In static-price zones it has the lower WAPE but a higher RMSE than the recency-weighted mean
  (163 against 150).
- For hidden zones on the tuning folds, its RMSE is no better than the recency-weighted mean.
- Fold 2 contains a sudden jump in demand. Its calibrated interval covered only
  71.6% of the energy.

**Gate 3: every forecast condition passed. The drive limit was exceeded, so work stopped here.**

```
beats lag 24 h, lag 168 h, 7-day same-hour mean on WAPE and RMSE     tuning: true   holdout: true
calibrated coverage between 75% and 85%                              tuning: 81.5%  holdout: 84.1%
> python scripts/run_pipeline.py --stages forecast        exit 0, 27.2 s; second run byte-identical
731c8ccdcaa53042  forecast_report.json    71c932239442419d  forecast_predictions.parquet
> ruff check / ruff format --check / mypy src             all clean
> pytest -q
68 passed in 16.41s                                       exit 0
  test_features_no_leakage.py 9 passed, test_forecasting.py 15 passed
edition misnamed: 0
C: free 4,199,104,512    change since start -485,851,136 bytes    LIMIT EXCEEDED, see D-023
```

The leakage test overwrites everything from the target day onward and requires identical inputs, models and
predictions. A second test overwrites everything newer than 24 hours before each hour. It caught one
baseline, the zone mean, using later hours of the previous day. No model input was affected; it is fixed.

### Phase 4

Source: `artifacts/optimization_benchmark.json` and `optimization_pareto.csv`, 13-18 July, 247 zones. Demand on these
days is real. Costs, grid limits and driver behaviour are assumed (D-024, D-025). Operating value = margin - peak
charge - overload cost.

**4.1 Seven policies, central case** (own-price elasticity -0.5, shifting 0.125)

| Policy | Operating value, thousand CNY | vs historical | vs flat | Margin vs historical | Regret, thousand CNY | Average price paid | Rules broken |
|---|---|---|---|---|---|---|---|
| `historical_actual` | 5,013 | +0.0% | -13.0% | +0.0% | 1,998 | 0.8295 | 3 |
| `flat_reference` | 5,764 | +15.0% | +0.0% | +9.1% | 1,247 | 0.8759 | none |
| `flat_at_cap` | 10,346 | +106.4% | +79.5% | +74.8% | -3,335 | 1.1615 | 3 |
| `tou_heuristic` | 5,340 | +6.5% | -7.4% | +4.1% | 1,671 | 0.8511 | none |
| `point_qp` | 6,688 | +33.4% | +16.0% | +21.1% | 323 | 0.9288 | none |
| **`stochastic_cvar_qp`** | 6,604 | +31.7% | +14.6% | +19.8% | 407 | 0.9230 | none |
| `oracle_perfect_foresight` | 7,011 | +39.9% | +21.6% | +25.0% | 0 | 0.9458 | none |

| Policy | Sum of zone peaks, MW | City peak, MW | Peak to average | Load factor | Zone-hours over limit | Energy over limit, MWh | Mean hourly price step | Largest step |
|---|---|---|---|---|---|---|---|---|
| `historical_actual` | 209.5 | 177.3 | 1.472 | 0.679 | 5.30% | 137.3 | 0.0152 | 0.690 |
| `flat_reference` | 202.2 | 170.0 | 1.428 | 0.701 | 4.88% | 97.4 | 0.0001 | 0.450 |
| `flat_at_cap` | 195.1 | 164.0 | 1.427 | 0.701 | 3.71% | 66.0 | 0.0016 | 0.900 |
| `tou_heuristic` | 205.6 | 173.9 | 1.454 | 0.688 | 5.53% | 127.3 | 0.0323 | 0.346 |
| `point_qp` | 195.4 | 165.5 | 1.397 | 0.716 | 3.86% | 67.0 | 0.0474 | 0.610 |
| **`stochastic_cvar_qp`** | 195.7 | 165.7 | 1.397 | 0.716 | 3.79% | 64.9 | 0.0523 | 0.588 |
| `oracle_perfect_foresight` | 192.0 | 163.6 | 1.382 | 0.724 | 3.35% | 51.9 | 0.0618 | 0.690 |

`historical_actual` and `flat_at_cap` are controls and are not bound by the price rules. They break: `historical_actual` bounds, average cap, day-over-day change; `flat_at_cap` ramp, average cap, day-over-day change. The other five policies break none.

**4.2 200 random worlds.** Elasticities are drawn per zone, demand is noisy, days are resampled. Gains with 95% intervals:

| Policy | Operating value vs historical | vs flat | vs `point_qp` | Bad outcome (5% quantile), thousand CNY | Spread (sd) |
|---|---|---|---|---|---|
| `historical_actual` | - | -12.7% (-14.3% to -10.6%) | -23.9% (-26.9% to -20.0%) | 4,889 | 13 |
| `flat_reference` | +14.5% (+11.9% to +16.6%) | - | -12.9% (-15.5% to -9.9%) | 5,537 | 45 |
| `flat_at_cap` | +103.6% (+93.4% to +111.9%) | +77.8% (+72.3% to +82.8%) | +54.8% (+53.1% to +56.5%) | 9,616 | 224 |
| `tou_heuristic` | +6.3% (+4.7% to +7.7%) | -7.2% (-8.0% to -6.2%) | -19.1% (-22.1% to -15.8%) | 5,166 | 27 |
| `point_qp` | +31.5% (+25.0% to +36.9%) | +14.8% (+11.0% to +18.4%) | - | 6,216 | 138 |
| **`stochastic_cvar_qp`** | +30.4% (+25.5% to +34.8%) | +13.8% (+11.2% to +16.5%) | -0.9% (-1.9% to +0.7%) | 6,241 | 91 |
| `oracle_perfect_foresight` | +36.7% (+26.7% to +44.2%) | +19.4% (+12.8% to +24.5%) | +3.9% (+1.0% to +5.9%) | 6,315 | 224 |

**4.3 Wrong about elasticity.** Tariffs stay as published, real drivers react differently. Operating value, thousand CNY:

| Own-price elasticity | `historical_actual` | `flat_reference` | `flat_at_cap` | `tou_heuristic` | `point_qp` | `stochastic_cvar_qp` | `oracle_perfect_foresight` |
|---|---|---|---|---|---|---|---|
| -1.5 | 5,013 | 4,992 | 7,160 | 4,801 | 3,825 | 4,265 | 5,895 |
| -1.0 | 5,013 | 5,402 | 8,509 | 5,106 | 5,592 | 5,704 | 6,161 |
| -0.6 | 5,013 | 5,700 | 9,941 | 5,303 | 6,485 | 6,442 | 6,743 |
| -0.4 | 5,013 | 5,805 | 10,692 | 5,360 | 6,849 | 6,724 | 7,269 |
| -0.2 | 5,013 | 5,808 | 10,768 | 5,365 | 6,887 | 6,752 | 7,349 |
| 0.0 | 5,013 | 5,800 | 10,826 | 5,359 | 6,902 | 6,756 | 7,417 |

**4.4 Other cost and grid assumptions.** `stochastic_cvar_qp`, re-optimized for each case:

| Case | Historical, thousand CNY | Optimized | vs historical | vs flat | Energy over limit, MWh |
|---|---|---|---|---|---|
| cost curve: base | 5,013 | 6,604 | +31.7% | +14.6% | 137 to 65 |
| cost curve: flat | 4,106 | 5,912 | +44.0% | +19.0% | 137 to 64 |
| cost curve: spiked | 5,462 | 6,953 | +27.3% | +12.9% | 137 to 65 |
| grid limit, share of past peak: 0.9 | 5,013 | 6,604 | +31.7% | +14.6% | 137 to 65 |
| grid limit, share of past peak: 0.8 | 4,155 | 6,149 | +48.0% | +20.3% | 567 to 301 |
| grid limit, share of past peak: 1.0 | 5,237 | 6,689 | +27.7% | +13.1% | 25 to 19 |
| grid limit, share of past peak: 1.1 | 5,264 | 6,705 | +27.4% | +12.9% | 12 to 9 |

**4.5 What the fairness rule does**

| Rule | Operating value vs historical | Margin vs historical | Average price paid vs historical | Energy over limit, MWh |
|---|---|---|---|---|
| no cap on the average price | +94.4% | +66.1% | +35.3% | 66.0 |
| **daily average capped (used)** | +31.7% | +19.8% | +11.3% | 64.9 |
| average capped and usual bill held constant | +1.8% | -1.4% | -0.1% | 79.5 |

**4.6 Trade-off sweep** (peak-charge multiplier and CVaR weight)

| Peak x | Risk weight | Operating value, thousand CNY | Margin | Zone peaks, MW | Energy over limit, MWh | Used |
|---|---|---|---|---|---|---|
| 0 | 0 | 6,586 | 8,130 | 196.5 | 64.9 |  |
| 0 | 0.25 | 6,586 | 8,129 | 196.2 | 65.1 |  |
| 0 | 1 | 6,560 | 8,106 | 196.1 | 66.9 |  |
| 1 | 0 | 6,607 | 8,146 | 195.8 | 64.5 |  |
| 1 | 0.25 | 6,604 | 8,142 | 195.7 | 64.9 | yes |
| 1 | 1 | 6,580 | 8,120 | 195.6 | 66.3 |  |
| 10 | 0 | 6,613 | 8,144 | 194.8 | 64.6 |  |
| 10 | 0.25 | 6,614 | 8,146 | 194.8 | 64.6 |  |
| 10 | 1 | 6,608 | 8,141 | 194.8 | 65.1 |  |

**4.7 Solver, feeders and oracle**

| Check | Result |
|---|---|
| Smallest curvature eigenvalue | 0.0102 (must not be negative) |
| Solve time per day, `stochastic_cvar_qp`, 5,928 prices | p50 6.1 s, p95 6.6 s with 5 processes in parallel; 3.4 s alone |
| Solve time per day, `point_qp` | p50 0.5 s, p95 0.6 s; 0.3 s alone |
| OSQP on the same `stochastic_cvar_qp` day | OPTIMAL_INACCURATE after 22.9 s, bounds: 141 zones, by up to 0.00158 CNY/kWh; ramp: 3 zones, by up to 0.00014 CNY/kWh |
| OSQP on the same `point_qp` day | OPTIMAL_INACCURATE after 3.4 s, bounds: 1 zones, by up to 0.00004 CNY/kWh |
| Coupled feeders with unlimited capacity against no feeders | largest price gap 2.7e-05 CNY |
| 16 coupled feeders | p95 12.2 s per day; feeder overload 134.2 to 129.2 MWh; operating value +0.3% |
| Oracle from two starting tariffs | 7,011,254 and 7,011,254 CNY in 9 and 5 rounds |
| Fallback tariffs used | 0 in 108 daily solves |

**How to read this**

- **Most of the gain comes from dearer nights.** 45% of the energy is sold between 00:00 and 08:00, when the historical
  tariff is lowest. The cap limits the plain average of the 24 prices, so the optimizer raises the price where most
  energy is sold (0.70 to 0.99 CNY/kWh at night) and lowers it by day (0.94 to 0.87). Customers pay 11.3% more
  per kWh. A flat tariff with the same daily average already gains 15.0%.
- **With the usual bill held constant, operating value rises only 1.8%** and margin changes by -1.4%. Energy over
  the limit still falls by 42%. That is what better timing alone achieves here.
- **The scenario QP does not beat the point QP on average:** -0.9%, interval -1.9% to +0.7%. It is the safer choice. Its
  spread is 34% smaller, and it earns 2.0% more if the elasticity is really -1.0 and 11.5% more at -1.5.
- **If drivers are far more price-sensitive than assumed (-1.5), the optimized tariff loses 15%** against the historical
  one. The data could not rule this out (Gate 2).
- The rules decide much of the tariff: the average cap binds on 100% of zone-days, and 48% of prices sit
  on a bound. The peak charge and the CVaR weight move operating value by 0.8% across the whole sweep.

**Gate 4: passed.**

```
> python scripts/run_pipeline.py --stages optimize --workers 5     exit 0, 239.4 s, 0 errors logged
gate: follows_convex_programming_rules true, curvature_is_concave true, rules_hold_for_every_policy true,
      no_fallback_needed true, oracle_is_an_upper_bound true, settings_match_tuning true, passed true
First scoring with the frozen design (D-029): 226.1 s. Repeat of it: 236.4 s
  policy_tariffs.parquet and optimization_pareto.csv identical in all three runs
  every result identical; only solve times and the OSQP comparison differed (fixed, D-030)
> pytest -q tests/test_guardrails_fallback.py tests/test_optimization_invariants.py
59 passed in 4.47s                                       exit 0   (18 and 41)
> pytest -q tests/test_simulator_monotonicity.py
31 passed in 7.10s                                       exit 0
> pytest -q (all other files)
68 passed in 14.29s                                      exit 0   total 158 passed
> ruff check src tests scripts                           All checks passed!
> ruff format --check src tests scripts                  46 files already formatted
> mypy src                                               Success: no issues found in 34 source files
edition misnamed: 0     C: paths in code: 0
C: free 4,620,095,488    change since start -64,860,160 bytes    within the limit
```

Guardrail check requested with the approval: the oracle is solved with the same `Rules` object as every other policy
(bounds, ramp, average cap, day-over-day change), its result breaks none of them, and `p_min <= p_cap <= p_max` is
asserted for every zone before any solve, the oracle's included.

### Phase 5

```
> python scripts/run_pipeline.py --workers 5             exit 0   all six stages from the raw files, 5.6 min
stage_ok ingest 0.7 s, elasticity 48.7 s, forecast 35.3 s, optimize 249.9 s, bundle 0.8 s, dashboard 0.4 s
compared with Phase 4: 3,278 values in four reports, 0 changed (solve times left out); predictions, tariffs,
  trade-off table and model files identical
run 20261224T094344Z-6857b6b4   commit 9d3498301e80, no uncommitted changes, 12 files with checksums, 12.2 MB

> python scripts/run_daily_job.py --date 2022-07-13 ... 2022-07-18 --mode shadow      six runs, exit 0 each
OPTIMAL every day, 3.0 to 3.3 s, no fallback, no alerts
stored prices against the benchmark's: 35,568 compared, 0 different, largest gap 0 CNY/kWh

> python scripts/run_daily_job.py --date 2022-07-19 --mode publish --force-fallback-test                exit 0
"fallback_triggered": true, "fallback_reason": "ForcedFallbackError: requested with --force-fallback-test",
"solver_status": "NOT_SOLVED", "prices": 5928, "alerts": ["fallback_rate"]
> python scripts/run_daily_job.py --mode publish         (default day, 2022-07-19)                      exit 0
"fallback_triggered": false, "solver_status": "OPTIMAL", "solve_seconds": 3.04, "prices": 5928
> python scripts/run_daily_job.py --date 2022-07-12                                                     exit 1
"The model was trained on data up to 2022-07-12, so it cannot price 2022-07-12 honestly"
> python scripts/run_daily_job.py --date 2022-07-21                                                     exit 1
"Pricing 2022-07-21 needs prices and demand for at least the 7 days before it. The data cover ..."
database: 35,568 shadow rows, 5,928 published rows, integrity_check ok

> uvicorn ev_tariff.serving.api:create_app --factory     real server, asked with curl
/health 200   /ready 200 (27 ms)   /tariffs/summary 200 (48 ms)   /tariffs/102 200 (6 ms)   /metrics 200
unknown zone 404   unknown day 404   zone "abc" 422   date "tomorrow" 422   POST 405
```

Monitoring after the last job, on the six days since training:

| Check | Value | Allowed | Status |
|---|---|---|---|
| Forecast error, share of the best simple baseline | 0.946 | up to 1.00 | ok |
| Forecast error, share of the backtest's | 0.898 | up to 1.25 | ok |
| Coverage of the 80% interval | 0.841 | 0.70 to 0.90 | ok |
| Largest input shift (PSI) | 0.089 | up to 0.25 | ok |
| Fallback rate, last 8 jobs | 0.125 | up to 0.05 | **alert**, caused by the forced fallback |
| Solve time, 95th percentile | 3.3 s | up to 30 s | ok |
| Zone-hours expected above the limit | 0.008 | up to 0.10 | ok |

The WAPE measured here, 15.63%, is the holdout figure of Gate 3, reached through a separate code path.

Dashboard: 4.9 MB, one file, no network access needed. Opened in a browser at 1280 and 375 pixels: no console
errors, six charts, each with a table. Tests recompute its headline numbers from the reports, change the reports
and check that every headline number changes, and check that the page template holds no digits.

```
tests in five parallel parts: 73 + 52 + 16 + 47 + 68 = 256 passed, all exit 0
  new here: test_artifacts 21, test_daily_job 16, test_api 37, test_drift 14, test_dashboard 10
> ruff check src tests scripts                           All checks passed!
> ruff format --check src tests scripts                  60 files already formatted
> mypy src                                               Success: no issues found in 42 source files
edition misnamed: 0     C: paths in code: 0
C: free 4,603,547,648    change since start -81,408,000 bytes    within the limit
```

One warning remains: Starlette recommends `httpx2` for its test client. It is not on the approved download list,
and the locked `httpx` works, so it was not added.

**Gate 5: passed.**

### Phase 6

Fresh clone of `b352540`, new environment from `uv.lock`, no data, `EV_TARIFF_RAW_DIR` pointed at an empty folder:

```
> git clone --branch feat/remastered ... ; uv sync --locked --offline --no-install-package uv
> ruff check src tests scripts                           All checks passed!                    exit 0
> ruff format --check src tests scripts                  61 files already formatted            exit 0
> mypy src                                               Success: no issues found in 42 source files   exit 0
> pytest -q (13 files, five parallel parts)
  93 + 52 + 16 + 47 + 66 = 274 passed, 2 skipped, 0 failed, all exit 0
SKIPPED [1] tests\test_data_contracts.py:169: the raw Shenzhen files are not available
SKIPPED [1] tests\test_forecasting.py:216: run the forecast stage first
```

The same commands in this folder, with the raw data present:

```
  73 + 52 + 16 + 47 + 88 = 276 passed, 0 skipped, 0 failed, all exit 0; lint, format and types clean
> uv lock --check                                        Resolved 60 packages                  exit 0
```

Container image, checked without Docker:

```
Dockerfile and .dockerignore: 4 tests (two stages on one base, not root, allow-list content, valid JSON commands)
Dry run: only the files the Dockerfile copies, `uv sync --locked --no-dev`, the same start command
  dev tools installed: none
  without artifacts:  /health 200, /ready 503 "no intact model run, no published tariff", health check command 200
  with artifacts:     /ready 200, /tariffs/102 200
uv sync --locked --dry-run --python-platform x86_64-manylinux_2_28     exit 0, development tools included
  all 59 third-party packages in uv.lock have a wheel for 64-bit Linux
docker build:  [BLOCKED: Confirm Docker disk image is on D:\]  Docker is not installed. CI builds the image on GitHub
```

CI workflow: valid YAML, 4 tests (branches, every check, pinned actions with read-only rights, locked uv version). It has
not run yet, because nothing was pushed.

Branch against `origin/master`: 79 files, no data, model, database or archive. The one CSV is the synthetic zone list.

```
C:\ paths            1, in a saved warning inside the original notebook, same file as on origin/master
possible secrets     1, the same notebook: base64 image data, not in any code cell (false alarm)
edition misnamed     0
C: free 4,602,380,288    change since start -82,575,360 bytes    within the limit
```

**Gate 6: passed**, except for the live image build, which stays blocked as agreed.

### Phase 7

The README's commands, word for word in PowerShell, in a fresh clone of `7f46f56` on `D:`:

```
> . .\scripts\env_d_drive.ps1                               OK: temp and caches point to D:\DEV_CACHE
> python -m venv .venv ; ... pip install uv==0.14.0         Successfully installed uv-0.14.0              exit 0
> .\.venv\Scripts\uv.exe sync --locked                     Installed 59 packages in 2.57s                exit 0
> .\.venv\Scripts\python.exe -m pytest                     282 passed, 3 skipped, 1 warning in 42.86s    exit 0
  C: changed by -405504 bytes
> ... scripts\run_pipeline.py                               from the nine raw files, 361 s                exit 0
> ... scripts\run_daily_job.py --mode publish               2022-07-19, 247 zones, OPTIMAL, alerts []     exit 0
> ... scripts\run_daily_job.py --date 2022-07-19 --mode shadow              OPTIMAL, alerts []            exit 0
> ... scripts\run_daily_job.py --mode publish --force-fallback-test         fallback tariff, 1 alert      exit 0
> ... scripts\run_pipeline.py --use-run 20261224T102301Z-6857b6b4           run_selected                  exit 0
> ... -m uvicorn ev_tariff.serving.api:create_app --factory --port 8000
  /health /ready /docs /tariffs/102 /tariffs/summary /metrics 200, /tariffs/999999 404, server stopped
```

`Invoke-Item` was left out, because it opens a window. The dashboard was checked in the app's own browser instead.

The run rebuilt there against run `20261224T094344Z-6857b6b4`, which the README describes:

```
data_quality_report.json       110 values, 0 differ
elasticity_report.json         372 values, 0 differ
input_reference.json           577 values, 0 differ
optimization_benchmark.json   2113 values, 60 differ, all of them solve times
forecast_report.json          differs only in the optional comparison with a neural network, which was not run there
forecast_predictions.parquet, policy_tariffs.parquet      identical
three model files, optimization_pareto.csv                identical bytes
README written there: one line differs, the one that names the run and the code version
```

Final checks on `c024296`:

```
fresh clone, no data      94 + 52 + 16 + 47 + 75 = 284 passed, 3 skipped (they need the real data or a saved run), 0 failed
this folder, with data    73 + 52 + 16 + 47 + 99 = 287 passed, 0 skipped, 0 failed
ruff check, ruff format (64 files), mypy (44 files)       clean in both places, all exit 0
uv lock --check                                           Resolved 60 packages in 1ms    exit 0
```

README: the results, settings and data tables come from the saved run. 9 tests cover them, the links, the named files and the
command options. They caught 9 of 9 deliberate mistakes. All 35 formulas were rendered with MathJax without an error.

Found and corrected in this phase:

- **A file location rule was broken once.** At 14:57, in Phase 4, one test command was started without the `D:` settings. It
  wrote 18 files with synthetic test data, 5.33 MB, to the temp folder on `C:`. Tests now stay on the project's
  drive in any shell, checked by running 85 of them with the temp folder set to `C:`: no new file there. The
  files are on the deletion list. The folders of pip, uv, conda and Python on `C:` hold no new file.
- **The README hid a fact that this ledger and the dashboard showed:** the historical tariff breaks the average cap in 71
  zones. Both now use the same label and sentence, and a test compares them with the report.
- The README row on local time named a test file that did not check it. The test exists now. It expects the cheapest
  hours to be 0 to 7. Read as UTC, as in the old notebook, they would be 16 to 23.
- The README spoke of CI as if it had already run. It has not, because nothing was pushed.
- The Gate 5 commit was made without a full test run at that moment. The full run passed minutes later on the same code.
- The Gate 6 entry was corrected: its time, one shortened test message, and two claims that said more than had been
  checked.

```
edition misnamed     0
tracked data, models, databases    0 (the one CSV is the synthetic zone list)
C: free 4,616,339,456    change since start -68,616,192 bytes    limit -322,000,000
D: free 133,642,780,672    change since start -1,138,593,792 bytes
```

**Gate 7: passed.** Open: the image build and the first CI run, which both need GitHub or Docker.

### Release: live tour, audit, push, CI

Seven steps requested on 2026-12-24 after Gate 7. Every PowerShell command starts with `. .\scripts\env_d_drive.ps1`.

**Step 1, live tour.**

```
> Invoke-Item artifacts\dashboard_remastered.html                opened in the default browser
stored tariffs                                                   shadow 2022-07-13 to 2022-07-18, published 2022-07-19,
                                                                 5,928 prices per day, integrity ok, so no new job was run
> python -m uvicorn ev_tariff.serving.api:create_app --factory --host 127.0.0.1 --port 8000
  port 8000 was free; runs in the background; logs: D:\DEV_CACHE\tmp\remastered_api.log, remastered_api_err.log
  process 107592, started 19:50:32; stop it with: Stop-Process -Id 107592
GET /health                                          200         edition remastered, answered after 2.5 s
GET /ready                                           200         run 20261224T094344Z-6857b6b4, published day 2022-07-19
GET /tariffs/summary?date=2022-07-18                 404         this day is stored in shadow mode only
GET /tariffs/summary?date=2022-07-18&mode=shadow     200         247 zones, OPTIMAL, average price 0.961 CNY/kWh
GET /tariffs/595?date=2022-07-18&mode=shadow         200         busiest dynamic-price zone, 24 prices, 0.271 to 1.201
GET /metrics                                         200         8 jobs, 1 alert: fallback rate, from the forced fallback test
Stop-Process for the listening process, tried on a second server on port 8001: both of its processes ended
```

**Step 2, audit before the push.**

```
git ls-files         83 files; data, models, artifacts, databases, archives, .env, .venv, nested clone: 0
all commits to push  the same file types: 0; largest file 104 kB
edition misnamed     0
C:\ paths            2, both in this ledger, and one saved warning in the original notebook
secrets              0 token formats and 0 credential assignments in tracked files, 0 in the lines added by the commits
README, dashboard    two points tightened (D-043), rebuilt from the same run, checked at 1280, 760 and 375 pixels
tests                73 + 52 + 16 + 48 + 99 = 288 passed, 0 skipped, 0 failed       all exit 0
ruff check, ruff format (64 files), mypy (44 files)                                 clean, all exit 0
```

**Step 3, push.** Only the feature branch.

```
> git push -u origin feat/remastered                 exit 0      new branch at 0577ecc
> git ls-remote --heads origin                       master still at 29dafab
```

**Step 4, first CI run.** `gh` 2.106.1 is installed and signed in. Run 51604610136 on `0577ecc`: green at the first attempt.

```
Linux (ubuntu-latest)       285 passed, 3 skipped, lint, format and types clean       success
Windows (windows-latest)    285 passed, 3 skipped, lint, format and types clean       success
Container image             built, /health 200, not root                              success
skipped on both: the 3 tests that need the raw files or a saved run. One known warning (Starlette, httpx)
```

**Step 5, `docker-smoke`.** The workflow already built and started the image. That job now follows the request (D-044).

```
checked before the push     yaml.safe_load ok, bash -n on all 10 steps ok, 73 + 52 + 16 + 48 + 100 = 289 passed locally
run 51605174913 on 5236016
  Linux, Windows            286 passed, 3 skipped each, lint, format and types clean   success
  docker-smoke              started after both; image built; no data mounted; /health 200; /ready 503;
                            not root; run_daily_job.py --help works; stopped; nothing pushed to a registry   success
```

**Step 6, handover.** The text for a pull request is in `artifacts/PR_DRAFT.md`, which Git ignores. No pull request was opened.

```
pull request text    all 13 figures compared with artifacts/*.json by script, 0 differences
run 51606742804 on 54bca72
  Linux, Windows     success      docker-smoke     success
README on GitHub     13 tables and 35 formulas rendered, 0 errors. The objective was cut off at the right edge, now two lines
raw data             9 of 9 CSV files byte-identical to the published dataset, compared again with GitHub
live API             http://127.0.0.1:8000/docs   /health   /ready   /metrics   /tariffs/summary
                     /tariffs/summary?date=2022-07-18&mode=shadow   /tariffs/595?date=2022-07-18&mode=shadow
C: free 4,516,192,256    change since start -168,763,392 bytes    limit -322,000,000
D: free 133,654,380,544    change since start -1,126,993,920 bytes
```

**Two more writes to `C:`, found by looking for changed files afterwards:**

- The GitHub CLI kept two downloaded CI logs, 0.12 MB, in its cache folder on `C:`. `scripts/env_d_drive.ps1` now sends that
  cache to `D:` as well (`XDG_CACHE_HOME`), checked with another download. The two files are on the deletion list.
- The syntax check of the CI steps called `bash` from Python. Windows then starts its own `bash.exe`, which is WSL, so the Ubuntu
  installation that D-037 leaves alone ran for a moment. Its virtual disk on `C:` was last written at 20:00:50. WSL has
  stopped and left no swap file. `C:` lost 11 MB between the measurements before and after, all causes together. No
  result depends on it.

The other files that changed on `C:` during the release belong to the browsers, Windows and the assistant's session record.

**Step 7, stop.** The deletion list at the end of this file was measured again. Nothing was deleted, no pull request was opened and
`master` is still at `29dafab`. Two answers are needed: which items to delete, and whether to open or merge the pull request.

**After the approval.** The user approved all eight deletions, the pull request and a merge commit (D-045).

```
> Stop-Process -Id 107592     command line checked first (uvicorn ev_tariff.serving.api); port 8000 closed
deletion                      8 of 8 items, 38,361 files, 0 errors; D:\DEV_CACHE\tmp kept, empty
C: free                         4,509,298,688 before      4,514,803,712 after          +5,505,024 bytes
D: free                       133,696,004,096 before    135,431,278,592 after      +1,735,274,496 bytes
must stay unchanged           data\raw, data\processed, artifacts, .git, .venv, uv cache: identical before and after
git fsck, git status          exit 0, clean, 83 tracked files, none missing
tests after the deletion      73 + 52 + 16 + 48 + 100 = 289 passed, 0 skipped; lint, format and types clean
> gh pr create                exit 0      https://github.com/KaustubhSingh01/EV_Tarrif_AgenAI/pull/1
```

The pull request page shows the merge commit and its checks.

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

**D-021, 2026-12-24 03:29. Forecast design frozen before the holdout was scored.** Config digest
`98b630d22a6521c1`; SHA-256 of `features/build.py` plus `forecasting/*.py`, concatenated: `aec807889942ca3d`.
Until this entry no code had scored 13-18 July with any model built in this phase. The simple baselines had
been scored there earlier, while planning. Design: LightGBM on the residual over the recency-weighted
same-hour mean, pinball loss in kWh, scale = mean of the last 24 h and 72 h, 300 trees; intervals from the
10% and 90% models with conformal calibration in five size classes. *Alternatives tried on the tuning folds:*
direct target (17.74% WAPE against 17.41%), squared-error loss, four other scales, averages of up to 14
models (no better than one), no zone identity (17.47%), GRU (18.18%). *Impact:* the tuning scores are
slightly optimistic, because this design was picked on those days. The holdout is not affected. Five other
random seeds gave 17.47% to 17.58%.

**D-022, 2026-12-24. Plan amendments for Phase 3.** The recency-weighted same-hour mean joins rung 1, because
it is the strongest simple baseline and the winner models its residual. The gate still names the three
baselines from the plan; the winner beats this one too. Baselines are built in `features/build.py`, so
`baselines.py` was not needed; `metrics.py`, `backtest.py` and `neural.py` were added.

**D-023, 2026-12-24 03:30. Work stopped: `C:` is 486 MB below the start, over the 0.3 GB limit.**
*Cause:* a one-line check of the `btc` environment at 03:21 imported PyTorch and pandas together. Python
crashed on exit inside `pyarrow\arrow.dll` (event log: process 55484, 03:22:17) and Windows wrote a 491,593,139-byte
memory dump to the user's `CrashDumps` folder on `C:`. Free space fell by 491,581,440 bytes, so the dump explains
all of it. *Effect on results:* none. The check only printed versions. GPU training imports neither pandas
nor pyarrow and ran without a crash. `btc` was not changed. *Prevention:* no pandas next to PyTorch in that
environment. *Resolved:* the user approved deleting that one file. Its name and size were checked first,
then it was deleted. `C:` went from 4,159,631,360 to 4,651,225,088 bytes free, 33.7 MB below the start. Nine other
crash dumps in that folder are not from this project and were left alone.

**D-024, 2026-12-24. Assumed economics for Phase 4,** all in `configs/pricing_scenarios.yaml`. Energy cost 0.25 /
0.50 / 0.75 CNY/kWh in valley, shoulder and peak hours (the hours with the lowest and highest posted prices),
a peak charge of 1.2 CNY per kW and day, and 2.0 CNY per kWh above the local limit. *Reason:* these levels leave
the historical tariff a gross margin of 47% through 12 July and put only 0.5% of its energy below cost.
*Alternatives:* 0.30 / 0.55 / 0.80 put 7.4% below cost. *Impact:* flat and spiked cost curves with the same average
are swept. Tariffs are billed at the posted price: billing at the volume-weighted price instead changes revenue
by 0.005%.

**D-025, 2026-12-24. Price rules and limits as built.** (1) The ramp limit is per zone, because 17 zones already
use larger steps than the city's 95th percentile. (2) Cap and bounds refer to the average posted price of the last
7 days before takeover, which tracks the following days better than the full average (0.74% against 1.09%
mean gap on the tuning days). (3) The local limit for a day is 0.9 x the highest hourly load before that day, so it
follows zones that gain chargers, and it never uses later data. All policies get the same limits.

**D-026, 2026-12-24. Slopes follow the chord, and negative demand is penalized instead of forbidden.** *Reason:* in
zone 595, 8% of the city's energy, night prices are 0.29 CNY against a usual price of 0.74. A tangent at 0.29
says demand is gone long before the price is back to normal. On 7-12 July this made the problem infeasible
for two zones, and the fallback was used for the whole city. *Evidence on the tuning days, random worlds:* the
chord raises operating value by 1.2% (point QP) and 1.5% (scenario QP). *Impact:* the QP has a solution
whenever the price rules do. The bill-neutral variant uses the same kind of penalty.

**D-027, 2026-12-24. Scenarios and risk.** 30 scenarios. Errors are scaled by the interval width and replayed on
zones of similar size. This gave the best probabilistic score of four generators on 7-12 July (CRPS 0.138 of
load, daily peak 0.080; replaying each zone's own errors by level gave 0.179 and 0.125). Errors are trimmed at
0.5%, because one-off demand jumps from new chargers would otherwise produce five times the real overload.
Overload is priced at its expected value plus a CVaR term. CVaR alone would price a rare overload about ten
times too high. Feeder rows share the expected price response, which cut a coupled day from 76 s to 8 s.

**D-028, 2026-12-24. How policies are judged.** Operating value = margin - peak charge - overload cost. The central case
(-0.5 own, 0.125 cross) carries the main table and the regret. It favours the point QP, which assumes exactly
those values, so gains are also given over 200 random worlds in which no policy knows the elasticities. The
oracle solves a sequence of QPs with the simulator's exact slopes. From two different starts it reached the same
value to the last CNY on the tuning days.

**D-029, 2026-12-24 14:38. Optimizer design frozen before the holdout was scored.** Config digest
`6857b6b469d64f7a`; SHA-256 of `optimization/*.py` plus `simulation/*.py`, sorted and concatenated:
`cbb2e04bdd382a28`. Until this entry no tariff from this phase had been scored on 13-18 July. Smoothness 0.3 and
risk weight 0.25 follow from the rule in PLAN section 9 on 7-12 July. *Seen on the tuning days, before the freeze:*
(1) the scenario QP earns about 0.7% less than the point QP on average over random worlds, but its bad outcomes
are better; (2) almost the whole gain over the historical tariff comes from customers paying about 11% more
per kWh. With the average bill held constant the gain is 0.2% to 0.6%, although overload still falls by 13% to 20%.
Both will be reported in the same way for the holdout, whatever they turn out to be.

**D-030, 2026-12-24 14:57. Additions after the holdout was scored. None changes the design or a tariff.** (1) The
oracle now asserts `p_min <= p_cap <= p_max` itself instead of relying on its valid starting tariff. (2) The OSQP
comparison stops after 4,000 iterations, OSQP's default, instead of 10 seconds. With a time limit its partial
answer depended on the speed of the machine. (3) The report gained hourly prices and loads, the share of limits
in use, and an explicit check of the convex programming rules. *Evidence:* tariffs and trade-off table are
identical to the first scoring. *Impact:* the code hash of D-029 is now `dc825318da9e45c4`; the config digest is
unchanged.

**D-031, 2026-12-24. What "fairness cap" means here, and what it does not.** The mandate caps the plain average of the
24 prices. Every tariff obeys it, yet customers pay about 11% more per kWh, because prices rise in the hours in
which most energy is sold. *Decision:* keep the rule as specified, report the bill effect next to every gain, and
offer the stricter rule as a setting (`fairness: average and bill`). *Impact:* with the stricter rule almost all
of the profit gain disappears. Which rule to run is a business decision, not a modelling one.

**D-032, 2026-12-24. Runs.** A run holds the model and the reports that judged it. It is saved only if all reports
come from the same configuration, the processed data are unchanged since they were checked, and the forecast and
optimization gates passed. It is never overwritten. *Alert limits are not part of the configuration digest,*
because they cannot change a result. *Impact on PLAN.md section 12:* the pointer also holds the manifest's
checksum, so going back to an earlier run needs `run_pipeline.py --use-run RUN_ID` instead of editing the file.

**D-033, 2026-12-24. Daily job.** (1) Benchmark and job call the same function for everything known at midnight, so the
tariffs that go out are the ones that were judged. (2) The price rules stay as they were on the first day of an
unbroken series of tariffs. Otherwise the cap would follow the optimizer's own prices. (3) A missing or damaged
model, an incomplete forecast or a solver problem leads to the fallback tariff. (4) If yesterday's prices are missing,
or the model has already seen the day, nothing is published, because no rule could be checked. (5) A forced
fallback counts in the fallback rate, since that tariff was really stored.

**D-034, 2026-12-24. The stress chart draws three tariffs, the table lists five.** *Reason:* the lines cross, and with
five colors two pairs could not be told apart (color difference 0.4 for color-blind readers, 9.8 for others).

**D-035, 2026-12-24. Prices are stored as solved, not rounded to a payable unit.** *Reason:* rounding would change
tariffs after the holdout was scored. A real operator would add the price step to the optimizer's rules and
score again. Listed under limitations.

**D-036, 2026-12-24. CI does two things more than asked.** It also runs on Windows, where the project is developed, and it
builds and starts the container on GitHub's Linux machine. *Reason:* the image cannot be built here, and this
costs no space on `C:`. Nothing is uploaded to a registry.

**D-037, 2026-12-24. WSL was not used for a Linux test.** An Ubuntu installation exists. Starting it would create a swap
file and grow its virtual disk, by default on `C:`. The first Linux run is the one in CI.

**D-038, 2026-12-24. Dashboard and README share one module, `reporting/results.py`.** Both take their headlines, sentences
and tables from it, so they cannot disagree. (1) The forecast headline now compares the model with the best simple
method (16.5% error) instead of the 7-day mean (17.0%). *Reason:* the first is the harder and fairer comparison. (2) The
gain is split into nights, other hours, and peaks and overloads. *Reason:* it shows that the margin grows only at
night: +1,976 thousand CNY at night, -630 in the other hours, +244 from lower peaks and overloads.

**D-039, 2026-12-24. The README's numbers are generated.** `run_pipeline.py --stages readme` fills four marked parts from the
saved run. *Reason:* finding B9, figures typed in by hand. Tests refuse results in the hand-written text, except as the
text of a link to another study. *Impact:* the stage runs only on request, because it changes a tracked file.

**D-040, 2026-12-24. The dataset is ST-EVCDP, now proven.** All nine CSV files have the same Git hashes as those in the
`datasets` folder of `IntelligentSystemsLab/ST-EVCDP` on GitHub, which is under the MIT License. *Impact:* closes the open
question of the audit about the origin of the files.

**D-041, 2026-12-24. The assumed range of reactions stays, although published ones are stronger.** Two studies report an
average elasticity of -0.76 for Shenzhen (doi 10.1016/j.scs.2024.105836; seen only in search results that quote its
abstract, the paper itself could not be opened) and -0.95 for Beijing (doi 10.1086/739399). The range used here is -0.8 to -0.2. *Decision:* leave it as it
is. *Reason:* it was fixed in Phase 2. Changing it after the test days were scored would mean tuning on the result.
*Impact:* the README names both studies. The stress test shows what stronger reactions do: +13.8% at -1.0 and -14.9% at -1.5,
instead of +31.7%.

**D-042, 2026-12-24. A limitation that had not been written down: drivers stay in their zone.** They can move to other hours,
but not to a neighbouring zone or another operator. *Reason:* the Phase 2 regressions do not measure this, so
any number would be invented. *Impact:* the real gain may be smaller where prices rise faster than next door. The README says so.

**D-043, 2026-12-24. The gain is never shown alone.** The first four headline numbers of the dashboard and the README are now
the gain, what customers pay, the gain if the usual bill may not rise, and the result at the strongest reaction tested
(-1.5, with -1.0 beside it). A test fixes their order. *Reason:* read alone, +30% promises more than the evidence holds.
Figures from other studies are now labelled as second-hand and not verified. Only abstracts were read, the one for Shenzhen
only as quoted in search results. This applies to D-019 and D-041 as well. *Impact:* order and wording. No result changed.

**D-044, 2026-12-24. `docker-smoke` replaces the CI job `image`.** It does the same work, waits for lint, types and tests, uses the
tag `ev-tariff-remastered:ci` and stops the container at the end. Two checks are new: `/ready` must answer 503 without data, and
the daily job must load inside the container. *Also:* the image now holds only `scripts/run_daily_job.py`. *Reason:* the pipeline, the
neural network script and the `D:` drive setup are never used there. *Impact:* the image has been built and run, on
GitHub's machine. Docker is still not installed here, and nothing was written to `C:` for it.

**D-045, 2026-12-24. The release reaches `master` as a merge commit, and both branches stay.** *Reason:* user decision, so the
commit of every phase stays visible. *Impact:* `master` moves from the original notebook (`29dafab`) to the remastered package.
The original stays in the history and in `legacy/`.

## Deleted on 2026-12-24, after user approval

All eight items were deleted permanently. The sizes are the measured change in free space. 1 MB is 1,000,000 bytes.

| # | Item | Freed | Why it was safe |
|---|---|---|---|
| 1 | `D:\PROJECTS\EV_Tarrif_AgenAIn` | 2.7 MB, 60 files | All 31 Git objects and all four working files are in this repo. The outer repo had no commit. The last commit there, `29dafab`, is in the history of `master` |
| 2 | `D:\PROJECTS\EV_Tarrif_AgenAI\EV_Tarrif_AgenAI` | 1.4 MB, 31 files | Stale clone, two commits behind, clean. All 25 Git objects are in this repo |
| 3 | `D:\PROJECTS\EV_Tarrif_AgenAI\.ipynb_checkpoints` | 0.02 MB, 1 file | Identical to the notebook in commit `f61df49` |
| 4 | `D:\PROJECTS\EV_Tarrif_AgenAI\models\stage2_rf_demand_model.pkl` | 1,418.8 MB, 1 file | Old random forest. Less accurate than "same time yesterday" and used by no code. The audit report records its inputs and scores |
| 5 | `C:\Users\Lenovo\AppData\Local\Temp\pytest-of-LENOVO` | 5.4 MB, 18 files | Synthetic test data, written there by mistake (see Phase 7) |
| 6 | Everything inside `D:\DEV_CACHE\tmp` | 272.5 MB, 37,987 files | Test clones, older runs for comparison, scratch scripts, downloaded pages, logs. The empty folder stays |
| 7 | `D:\PROJECTS\EV_Tarrif_AgenAI\tmp` | 39.9 MB, 261 files | Synthetic test data, ignored by Git |
| 8 | `C:\Users\Lenovo\AppData\Local\GitHub CLI\run-log-51604610136-1798122447.zip` and `run-log-51605174913-1798122652.zip` in the same folder | 0.13 MB, 2 files | Copies of CI logs that GitHub keeps. The older logs there are not from this project and stayed |

Together 1,735.3 MB on `D:` and 5.5 MB on `C:`. About 13,000 files of item 6 shared their storage with the package cache or this repo's
Git store. Deleting them freed nothing, and the files that stay were not changed, not even their write protection.

**Kept:** `data\raw\` with all ten files (nine from ST-EVCDP and the untouched ACN file). It was never on this list.
`D:\DEV_CACHE\uv` also stays. It shares its files with `.venv`, so deleting it would free only 23 MB.

`data\processed\` also holds six CSVs from the old notebook (14 MB). They are kept: the audit report
refers to them, and they are not redundant copies of anything in git.
