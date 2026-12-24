# EV Tariff Optimization - Remastered: master plan

Edition `remastered`, package version `1.0.0+remastered`, branch `feat/remastered`.

This file is the blueprint for Phases 0 to 7. It changes only through an entry in the Decision Log
of [PROGRESS.md](PROGRESS.md), which also holds the live status, measured results and gate evidence.

## 1. What we are building

A day-ahead tariff optimizer for public EV charging in Shenzhen. Each night it forecasts the next
day's charging demand for 247 city zones, then chooses 24 hourly prices per zone that earn the best
margin without breaking price, fairness or capacity limits. An independent simulator, built on a
different demand model, scores every tariff.

The original project was one notebook. The audit in [legacy/AUDIT_REPORT.md](legacy/AUDIT_REPORT.md)
found that it had no optimizer, that its headline results did not hold up, and that it no longer ran
from top to bottom.

### In scope

- Shenzhen zone-level data in `data/raw/UrbanEV/`
- Demand response, forecasting, optimization, evaluation, a daily batch job, a read-only API and an
  HTML report

### Out of scope

- **Caltech ACN sessions.** The raw XLSX stays untouched. It covers another market and currency, has
  no price data, and its timestamps are UTC. It suits a separate future project: *Session-Level Smart
  Charging and Idle-Fee Scheduler*, which would convert times to `America/Los_Angeles` and use the
  drivers' stated departure times and requested energy.
- Reinforcement learning and multi-agent claims.
- Live connections to an operator. Tariffs are written to a local database only.

## 2. Ground rules

1. **Nothing is written to `C:`.** Dot-source `scripts/env_d_drive.ps1` before any command. Free space
   on both drives is logged at every gate. A drop of more than 0.3 GB on `C:` stops the work.
2. **Nothing is deleted without approval.** Candidates are listed in `PROGRESS.md`.
3. **These need approval first:** any push, file deletion, global environment change, Docker install,
   or install into an existing conda environment. Destructive git commands are never used.
4. **Every reported number comes from code that ran.** Reports read saved JSON. Nothing is typed in by
   hand or copied from the old README or notebook.
5. **No silent failures.** Errors are logged and raised, or trigger an explicit, logged fallback.
6. **Naming:** `remastered` everywhere. Only external dataset or paper titles keep their own version
   labels.
7. **Phases run in order.** A phase starts only after the previous gate has passed, been logged and
   been committed. A gate that cannot pass honestly stops the work; it is never loosened.
8. **Never committed:** data, models, databases, caches and generated artifacts.
9. File access uses UTF-8. Console output and logs are ASCII.

## 3. Data

**Source.** ST-EVCDP, published by IntelligentSystemsLab: 247 traffic zones and 18,061 public charging
piles in Shenzhen, 19 June to 18 July 2022, every 5 minutes (8,640 timestamps). The local folder is
called `UrbanEV`, but it is not the later, hourly UrbanEV dataset.

**Time.** Timestamps are Shenzhen local time (`Asia/Shanghai`, no daylight saving). The data supports
this: posted prices are lowest from 00:00 to 07:00 and highest in the late morning and afternoon.

**Units and hourly aggregation.** The unit of `volume` is proven rather than assumed: in zones with
only 7 kW slow chargers, energy divided by active charging time must come out at 7 kW.

| File | Unit per 5-minute row | Hourly rule |
|---|---|---|
| `volume.csv` | kWh | Sum |
| `duration.csv` | Pile-hours of charging | Sum |
| `occupancy.csv` | Piles in use (count) | Mean and max |
| `price.csv` | CNY per kWh | Volume-weighted mean when volume > 0, otherwise simple mean. Both are kept |

**Known quirks, flagged and never clipped:** readings above the pile count, long constant runs, zones
that are mostly zero, a partial first row at 19 June 00:00, and zones whose charger metadata does not
match their measured power.

The pricing flag in `information.csv` is called `dynamic_pricing`.

## 4. Repository layout

```
PLAN.md  PROGRESS.md  readme.md  pyproject.toml  uv.lock  Dockerfile  .dockerignore
.github/workflows/ci.yml
configs/        base.yaml, pricing_scenarios.yaml
scripts/        env_d_drive.ps1, run_pipeline.py, run_daily_job.py, neural_rung.py
src/ev_tariff/
  config.py  logging_utils.py  artifacts.py  pipeline.py  daily.py
  data/          ingest.py, quality.py, panel.py
  features/      build.py
  elasticity/    estimate.py
  forecasting/   splits.py, models.py, conformal.py, metrics.py, backtest.py, neural.py
  optimization/  response.py, rules.py, limits.py, formulation.py, robust.py, guardrails.py, policies.py
  simulation/    evaluator.py, oracle.py, window.py, judge.py, benchmark.py
  monitoring/    drift.py
  reporting/     results.py, dashboard.py, dashboard.html, readme_tables.py
  serving/       store.py, api.py
tests/          one file per contract, plus a synthetic city fixture
legacy/         original notebook, its requirements and the audit report
data/ models/ artifacts/ logs/     local only, never tracked
```

Data flow:

```
raw CSVs -> hourly panel + quality report
              |-> elasticity report -> demand-response band (measured or assumed, always labelled)
              |-> features -> forecast + calibrated intervals
                                 |
     cost, bounds, ramp, cap -> optimizer -> guardrail check -> tariff or fallback -> SQLite -> API
                                                                  |
                                       independent simulator -> benchmark -> HTML report
```

## 5. Phases and exit gates

| Phase | Build | Gate: all must hold |
|---|---|---|
| 0 Consolidation | `D:` caches, one git repo, ignore rules, archive, tracking files | History intact from `29dafab`; `git fsck` clean; data and models ignored and untouched; both tracking files committed |
| 1 Data | Environment, package scaffold, hourly panel, quality report | Imports load from `D:` only and `C:` is stable; 247 zones x 720 hours; contract tests and ruff pass |
| 2 Elasticity | Identification audit, four specifications, two kinds of interval | Report saved with every caveat; wrong-signed and weak-identification guards tested |
| 3 Forecasting | Features, baselines, LightGBM, conformal intervals, neural rung | Winner beats lag 24 h, lag 168 h and the 7-day same-hour mean on pooled WAPE and RMSE; 80% intervals cover 75 to 85%; leakage test passes |
| 4 Optimization | QP, CVaR-QP, guardrails, simulator, policies, ablations, sweeps | Concavity check passes; no price-constraint violations; forced failure triggers the fallback; trade-offs reported in full |
| 5 Operations | Checksummed runs, daily job, drift metrics, API, HTML report | Daily job works in normal and forced-fallback modes; API tests pass; the report has no typed-in numbers |
| 6 Packaging | Dockerfile, CI, full regression run | All synthetic tests pass with no raw data available; lint and type checks clean; no secrets, data or models tracked |
| 7 Handoff | README from artifacts, final ledger | Every README number traces to an artifact; drive usage compared with the start |

Every gate also checks that both tracking files are current, that nothing misnames the edition, and
how much space `C:` has left.

## 6. Demand response (Phase 2)

### The problem

Tariffs here mostly follow the clock, and so does demand. A regression can easily mistake habits for
price response. So the first task is to measure how much price variation is left once habits are
removed.

### Identification audit

1. Zones flagged `dynamic_pricing` against zones whose price really varies.
2. Whether price is a fixed function of the hour, differs between weekdays and weekends, or changes
   across calendar days.
3. Standard deviation of log price left after each set of fixed effects, from loosest to strictest.

### Specifications

`d` is hourly kWh, `p` is the price, and standard errors are clustered by zone.

| Spec | Model |
|---|---|
| E1 | `log(d + k) = zone + hour-of-week + e log p`, with k = 0.1 and 1.0; positive demand only; and a Poisson (PPML) version |
| E1-strict | `log(d + 1) = zone x hour-of-day + date x hour + e log p` |
| E2 | E1 with price interactions for load-peak hours, price-peak hours and CBD zones |
| E3 | E1 with prices 1 and 2 hours before and after, to detect shifting between hours |
| E4 | Linear slope of normalized demand on normalized price, compared with the slope implied by E1 |

Each has a zone-clustered interval and a day-block bootstrap interval. The reported 95% interval is the
wider of the two.

### Decision rule, fixed before the full regressions were run

E1 compares zones that have different daily price shapes, so it can still pick up differences in habits.
E1-strict only uses changes within the same zone and hour across days, so it decides. Its estimate is
used by the optimizer only if **all** of these hold:

1. The estimate is negative and the whole 95% interval is below zero.
2. At least 0.05 standard deviation of log price is left after its fixed effects.
3. Tomorrow's price does not "predict" today's demand (placebo test, 5% level).
4. The sign survives dropping any single zone.

Otherwise the optimizer gets a **calibrated uncertainty band**, labelled as an assumption everywhere it
appears: own-price elasticity from -0.8 to -0.2, and adjacent-hour cross-elasticity from 0 to 0.25. A
positive elasticity can never reach the optimizer.

## 7. Forecasting (Phase 3)

### What the model may know

The tariff for day D is published at 00:00 on day D, using data up to 23:59 on day D-1.

- No input is less than 24 hours older than the hour it predicts.
- Rolling statistics are computed on series already shifted by at least 24 hours.
- Price enters only as the tariff posted in earlier days.
- Zone attributes are static metadata.

A sentinel test overwrites all data from day D onward and requires features and predictions for day D
to stay bit-for-bit identical.

### Splits

Splits are made on timestamps and whole days, for all 247 zones at once.

| Block | Train | Score | Used for |
|---|---|---|---|
| Warm-up | | 19-25 June | Lag history only |
| Fold 1 | 26 June-3 July | 4-6 July | Tuning |
| Fold 2 | 26 June-6 July | 7-9 July | Tuning |
| Fold 3 | 26 June-9 July | 10-12 July | Tuning |
| Locked holdout | 26 June-12 July | 13-18 July | Scored once, after every choice is frozen |

The holdout matches the old notebook's test window. A second test holds out about 20% of zones,
stratified by CBD and `dynamic_pricing`, to measure performance on unseen zones.

### Ladder

| Rung | Model |
|---|---|
| 0 | Zone mean |
| 1 | Lag 24 h; lag 168 h; weekday-aware persistence; mean of lags 24 and 168; same-hour mean of the last 7 days, plain and recency-weighted |
| 2 | LightGBM on demand directly, and on the residual over a rung-1 baseline |
| 3 | Quantile LightGBM (10%, 50%, 90%) with conformal calibration |
| 4 | Small neural network, run with an existing `D:` PyTorch environment that is not modified |

Rung 4 needs a second runtime, so it is promoted only if it improves both pooled WAPE and pooled RMSE by
at least 3% over rung 2 across the tuning folds.

### Interval calibration

Conformal calibration uses only out-of-fold predictions from earlier days inside 4-12 July.

| Scored block | Calibrated on |
|---|---|
| Fold 1 | Nothing: uncalibrated coverage only |
| Fold 2 | 4-6 July |
| Fold 3 | 4-9 July |
| Holdout | 4-12 July |

### Metrics

RMSE, MAE, WAPE, pooled R2 and within-zone R2, both pooled and per zone (median and 90th percentile);
slices for peak, weekend, CBD, dynamic pricing and unseen zones; pinball loss, coverage before and after
calibration, and mean interval width.

## 8. Optimization (Phase 4)

### Decision and demand model

For each day, choose `p[z,t]` in CNY/kWh for every zone `z` and hour `t = 0..23`. The optimizer sees
demand as affine in price:

```
d[z,t](p) = f[z,t] + b[z,t] (p[z,t] - q[z,t]) + sum over 0 < |k-t| <= 2 of g[z,t,k] (p[z,k] - q[z,k])

f   forecast demand            q   reference tariff: the price posted 24 hours earlier
b   own response  < 0          g   shifting from hour k to hour t, symmetric and >= 0
```

`b = e f / m` with own elasticity `e < 0`. `m` is the logarithmic mean of the reference price and the
zone's usual price, so the line follows the chord between the two prices instead of the tangent at the
reference (D-026). For the 139 zones with a constant price, `m = q`. Shifting is capped so that
`sum g <= 0.9 |b|` in every hour: raising a price can move demand to nearby hours but can never create it.
The response matrix `B` is then diagonally dominant, which makes revenue concave. The code still checks
`min eigenvalue of -(B + B')/2 >= 0` before every solve.

### Objective, in CNY per day

```
maximize   sum (p - c) d(p)                 margin over wholesale cost
         - w_ramp    sum (p[t] - p[t-1])^2  smooth prices
         - w_over    mean of sum s          expected energy above the local limit
         - w_tail    CVaR of sum s          the same in the worst scenarios, per zone and day
         - w_peak    mean of sum P[z]       daily peak load of each zone
```

### Constraints

| | Constraint | Rule |
|---|---|---|
| 1 | Price bounds per zone | The wider of the zone's own 1st-99th percentile and the 10th-90th percentile ratio seen in dynamic zones |
| 2 | Hourly ramp, including from yesterday's last hour | The larger of the 95th percentile of hourly steps in dynamic zones and the zone's own 99th percentile |
| 3 | Fairness cap on the average of the 24 prices | The zone's average price in the 7 days before the optimizer took over. The optimizer may move prices between hours but not raise the average |
| 4 | Day-over-day change in average price | At most 25% of the zone's average price |
| 5 | Local limit `d <= C + s`, `s >= 0` | The smaller of the physical limit (piles x 99th percentile kWh per pile-hour) and an assumed grid limit of 0.9 x the highest load the zone carried before that day. Demand below zero, an error of the straight line, is penalized at 10 CNY/kWh (D-026) |
| 6 | Peak `P >= d` | Epigraph form |
| 7 | Optional feeder cap over groups of zones | Off by default, benchmarked as an ablation |

Before any solve, `p_min <= p_cap <= p_max` is asserted for every zone, together with a check that the
ramp limit allows a feasible path from yesterday's last price.

Wholesale cost, the peak charge and the overload penalty are **assumptions** kept in
`configs/pricing_scenarios.yaml`. They are labelled as such and varied in sensitivity sweeps.

### Uncertainty

The flagship policy optimizes over 30 seeded scenarios. Demand scenarios reuse real 24-hour blocks of
out-of-sample forecast errors, so errors stay correlated across hours and zones. Errors are stored relative
to the interval width, replayed on zones of similar size, and trimmed at 0.5% (D-027). Elasticities are
drawn per zone from the Phase 2 band. Overload risk enters as CVaR in exact Rockafellar-Uryasev form:

```
CVaR = tau + 1 / ((1 - a) M) sum over m of u[m]      u[m] >= overload[m] - tau,   u[m] >= 0
```

### Guardrails

A tariff is published only if the solver reports `OPTIMAL` or `OPTIMAL_INACCURATE` **and** a separate
NumPy check confirms finite prices, bounds, ramp, fairness cap and day-over-day change. Anything else logs
a structured alert and publishes the static fallback tariff with `fallback_triggered = true`. The fallback
needs no solver and satisfies the same constraints. Building the problem is covered too, so a broken
forecast also ends in the fallback.

## 9. Independent evaluation (Phase 4)

The simulator starts from demand that really happened and never sees the forecast or the affine model.

- **Own response:** constant elasticity, `actual demand x (p / actual price)^e`.
- **Shifting:** a logit split between hours up to 2 apart. It moves energy and never creates it.
- **Noise:** multiplicative, seeded, and shared by all policies so comparisons are paired.
- **Anchor:** at the actual historical prices it returns actual demand exactly. A test enforces this.
- **Two kinds of truth:** the central case uses the middle of the elasticity band for every zone and carries
  the main table and the regret. 200 random worlds draw every zone's elasticities from the band and add 5%
  noise; the intervals come from them and from resampling the days.

Policies, all scored on the same days with the same cost and currency:

| Policy | Role |
|---|---|
| `historical_actual` | What the operator really charged |
| `flat_reference` | One flat price at the zone's average, which is also the fairness cap |
| `flat_at_cap` | Flat at the maximum price. Breaks the fairness cap on purpose, as a control |
| `tou_heuristic` | Static time-of-use tariff, also the fallback |
| `point_qp` | Optimizer with point forecasts |
| `stochastic_cvar_qp` | Flagship |
| `oracle_perfect_foresight` | Knows actual demand and the simulator's response. Same bounds, ramp and fairness cap as the compliant policies |

Policies are scored on operating value: margin minus the peak charge minus the overload cost. The oracle
starts from the best compliant tariff of each zone and is improved step by step, so regret (oracle value
minus policy value) cannot be negative. A second start from the flat tariff checks that it finds the same
answer.

Reported for each policy: margin and lift, regret, average price paid, peak load, peak-to-average ratio,
load factor, overload in % of hours and in kWh, price volatility, solve time, solver status and
fallbacks. With only six holdout days, gains carry intervals. Ablations: feeder coupling, and the
fairness cap off, as specified, and combined with a stricter bill-neutral cap. Sweeps: elasticity, cost
shape, grid limit, and the profit-peak trade-off.

Optimizer weights are chosen on 7-12 July only: the largest smoothness and risk weights that cost at most
0.5% of operating value.

## 10. Operations (Phase 5)

- **Runs:** `artifacts/runs/<run_id>/manifest.json` records the git commit, config hash, dataset hashes,
  versions, metrics and a SHA-256 for every file. Models load only after their checksum matches.
  `artifacts/latest_run.json` points to the current run. A run is saved only if its reports share one
  configuration, the data are unchanged and Gates 3 and 4 passed (D-032).
- **Daily job:** `scripts/run_daily_job.py --date ... --mode shadow|publish [--force-fallback-test]`
  writes to SQLite. It refuses a model trained on or after the target date, and days whose previous day has
  no data. Any other failure leads to the fallback tariff. It shares the code that collects what is known at
  midnight with the benchmark, so both give the same tariffs (D-033).
- **Monitoring:** rolling WAPE against the baseline, interval coverage, fallback rate, solve time,
  overload alerts and input drift (PSI).
- **API:** read-only FastAPI service with `/health`, `/ready`, `/tariffs/{zone_id}`, `/tariffs/summary`
  and `/metrics`.
- **Report:** one self-contained HTML file built from saved JSON.

## 11. How each audit finding is eliminated

| Finding | Eliminated by |
|---|---|
| B1 wrong lags | Hourly panel; a test checks that lag 24 is exactly 24 hours |
| B2 UTC as local time | ACN excluded; time zone recorded and tested |
| B3 fake revenue gain | Simulator with demand response; every policy billed the same way; no idle fees |
| B4 undefined names | Package instead of a notebook; ruff and mypy in CI |
| B5 model worse than persistence | Gate 3 requires beating three baselines |
| B6 price set after the session | Tariffs use only information available before the day starts |
| B7 batch scaling | No batch scaling; a test solves one zone alone and gets the same tariff |
| B8 forecast unused | Forecasts feed the optimizer; a test changes one and sees the other change |
| B9 typed-in KPIs | Reports read artifacts; tests compare them |
| B10 missing ignore rules | Anchored ignore rules; a test checks that no data or model file is tracked |
| B11 unpinned packages | `pyproject.toml` and `uv.lock` |
| B12 split inside a timestamp | Whole-day splits; a test checks row counts and overlap |
| B13, B14 dropped or clipped sessions | ACN excluded; the quality report flags and never clips |
| B15 hidden overload | Over-capacity flag kept in the panel |
| B16 monitoring copied the output | Monitoring compares forecasts with actuals; a test checks that the outputs differ |
| Constant elasticity pins prices at the cap | Cost, capacity, fairness cap and shifting; a test checks that tariffs are not all at the maximum |

## 12. Rollback

- Each passed gate is one commit. To undo a phase, use `git revert`, or branch from the last good gate.
- Generated output is grouped by run. `python scripts/run_pipeline.py --use-run RUN_ID` goes back to an earlier one.
- The original history, notebook, data and clones stay on disk until their removal is approved.
- If the optimizer, a model or a check fails in the daily job, the static fallback tariff is used.
