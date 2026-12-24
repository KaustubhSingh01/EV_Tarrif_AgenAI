# EV Tariff Optimization — Remastered

Sets the next day's charging prices for every public charging zone in Shenzhen: 24 hourly prices per zone,
fixed at midnight. A forecast predicts demand, a convex optimizer chooses prices within strict price and
fairness rules, and a separate simulator judges them on days that neither has seen.

<!-- Parts between start and end markers are generated: python scripts/run_pipeline.py --stages readme -->
<!-- headline:start -->

| Test days 2022-07-13 to 2022-07-18 | Result | Detail |
| --- | ---: | --- |
| Operating value against the historical tariff | **+30%** | +25% to +35% in 200 simulated worlds |
| What customers pay per kWh | **+11.3%** | 0.83 to 0.92 CNY |
| Operating value if the usual bill may not rise | **+1.8%** | margin -1.4% |
| Operating value if drivers react more strongly | **-14.9%** | at an elasticity of -1.5, +13.8% at -1.0 |
| Operating value against a flat tariff with the same daily average | **+14%** | +11% to +16% in 200 simulated worlds |
| Energy above the assumed grid limit | **-53%** | 137 to 65 MWh |
| Forecast error (WAPE) | **15.6%** | 16.5% for the best simple method |

<!-- headline:end -->

Operating value is the margin on the energy sold, minus charges for peak load and for energy above the local
limit.

**These gains are simulated.** The demand is real. Costs, grid limits and the way drivers react are assumptions,
because the data contain none of them. Most of the gain comes from dearer nights, the busiest hours, so customers
pay more on average. If their usual bill may not rise, little of the gain is left. If drivers react far more
strongly than assumed, it turns into a loss. See [Limitations](#limitations).

## Quick start

Needs Python 3.12. On Windows, in PowerShell:

```powershell
. .\scripts\env_d_drive.ps1              # keeps caches and temporary files on D:, for this window only
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install uv==0.14.0
.\.venv\Scripts\uv.exe sync --locked     # exact versions from uv.lock
.\.venv\Scripts\python.exe -m pytest     # runs on a small synthetic city, needs no data
```

Without a `D:` drive, leave out the first line. On Linux, also write `.venv/bin/` instead of `.\.venv\Scripts\`.
CI runs the tests on both systems. All results below were computed on Windows.

For the real results, copy the CSV files from the `datasets` folder of
[ST-EVCDP](https://github.com/IntelligentSystemsLab/ST-EVCDP) to `data/raw/UrbanEV/`. Then:

```powershell
.\.venv\Scripts\python.exe scripts\run_pipeline.py                    # every result, from the raw files
.\.venv\Scripts\python.exe scripts\run_daily_job.py --mode publish    # the tariff for the next day
Invoke-Item artifacts\dashboard_remastered.html                       # the results as charts
.\.venv\Scripts\python.exe -m uvicorn ev_tariff.serving.api:create_app --factory --port 8000
```

The last command serves the tariffs at `http://127.0.0.1:8000`, with a description of the API under `/docs`.

## Results

<!-- results:start -->

Run `20261224T094344Z-6857b6b4`, code version `9d3498301e80`.

### The tariffs compared

Sorted by what customers pay. This is the central case, in which every zone reacts in the middle of the assumed range. The headline above averages 200 worlds with random reactions.

| Tariff | Operating value, thousand CNY | Against historical | Price paid, CNY/kWh | Zone peaks, MW | Above limit, MWh |
| --- | ---: | ---: | ---: | ---: | ---: |
| Optimizer, usual bill held constant | 5,104 | +1.8% | 0.829 | 200.2 | 79 |
| Historical tariff, breaks a price rule | 5,013 | +0.0% | 0.830 | 209.5 | 137 |
| Time of use | 5,340 | +6.5% | 0.851 | 205.6 | 127 |
| Flat, same daily average | 5,764 | +15.0% | 0.876 | 202.2 | 97 |
| **Risk-aware optimizer (used)** | 6,604 | +31.7% | 0.923 | 195.7 | 65 |
| Optimizer, single forecast | 6,688 | +33.4% | 0.929 | 195.4 | 67 |
| Perfect foresight | 7,011 | +39.9% | 0.946 | 192.0 | 52 |
| Optimizer without the average cap, breaks a price rule | 9,747 | +94.4% | 1.122 | 196.0 | 66 |
| Flat at the highest price, breaks a price rule | 10,346 | +106.4% | 1.161 | 195.1 | 66 |

The historical tariff was not made under these rules. On at least one test day it breaks them: bounds in 1 zone, average cap in 71 zones, day-over-day change in 71 zones.

**Where the gain comes from.** 45% of the energy is sold from 00:00 to 08:00. There the price paid goes from 0.70 to 0.99 CNY/kWh and the margin changes by +1,976 thousand CNY. In the other hours the price goes from 0.94 to 0.87 and the margin changes by -630 thousand. Peak charges and overloads account for the remaining +244 thousand. This is possible because the rule caps the plain average of the 24 hourly prices: a dearer hour with many customers can be offset by a cheaper hour with few.

### If the assumptions are wrong

Each tariff was set without knowing how drivers would react. At an elasticity of -1.5 the risk-aware tariff ends -14.9% against the historical one, the single-forecast tariff -23.7%. All values are operating value against the historical tariff.

| True elasticity | Risk-aware optimizer (used) | Optimizer, single forecast | Flat, same daily average | Time of use |
| --- | ---: | ---: | ---: | ---: |
| -1.5 | -14.9% | -23.7% | -0.4% | -4.2% |
| -1.0 | +13.8% | +11.5% | +7.8% | +1.8% |
| -0.6 | +28.5% | +29.4% | +13.7% | +5.8% |
| -0.4 | +34.1% | +36.6% | +15.8% | +6.9% |
| -0.2 | +34.7% | +37.4% | +15.9% | +7.0% |
| 0.0 | +34.8% | +37.7% | +15.7% | +6.9% |

Other costs and limits, which the optimizer is told about:

| Assumption | Risk-aware optimizer (used) | Flat, same daily average | Time of use |
| --- | ---: | ---: | ---: |
| As assumed | +31.7% | +15.0% | +6.5% |
| Energy costs the same all day | +44.0% | +21.0% | +9.2% |
| Larger gap between night and peak costs | +27.3% | +12.8% | +5.5% |
| Grid limit at 0.8 x the past peak instead of 0.9 | +48.0% | +23.1% | +10.8% |
| Grid limit at 1.0 x the past peak instead of 0.9 | +27.7% | +13.0% | +5.8% |
| Grid limit at 1.1 x the past peak instead of 0.9 | +27.4% | +12.8% | +5.8% |

### Demand forecast

| Forecast | WAPE | RMSE, kWh | WAPE in 49 hidden zones |
| --- | ---: | ---: | ---: |
| Same hour last week | 22.25% | 348.6 | 23.06% |
| Same hour yesterday | 19.04% | 262.4 | 18.85% |
| Same hour, mean of 7 days | 16.98% | 241.8 | 17.65% |
| Same hour, recent days weigh more | 16.51% | 227.5 | 16.76% |
| **LightGBM, correcting that mean (used)** | 15.63% | 223.7 | 16.14% |

WAPE is the sum of all errors divided by total demand. For the last column, a second copy of the model was trained without 49 of the 247 zones, to see how it does in a new place. The 80% interval covered 84.1% of the hours, 77.0% before calibration.

### Price response

Tariffs follow the clock, and so do drivers, so comparing hours shows an association, not an effect. Comparing the same zone and hour across days is stricter. It gives -1.26 with a 95% interval from -3.30 to 0.78. That settles nothing, so the optimizer uses an assumed range instead: -0.8 to -0.2. It is an assumption, not a measurement.

| Comparison | Elasticity | 95% interval |
| --- | ---: | ---: |
| Across days (decides) | -1.26 | -3.30 to 0.78 |
| Across days, Poisson | -0.52 | -1.44 to 0.40 |
| Across hours | -0.46 | -0.73 to -0.19 |
| Across hours, Poisson | -0.31 | -0.49 to -0.13 |

<!-- results:end -->

## How it works

```text
 Raw CSV files, one value every 5 minutes
        |
        v
 Hourly table per zone, units and time zone checked
        |
        +------------------------+------------------------+
        v                        v                        v
 Price response           Demand forecast          Price rules and limits
 measured, or assumed     with an 80% interval     from earlier prices and loads
        |                        |                        |
        +------------------------+------------------------+
                                 v
 Optimizer: one convex program for all zones, with demand and reactions drawn as scenarios
                                 |
                                 v
 Check without the solver ---- no solution, or a rule is broken ----> time-of-use tariff
        |                                                                    |
        +------------------------+-------------------------------------------+
                                 |
        +------------------------+------------------------+
        v                                                 v
 Benchmark: simulator on the real                  Daily job: database, monitoring,
 demand of unseen days                             read-only API
        |
        v
 Saved run with checksums ----> dashboard and this README
```

| Step | Code in `src/ev_tariff/` |
|---|---|
| Hourly table, unit and quality checks | `data/` |
| Price response | `elasticity/` |
| Inputs, forecast, calibrated intervals | `features/`, `forecasting/` |
| Price rules, optimizer, fallback | `optimization/` |
| Simulator and benchmark | `simulation/` |
| Saved runs, daily job, monitoring, API | `artifacts.py`, `daily.py`, `monitoring/`, `serving/` |
| Dashboard and README | `reporting/` |

The forecast for an hour uses nothing newer than the same hour one day earlier. Every choice was made on earlier
days, and frozen before the test days were scored.

## The optimization problem

For every zone $z$ and hour $t$, choose the price $p_{zt}$. The optimizer sees demand as a straight line around
yesterday's posted price $q$. In scenario $m$:

```math
d^m_{zt}(p) = f^m_{zt} + b^m_{zt}\,(p_{zt}-q_{zt}) + \sum_{0<|k-t|\le 2} g^m_{ztk}\,(p_{zk}-q_{zk}),
\qquad
o^m_z(p) = \sum_t \max\big(d^m_{zt}(p)-C_z,\;0\big)
```

Here $f$ is the forecast plus a real forecast error from an earlier day, $b<0$ is the reaction to the hour's own
price, $g\ge 0$ is demand moving to hours nearby, and $o$ is the energy above the local limit $C_z$. The
optimizer maximizes, with $\mathbb{E}$ as the average over all $M$ scenarios:

```math
\begin{aligned}
&\mathbb{E}\Big[\sum_{z,t}(p_{zt}-c_t)\,d_{zt}\Big]
-\lambda_{peak}\,\mathbb{E}\Big[\sum_z \max_t d_{zt}\Big]
-\lambda_{over}\,\mathbb{E}\Big[\sum_z o_z\Big] \\
&\quad -\lambda_{tail}\sum_z \mathrm{CVaR}_\alpha(o_z)
-\lambda_{ramp}\sum_{z,t} v_z\,(p_{zt}-p_{z,t-1})^2
\end{aligned}
```

These are the margin over the energy cost $c_t$, the daily peak of each zone, the expected overload, the overload
in the worst scenarios, and uneven prices, weighted by the zone's average demand $v_z$. CVaR, the mean of the
worst $1-\alpha$ of the scenarios, is written in the exact form of Rockafellar and Uryasev:

```math
\mathrm{CVaR}_\alpha(o_z) = \min_{\tau}\;\tau + \frac{1}{(1-\alpha)M}\sum_{m}\max\big(o^m_z-\tau,\;0\big)
```

Every published tariff must keep four rules:

```math
\begin{aligned}
p^{min}_z \le p_{zt} &\le p^{max}_z && \text{price bounds} \\
|p_{zt}-p_{z,t-1}| &\le r_z && \text{largest hourly step, starting from yesterday's last price} \\
\tfrac{1}{24}\textstyle\sum_t p_{zt} &\le \bar{p}_z && \text{anti-gouging cap: the zone's usual average price} \\
\big|\tfrac{1}{24}\textstyle\sum_t p_{zt}-\mu_z\big| &\le \delta_z && \text{change from yesterday's average } \mu_z
\end{aligned}
```

These limits come from prices the zones have already seen. If the cap asks for a larger drop than the last rule
allows, the cap wins.

**Why the solution is the best one.** At most nine tenths of the demand lost in an hour can move to other hours, so
$|b|$ always outweighs the sum of $g$. The matrix $B$ of all $b$ and $g$ then makes the margin concave, and the
other terms are convex penalties. The problem is a convex quadratic program, and what the solver finds is the
global optimum. The code checks this before every solve: the smallest eigenvalue of $-(B+B^\top)/2$ must not be
negative, and CVXPY must accept the problem under its rules for convex programs (DCP). With a single scenario
and no CVaR term, the same code gives the single-forecast optimizer in the tables.

<!-- settings:start -->

| Symbol | Meaning | Value | Origin |
| --- | --- | --- | --- |
| $c_t$ | Energy cost | 0.25 CNY/kWh from 00:00 to 08:00, 0.75 from 10:00 to 12:00 and 14:00 to 19:00, 0.5 otherwise | assumed |
| $\lambda_{peak}$ | Peak charge | 1.2 CNY per kW and day, per zone | assumed |
| $\lambda_{over}$ | Price of overload | 2.0 CNY per kWh above the local limit | assumed |
| $C_z$ | Local limit | 0.9 x the highest load the zone has carried before | assumed |
| $b, g$ | Price response | own-price elasticity -0.8 to -0.2, shifting to neighbouring hours 0.0 to 0.25 | assumed |
| $\lambda_{tail}$ | Extra price of overload in the worst scenarios | 0.5 CNY per kWh | chosen on 2022-07-07 to 2022-07-12 |
| $\lambda_{ramp}$ | Penalty on price steps | 0.3 | chosen on 2022-07-07 to 2022-07-12 |
| $M$ | Scenarios | 30 | fixed |
| $\alpha$ | CVaR level | 0.9 | fixed |

<!-- settings:end -->

**What happens after the solve.** A tariff is published only if the solver reports success and a separate check in
plain NumPy finds all rules kept. In any other case, a time-of-use tariff that needs no solver goes out, and the
reason is logged.

**Who judges.** The simulator starts from the demand that really happened and never sees the forecast. Its drivers
follow a constant elasticity and split between hours by a logit rule, a different form from the optimizer's
straight lines. At the prices that were really charged, it returns the real demand exactly. "Perfect foresight"
knows this simulator and the real demand. It shows about how much a tariff within the rules could earn at most.

## Daily operation

```powershell
.\.venv\Scripts\python.exe scripts\run_daily_job.py --date 2022-07-19 --mode shadow     # store, do not publish
.\.venv\Scripts\python.exe scripts\run_daily_job.py --mode publish --force-fallback-test
.\.venv\Scripts\python.exe scripts\run_pipeline.py --use-run RUN_ID                     # back to an earlier run
```

The job uses the model of the saved run after checking every checksum. It shares its view of prices and limits with
the benchmark, so it sets the same tariffs that were tested. It refuses days the model was trained on, and days whose
previous day has no data.

| Request | Answer |
|---|---|
| `GET /health` | The service is running |
| `GET /ready` | Whether a checked run and a published tariff exist |
| `GET /tariffs/{zone_id}?date=` | The 24 prices of a zone. The latest published day by default |
| `GET /tariffs/summary?date=` | One day for all zones |
| `GET /metrics` | Forecast error, interval coverage, input drift, fallback rate, solve time, expected overload |

Alert limits are in `configs/base.yaml`. The [Dockerfile](Dockerfile) packs the API without data or models, which
are mounted. The development machine has no Docker, so CI builds the image on GitHub, starts it without data and
checks that it answers. No image is published.

## Data

The demand and prices come from ST-EVCDP by IntelligentSystemsLab, published under the MIT License. The files used
here are identical to the published ones, compared by Git hash. The local folder is called `UrbanEV`, but this is not
the later UrbanEV dataset, which covers other months.

<!-- data:start -->

| ST-EVCDP |  |
| --- | --- |
| Period | 2022-06-19 to 2022-07-18, every 5 minutes |
| Time zone | Asia/Shanghai |
| Zones | 247 |
| Public charging piles | 18,061 |
| Time stamps | 8,640 |
| Hourly table | 177,840 rows, 0 missing values |
| Posted prices | 0.25 to 1.47 CNY per kWh, changing over time in 108 zones |

| File | Unit | Turned into hours by | Check |
| --- | --- | --- | --- |
| `volume.csv` | kWh per interval | sum | energy per active pile-hour in slow-only zones equals a 7 kW charger |
| `duration.csv` | pile-hours per interval | sum | active time never exceeds one hour per pile and hour |
| `occupancy.csv` | piles in use | mean and max; utilization is mean / pile count | every reading is a whole number |
| `price.csv` | CNY per kWh | volume-weighted mean when volume > 0, otherwise simple mean | documented by the dataset authors; the observed range is plausible |
| `distance.csv` | km | one fixed value | matches the great-circle distance between zone centres |

<!-- data:end -->

`time.csv` holds the time stamps, `adj.csv` the neighbouring zones, and `information.csv` the number of piles, the
coordinates and the pricing flag, which is called `dynamic_pricing`. Unusual readings are flagged and never changed.

The original notebook also used charging sessions from Caltech (ACN-Data). They are left out: they cover another
market and currency and contain no prices.

## What changed from the original notebook

The original was one exploratory notebook. [An audit](legacy/AUDIT_REPORT.md) found that it had no optimizer, that
its headline figures did not hold up, and that it no longer ran. Those figures are withdrawn.

| Problem in the notebook | Now | Tested in |
|---|---|---|
| Rows five minutes apart were shifted as if they were hours, so "24 hours ago" was two hours ago | Hourly table, lags in real hours | `test_features_no_leakage.py` |
| UTC times were read as local time | Shenzhen local time throughout, confirmed by the price pattern | `test_data_contracts.py` |
| The revenue gain assumed that drivers ignore prices, and only the new tariff was credited with idle fees | Drivers react in the simulator, and every tariff is billed the same way | `test_simulator_monotonicity.py` |
| A random forest of more than a gigabyte did worse than repeating yesterday's demand | A small model, saved only if it beats the simple methods | `test_artifacts.py` |
| Forecasts never reached the prices | Prices are optimized on the forecast | `test_optimization_invariants.py` |
| Prices depended on how a session ended and on the other sessions in the batch | Prices are fixed at midnight, and a zone priced alone gets the same tariff | `test_optimization_invariants.py` |
| No optimizer, although the text described learning agents | A convex program, checked before and after each solve, with a fallback | `test_guardrails_fallback.py` |
| Key figures were typed in by hand | The dashboard and this page are written from saved reports | `test_dashboard.py`, `test_readme.py` |
| Training and test data were split in the middle of a time stamp | Whole days, for all zones at once | `test_forecasting.py` |
| Unusual readings were clipped or dropped, which hid overloads | They are kept and flagged | `test_data_contracts.py` |
| The monitoring file was a copy of the pricing output | Monitoring compares forecasts with what really happened | `test_daily_job.py` |
| It stopped with an error on a clean run, and packages were missing or unpinned | A package with a lockfile. CI checks it on Linux and Windows | [`ci.yml`](.github/workflows/ci.yml) |
| Nothing kept data and models out of the repository | Ignore rules, and a test for them | `test_repository.py` |

## Limitations

- **One month, six test days.** No other season, no holiday, and no slow adaptation to new prices.
- **The reaction of drivers is assumed.** Prices follow the clock, and so do drivers. Too few prices change from day
  to day to tell the two apart, so the strict comparison settles nothing. The stress test shows what stronger
  reactions mean: the gain shrinks, and with very strong ones it turns into a loss.
- **Other studies are context, not evidence.** Two report average elasticities near or beyond the strong end of the
  range used here: [-0.76 in Shenzhen](https://doi.org/10.1016/j.scs.2024.105836) and
  [-0.95 in Beijing](https://doi.org/10.1086/739399). These are second-hand figures, not verified here. Only abstracts
  were read, and the one for Shenzhen only as quoted in search results. No setting or result is based on them.
- **Costs and grid limits are assumed.** The energy cost $c_t$ stands in for a wholesale price. No official tariff
  schedule for Shenzhen in 2022 was found.
- **The anti-gouging cap protects less than it seems.** It caps the average of the posted prices, not what customers
  pay, and the optimizer uses that room at night. `fairness: average and bill` in `configs/pricing_scenarios.yaml`
  keeps the usual bill from rising as well. The first table shows how little gain is then left.
- **The risk-aware optimizer is insurance.** It earns slightly less than the single-forecast one if drivers react as
  assumed, and loses less if they react strongly.
- **Drivers stay in their zone.** They can move to other hours, but not to a neighbouring zone or another operator.
- **Zones, not people.** The data have no sessions or customers, so effects on single groups cannot be seen.
- **The model is not retrained.** The daily job uses the model that was tested, trained up to the day before the test
  days. A live system would retrain regularly and test again.
- **Prices are not rounded** to whole fen.
- **No live trial yet.** Only an experiment can confirm the gains, such as a switchback trial that alternates tariffs
  by day in similar zones.

## Project files

| Path | Content |
|---|---|
| `configs/` | All settings, checked when loaded |
| `src/ev_tariff/` | The package |
| `scripts/` | Pipeline, daily job, `D:` drive setup, optional comparison with a neural network |
| `tests/` | Tests on a synthetic city. A few more run when the real data are there |
| `legacy/` | The original notebook and its audit |
| [PLAN.md](PLAN.md) | Design and acceptance gates |
| [PROGRESS.md](PROGRESS.md) | Evidence for every gate, and the reasons for each decision |

## Sources

- Dataset: Qu, Kuang, Wang, Li and You, [A Physics-Informed and Attention-Based Graph Learning Approach for Regional
  Electric Vehicle Charging Demand Prediction](https://doi.org/10.1109/TITS.2024.3401850), IEEE Transactions on
  Intelligent Transportation Systems, 2024.
- Context only, price response in Shenzhen: Kuang, Zhang, Qu, You, Zhu and Li, [Unravelling the effect of electricity
  price on electric vehicle charging behavior](https://doi.org/10.1016/j.scs.2024.105836), Sustainable Cities and
  Society, 2024.
- Context only, price response in Beijing: Zhao, Chen, Qiu and Deng, [Impact of Charging Price Subsidies on the
  Charging Behavior of Heterogeneous Electric Vehicle Drivers](https://doi.org/10.1086/739399), Journal of the
  Association of Environmental and Resource Economists, 2026.
