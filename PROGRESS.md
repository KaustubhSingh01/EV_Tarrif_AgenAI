# EV Tariff Optimization - Remastered: progress ledger

Status, evidence and decisions for the rebuild described in [PLAN.md](PLAN.md). Times are local
(UTC+05:30). Numbers are pasted from command output.

## Resume anchor

| | |
|---|---|
| **Current phase and step** | Phase 0, step 0.4: commit the consolidated repo |
| **Last completed gate** | None yet |
| **Next exact action** | Commit Phase 0, run the Gate 0 checks, then start Phase 1 with `D:\ANACONDA\python.exe -m venv .venv` |
| **Active blockers** | None |
| **Pending approvals** | Deletions (see the last section); Docker install, needed only for a live image build |

Every new shell starts with:

```powershell
. .\scripts\env_d_drive.ps1
```

## Phase checklist

`[ ]` pending, `[~]` in progress, `[x]` verified, `[!]` blocked

- [~] **Phase 0** Environment discovery and consolidation
- [ ] **Phase 1** Environment, scaffold, data contracts
- [ ] **Phase 2** Elasticity and identification audit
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
