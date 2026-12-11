# Held–Suarez report: hs-T42L20-separable-001

- config_sha256: `c8f4a12daf5fb5f82cbaecb83b54a1bda3fafe21c9c4b15e4d459a754a4cb88f`
- git_commit: `83efdd8a01ff3c0588c6fa78f2fd83cdc9cbdbf8`
- effective truncation (retained degrees): T42

- reference own tier B: PASS (failed []; ['B4 not checkable (no KE spectrum stored)', 'B5 by construction (single unmodified run, meta.json script_sha256)', 'B2 at endpoints only: rel. change 3.226e-04'])

| tier | verdict |
|---|---|
| A | **INCOMPLETE** |
| B | **PASS** |
| C | **PASS** |

## Tier A: INCOMPLETE

| criterion | verdict | detail | values |
|---|---|---|---|
| A1 | INCOMPLETE | no full-suite result / tests diff evidence |  |
| A2 | INCOMPLETE | no new-test results |  |
| A3 | INCOMPLETE | T21 L10 2-day SI smoke, forced stop + resume at day 1, bit-identical | bit_identical=None |
| A4 | INCOMPLETE | branch pushed; notebook SOLVER_COMMIT is a pushed ancestor of HEAD | pushed_ancestor=None; solver_commit=None |

## Tier B: PASS

| criterion | verdict | detail | values |
|---|---|---|---|
| B1 | PASS | reaches day 1200 without abort/NaN; every resume hash-verified | aborted=0; days_completed=1200; days_total=1200; resumes=0; unverified_resumes=0 |
| B2 | PASS | max_d \|<p_s>(d) - <p_s>(0)\| / <p_s>(0) <= 1e-3 (Gaussian-weighted mean of exp(ln p_s)) | final_rel_change=2.07978e-06; max_rel_change=2.07978e-06; threshold=0.001 |
| B3 | PASS | linear trend across block means: KE <= 10 % of mean, <T> <= 0.5 K | T_block_means=[246.294, 246.244, 246.241, 246.234, 246.199]; T_trend_K=0.0992468; ke_block_means=[128.601, 130.578, 130.219, 129.593, 131.706]; ke_trend=2.61252; ke_trend_frac=0.0200748 |
| B4 | PASS | log-log KE slope over (28, 42] < 0 and KE(42) < KE(28); L = retained (effective) truncation | L=42; ke_L=0.00305928; ke_l0=0.182782; l0=28; slope=-10.4485 |
| B5 | PASS | one configuration hash and one clean commit across every resume | config_sha256=[c8f4a12daf5fb5f82cbaecb83b54a1bda3fafe21c9c4b15e4d459a754a4cb88f]; event_log=True; git_commits=[83efdd8a01ff3c0588c6fa78f2fd83cdc9cbdbf8]; git_dirty=False |

## Tier C: PASS

| criterion | verdict | detail | values |
|---|---|---|---|
| C1 | PASS | zonal-mean u: pattern corr >= 0.98, mass-weighted RMSE <= 2.0 m/s | corr=0.99252; corr_verdict=PASS; rmse=1.16778; rmse_verdict=PASS; sampling_rms=1.12953 |
| C2 | PASS | jet max: magnitude +-10 %, latitude +-4 deg, level +-1 (per hemisphere) | NH={noise: [0.9855, 2.49593, 0], ours: [33.1546, 43.2542, 4], reference: [32.8234, 46.0447, 4], verdicts: [PASS, PASS, PASS]}; SH={noise: [0.58206, 2.36786, 0], ours: [33.2044, 43.2542, 4], reference: [32.6319, 40.4636, 4], verdicts: [PASS, PASS, PASS]} |
| C3 | PASS | zonal-mean T mass-weighted RMSE <= 1.5 K | rmse=0.339775; sampling_rms=0.275737 |
| C4 | PASS | [T'^2], [v'T']: peak +-20 %, peak lat +-5 deg, pattern corr >= 0.9 | TsTs={NH: {ours: [40.7287, 40.4636], reference: [41.8264, 40.4636], verdicts: [PASS, PASS]}, SH: {ours: [42.8287, 40.4636], reference: [40.2324, 37.6731], verdicts: [PASS, PASS]}, corr: 0.991956, corr_verdict: PASS}; vsTs={NH: {ours: [21.4099, 37.6731], reference: [21.4617, 37.6731], verdicts: [PASS, PASS]}, SH: {ours: [21.4993, 37.6731], reference: [21.4397, 34.8825], verdicts: [PASS, PASS]}, corr: 0.998469, corr_verdict: PASS} |
| C5 | PASS | \|NH - SH\| jet: FAIL only if > 10 % and > 3 sigma_block | latitude={mean: 1.11621, per_block: [2.79053, 2.79055, 2.79053, 0, -2.79055], sigma_block: 2.49594, verdict: PASS}; magnitude={mean: 0.778074, per_block: [1.15431, 0.225328, 0.107263, 0.130879, 2.27259], sigma_block: 0.942007, verdict: PASS} |
| C6 | INFO | paper figures 1-3 (no verdict weight) | jet_consistent=True; jet_lat=43.2542; jet_ms=33.1546; jet_sigma=0.225; surface_easterlies=True; tropical_surface_u_mean=-5.63147; vT_peak_lat=37.6731; vT_peak_sigma=0.875 |
