"""Frozen decision policy.

Every drift, retraining and quality-gate criterion lives here as a module constant. They are part of the
submitted source and are intentionally NOT read from the environment: the assignment forbids runtime
settings overriding frozen criteria during replay. Rationale for each value is in DECISIONS.md.
"""

# ---------------- Features / model ----------------
FEATURE_LOOKBACK = 21          # bars needed to compute every feature for one row (20-day windows + 1 return)
MIN_HISTORY_FOR_PREDICTION = 61  # valid bars required to predict (features + 60-label base rate)
LOGIT_C = 0.01                 # strong L2 regularisation (walk-forward winner among C in {0.01, 1})
BASE_RATE_WINDOW = 60          # labels used by the base-rate component (same as instructor baseline)
SHRINK_WEIGHT = 0.5            # final p = 0.5 * logit + 0.5 * base rate
PROB_CLIP = (0.05, 0.95)       # never emit over-confident probabilities (Brier protection)
TRAIN_WINDOW_ROWS = 1000       # most recent labelled rows used for fitting (rolling, adapts to regime)

# ---------------- Data quality ----------------
MAX_INVALID_FRACTION_FOR_TRAINING = 0.10  # snapshot with >10% invalid rows is not used to retrain

# ---------------- Drift ----------------
DRIFT_RECENT_WINDOW = 20       # most recent visible log returns compared ...
DRIFT_REFERENCE_WINDOW = 250   # ... against this many returns ending at the training cutoff
KS_STAT_THRESHOLD = 0.45       # two-sample KS statistic, n=20 vs 250 (~alpha 0.001 critical value; hist. max 0.41)
VOL_RATIO_HIGH = 2.5           # recent std / reference std above this => volatility drift (hist. 99th pct 2.86, fires 2.4% of days on real shocks)
VOL_RATIO_LOW = 0.35           # ... or below this (volatility collapse)
VOLUME_Z_THRESHOLD = 2.5      # |mean recent log-volume - ref mean| / ref std (hist. max 2.24 => never fired 2014-2018)
RETURN_MEAN_Z_THRESHOLD = 4.0  # |mean recent return| / (ref std / sqrt(n)) => trend shift (hist. max 3.37)
DRIFT_FAST_WINDOW = 5          # fast detector for abrupt shifts (replay may be short)
FAST_VOL_RATIO_HIGH = 3.0      # 5-bar std / reference std (hist. 99th pct 2.79; with volume test fires 1.1% of days)
FAST_VOLUME_Z_THRESHOLD = 3.0  # 5-bar mean log-volume shift in reference std units (hist. 99.5th pct 3.05)
PERF_MIN_MATURED = 10          # matured labels required before judging performance drift
PERF_WINDOW = 20               # most recent matured predictions used
PERF_BRIER_MARGIN = 0.05       # model Brier - baseline Brier above this => performance drift
RETRAIN_COOLDOWN_EVENTS = 10   # persisting drift re-triggers retraining at most every N events

# ---------------- Retraining / quality gate ----------------
MIN_TRAIN_ROWS = 300           # labelled valid rows required, else retrain is BLOCKED (and retried later)
GATE_HOLDOUT_ROWS = 60         # most recent labelled rows held out from candidate fitting for the gate
GATE_BRIER_TOLERANCE = 0.005   # candidate Brier <= min(incumbent, baseline) + tolerance
GATE_MAX_CALIBRATION_GAP = 0.10  # |mean predicted p - observed UP rate| on holdout
