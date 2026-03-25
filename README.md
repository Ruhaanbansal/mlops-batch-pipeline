# MLOps Batch Pipeline — Internship Task 0

## 1. Project Overview

This pipeline processes OHLCV (Open-High-Low-Close-Volume) trading data to generate a
**rolling mean-based buy signal** and emits structured, machine-readable metrics.

### MLOps Concepts Demonstrated

| Concept | Implementation |
|---|---|
| **Reproducibility** | Deterministic seed (`seed: 42`) stored in `config.yaml`; fixed dataset |
| **Observability** | Structured `run.log` capturing every step + `metrics.json` after every run |
| **Deployment readiness** | Fully Dockerized; single-command execution |
| **Error handling** | `metrics.json` always written (success *and* failure); explicit exit codes |

### Signal Logic

1. Compute a rolling mean over the `close` column with a configurable `window`.
2. Rows where `rolling_mean` is NaN (first `window-1` rows) are **excluded** from all metric calculations.
3. `signal = 1` if `close > rolling_mean`, else `0`.
4. `signal_rate = mean(signal)` over valid (non-NaN) rows only.

---

## 2. Local Run Instructions

```bash
# Install dependencies
pip install -r requirements.txt

# Run the pipeline
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

Or use the Makefile:

```bash
make install
make run
```

---

## 3. Docker Instructions

```bash
# Build the image
docker build -t mlops-task .

# Run the container (prints metrics JSON to stdout)
docker run --rm mlops-task
```

Or:

```bash
make docker-build
make docker-run
```

---

## 4. CLI Reference

```
python run.py --input <csv> --config <yaml> --output <json> --log-file <log>

  --input      Path to OHLCV CSV file (must contain 'close' column)
  --config     Path to YAML config file (keys: seed, window, version)
  --output     Path for output metrics JSON file
  --log-file   Path for structured log file
```

---

## 5. Example `metrics.json` Output

**Success:**
```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 127,
  "seed": 42,
  "status": "success"
}
```

**Failure:**
```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Input data file not found: data.csv"
}
```

---

## 6. Config Reference (`config.yaml`)

```yaml
seed: 42       # NumPy random seed for full reproducibility
window: 5      # Rolling mean window size (must be > 0 and <= dataset rows)
version: "v1"  # Pipeline version tag (appears in metrics.json)
```

---

## 7. Project Structure

```
mlops-batch-pipeline/
├── run.py            # Main pipeline (all logic)
├── config.yaml       # Pipeline configuration
├── data.csv          # Input OHLCV dataset (~10,000 rows)
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container definition
├── Makefile          # Convenience targets
├── metrics.json      # Sample success output
├── run.log           # Sample log output
└── README.md         # This file
```

---

## 8. Edge Cases Handled

| Scenario | Behaviour |
|---|---|
| Config file missing | Error metrics written, exit 1 |
| Invalid YAML syntax | Error metrics written, exit 1 |
| Dataset file missing | Error metrics written, exit 1 |
| Empty dataset | Error metrics written, exit 1 |
| Missing `close` column | Error metrics written, exit 1 |
| Non-numeric `close` | Error metrics written, exit 1 |
| `window` > dataset rows | Error metrics written, exit 1 |
| First `window-1` NaN rows | Excluded from `signal_rate` calculation |
