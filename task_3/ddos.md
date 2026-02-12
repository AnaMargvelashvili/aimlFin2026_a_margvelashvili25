
# Task 3 — Web server log file analysis (DDoS detection)

## Data
- Original log URL: http://max.ge/aiml_final/a_margvelashvili25_19582_server.log
- Log file in this repository: `a_margvelashvili25_19582_server.log`

## Goal
Find the time interval(s) of the DDoS attack using **regression analysis** on web server traffic.

## Steps
### 1) Parsing
Each log line contains a timestamp in the format:
`[YYYY-MM-DD HH:MM:SS+04:00]`

The script extracts timestamps using regex and converts them to `datetime`.

### 2) Feature extraction
I aggregated the requests into **requests per minute (RPM)** using resampling:
- Total requests parsed: **73130**
- Time range: **2024-03-22 18:00:01 → 2024-03-22 19:00:59**
- Total minutes: **61**

### 3) Regression analysis (main method)
I built a regression baseline (Linear Regression) to model normal traffic:
- Input feature: time index `t = 0..60`
- Target: `rpm` (requests per minute)
- Residual: `residual = actual_rpm - predicted_rpm`

An anomaly (attack) minute is detected when:
`residual > mean(residual) + 3 * std(residual)`

### 4) Result (DDoS interval)
Both the simple threshold method and the **regression residual method** detected the same attack interval:

✅ **DDoS time interval:**  
**2024-03-22 18:25:00 → 2024-03-22 18:26:59**

Attack minutes:
- 2024-03-22 18:25:00 (7734 RPM)
- 2024-03-22 18:26:00 (7765 RPM)

## Visualizations
### Requests per minute
![RPM](ddos_rpm.png)

### Actual vs regression baseline
![Actual vs Pred](ddos_actual_vs_pred.png)

### Regression residuals + threshold
![Residuals](ddos_residuals.png)

## Source code
- `ddos_analysis.py`

## How to reproduce
From the `task_3` folder run:
```bash
python ddos_analysis.py
