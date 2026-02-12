import re
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

LOG_FILE = "a_margvelashvili25_19582_server.log"

# timestamp like: [2024-03-22 18:01:11+04:00]
TS_RE = re.compile(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})[+-]\d{2}:\d{2}\]")


def parse_timestamps(path: str) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = TS_RE.search(line)
            if not m:
                continue
            ts = pd.to_datetime(m.group(1), format="%Y-%m-%d %H:%M:%S", errors="coerce")
            if pd.isna(ts):
                continue
            rows.append(ts)

    if not rows:
        raise ValueError("No timestamps parsed. Check TS_RE regex.")
    return pd.DataFrame({"ts": rows}).sort_values("ts")


if __name__ == "__main__":
    # 1) Parse log
    df = parse_timestamps(LOG_FILE)
    print("Parsed rows:", len(df))
    print("First ts:", df["ts"].iloc[0])
    print("Last ts:", df["ts"].iloc[-1])

    # 2) Aggregate requests per minute
    rpm = df.set_index("ts").resample("1min").size()
    print("\nRequests per minute (first 5):")
    print(rpm.head())
    print("Total minutes:", len(rpm))

    # 3) Method A: Threshold on RPM
    mean_rpm = rpm.mean()
    std_rpm = rpm.std()
    threshold = mean_rpm + 3 * std_rpm

    print("\nMean RPM:", mean_rpm)
    print("Std RPM:", std_rpm)
    print("Threshold (mean + 3*std):", threshold)

    attack_minutes = rpm[rpm > threshold]
    print("\nDetected attack minutes (threshold):")
    print(attack_minutes)

    if len(attack_minutes) > 0:
        attack_start = attack_minutes.index.min()
        attack_end = attack_minutes.index.max() + pd.Timedelta(minutes=1) - pd.Timedelta(seconds=1)
        print("\nDDoS time interval (from threshold method):")
        print(f"Start: {attack_start}")
        print(f"End:   {attack_end}")
    else:
        print("\nNo attack minutes detected (threshold).")

    # 4) Method B: Regression baseline + residual threshold
    rpm_df = rpm.reset_index()
    rpm_df.columns = ["ts", "rpm"]
    rpm_df["t"] = np.arange(len(rpm_df))  # 0..60

    X = rpm_df[["t"]].values
    y = rpm_df["rpm"].values

    reg = LinearRegression()
    reg.fit(X, y)

    rpm_df["pred"] = reg.predict(X)
    rpm_df["residual"] = rpm_df["rpm"] - rpm_df["pred"]

    res_mean = rpm_df["residual"].mean()
    res_std = rpm_df["residual"].std()
    res_threshold = res_mean + 3 * res_std

    rpm_df["is_attack_reg"] = rpm_df["residual"] > res_threshold

    print("\nRegression residual threshold:", res_threshold)
    print("Attack minutes (regression):")
    print(rpm_df.loc[rpm_df["is_attack_reg"], ["ts", "rpm", "pred", "residual"]])

    reg_attack = rpm_df.loc[rpm_df["is_attack_reg"], "ts"]
    if len(reg_attack) > 0:
        reg_start = reg_attack.min()
        reg_end = reg_attack.max() + pd.Timedelta(minutes=1) - pd.Timedelta(seconds=1)
        print("\nDDoS time interval (from regression residuals):")
        print(f"Start: {reg_start}")
        print(f"End:   {reg_end}")
    else:
        print("\nNo attack minutes detected by regression.")

    # 5) Save plots (for ddos.md)
    plt.figure()
    rpm.plot()
    plt.title("Requests per Minute")
    plt.xlabel("Time")
    plt.ylabel("Number of Requests")
    plt.tight_layout()
    plt.savefig("ddos_rpm.png", dpi=200)

    plt.figure()
    plt.plot(rpm_df["ts"], rpm_df["rpm"], label="Actual RPM")
    plt.plot(rpm_df["ts"], rpm_df["pred"], label="Predicted (Regression)")
    plt.title("Actual vs Regression Baseline")
    plt.xlabel("Time")
    plt.ylabel("Requests per Minute")
    plt.legend()
    plt.tight_layout()
    plt.savefig("ddos_actual_vs_pred.png", dpi=200)

    plt.figure()
    plt.plot(rpm_df["ts"], rpm_df["residual"], label="Residual (actual - pred)")
    plt.axhline(res_threshold, linestyle="--", label="Residual Threshold")
    plt.title("Residuals (Regression) and Threshold")
    plt.xlabel("Time")
    plt.ylabel("Residual")
    plt.legend()
    plt.tight_layout()
    plt.savefig("ddos_residuals.png", dpi=200)

    print("\nSaved plots: ddos_rpm.png, ddos_actual_vs_pred.png, ddos_residuals.png")
