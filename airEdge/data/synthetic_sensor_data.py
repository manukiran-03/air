"""Generate synthetic AQI sensor data and save to CSV.

Produces features: pm25, co2, voc, temp, humidity
Labels: Good / Moderate / Unhealthy / Hazardous (based on PM2.5)
"""
import os
import numpy as np
import pandas as pd


def _pm25_to_label(pm: float) -> str:
    if pm <= 12:
        return "Good"
    if pm <= 35.4:
        return "Moderate"
    if pm <= 55.4:
        return "Unhealthy"
    return "Hazardous"


def generate_synthetic_data(n_samples: int = 1000, out_path: str | None = None, seed: int = 42) -> str:
    np.random.seed(seed)
    if out_path is None:
        out_path = os.path.join(os.path.dirname(__file__), "synthetic_aqi.csv")

    pm25 = np.random.exponential(scale=12.0, size=n_samples)
    heavy = np.random.choice([1.0, 3.0, 8.0], size=n_samples, p=[0.8, 0.15, 0.05])
    pm25 = pm25 * heavy

    co2 = np.random.normal(loc=450, scale=80, size=n_samples)
    co2 = np.clip(co2, 200, 5000)

    voc = np.random.normal(loc=0.5, scale=0.3, size=n_samples)
    voc = np.clip(voc, 0.0, 10.0)

    temp = np.random.normal(loc=22.0, scale=5.0, size=n_samples)
    humidity = np.random.uniform(20.0, 80.0, size=n_samples)

    labels = [_pm25_to_label(p) for p in pm25]

    df = pd.DataFrame(
        {
            "pm25": pm25,
            "co2": co2,
            "voc": voc,
            "temp": temp,
            "humidity": humidity,
            "label": labels,
        }
    )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote synthetic data: {out_path} ({len(df)} rows)")
    return out_path


if __name__ == "__main__":
    generate_synthetic_data()
