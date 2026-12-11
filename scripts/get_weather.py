"""Download Chicago O'Hare GHCN-Daily observations and cache a daily CSV."""
from calendar import monthrange
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

STATION = "USW00094846"
URL = f"https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/{STATION}.dly"
CACHE = Path(__file__).resolve().parents[1] / "data" / "ohare_daily.csv"


def parse_daily(lines):
    # Fixed-width layout: https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt
    dates = pd.date_range("2013-01-01", "2025-12-31", name="day")
    obs = pd.DataFrame(index=dates, columns=["TMAX", "TMIN", "PRCP"], dtype=float)
    seen = set()
    for line in lines:
        year, month, field = int(line[11:15]), int(line[15:17]), line[17:21]
        if not 2013 <= year <= 2025 or field not in obs:
            continue
        key = year, month, field
        if line[:11] != STATION or key in seen or len(line) < 269:
            raise ValueError(f"Invalid or duplicate station record {key}")
        seen.add(key)
        for day in range(1, monthrange(year, month)[1] + 1):
            offset = 21 + 8 * (day - 1)
            value = int(line[offset:offset + 5])
            if value != -9999 and line[offset + 6] == " ":  # passed quality checks
                obs.at[pd.Timestamp(year, month, day), field] = value / 10
    if len(seen) != 13 * 12 * 3:
        raise ValueError("Incomplete NOAA station archive")
    result = pd.DataFrame({"high_f": obs.TMAX * 1.8 + 32,
                           "low_f": obs.TMIN * 1.8 + 32, "rain_mm": obs.PRCP})
    if (result.low_f > result.high_f).any() or (result.rain_mm < 0).any():
        raise ValueError("Invalid daily range or precipitation")
    return result.round(2)


if __name__ == "__main__":
    with urlopen(URL, timeout=90) as response:
        weather = parse_daily(response.read().decode("ascii").splitlines())
    CACHE.parent.mkdir(exist_ok=True)
    weather.to_csv(CACHE)
    print(f"{len(weather)} dates in {CACHE}. Missing observations:")
    print(weather.isna().sum())
