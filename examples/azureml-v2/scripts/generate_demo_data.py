"""Generate one monthly time series per fictional fleet."""

import csv
import math
import random
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parents[1] / "data" / "demo"


def main():
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    random_source = random.Random(42)
    for fleet in range(1, 7):
        path = DEMO_DIR / f"demo-fleet-{fleet:02d}.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["month", "cost"])
            for offset in range(48):
                year, month = divmod(offset, 12)
                seasonal = 180 * math.sin(2 * math.pi * month / 12)
                cost = 1000 + 250 * fleet + 9 * offset + seasonal
                cost += random_source.uniform(-70, 70)
                writer.writerow([f"{2021 + year}-{month + 1:02d}-01", f"{cost:.2f}"])

    (DEMO_DIR / "MLTable").write_text(
        "paths:\n  - pattern: ./demo-fleet-*.csv\n", encoding="utf-8"
    )
    print(f"Generated synthetic inputs in {DEMO_DIR}")


if __name__ == "__main__":
    main()
