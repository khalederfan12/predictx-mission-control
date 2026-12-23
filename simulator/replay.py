"""Cycle-by-cycle simulator replaying held-out NASA C-MAPSS test engines into the API."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import SENSOR_COLS, load_cmapss_fd001


def replay_engines(
    api_url: str,
    raw_dir: Path,
    unit_ids: list[int],
    window_size: int = 30,
    delay: float = 0.0,
    step: int = 5,
    max_cycles: int | None = None,
) -> int:
    _, test_df, _ = load_cmapss_fd001(raw_dir, "FD001", failure_horizon=30)
    alerts = 0
    total_sent = 0

    for uid in unit_ids:
        g = test_df[test_df["unit_id"] == uid].sort_values("cycle").reset_index(drop=True)
        if g.empty:
            print(f"[SKIP] unit_id={uid} not found in test_FD001.txt")
            continue
        if max_cycles is not None:
            g = g.tail(max_cycles).reset_index(drop=True)

        print(f"\n=== Replaying Engine Unit {uid} ({len(g)} observed cycles, true final RUL={int(g['rul'].iloc[-1])}) ===")
        indices = list(range(0, len(g), step))
        if (len(g) - 1) not in indices:
            indices.append(len(g) - 1)

        for i in indices:
            # Send full causal prefix up to current cycle so expanding baseline_delta
            # matches training identically (no training-serving skew).
            win = g.iloc[: i + 1]
            cycles_payload = []
            for _, row in win.iterrows():
                rec = {
                    "cycle": int(row["cycle"]),
                    "op_setting_1": float(row["op_setting_1"]),
                    "op_setting_2": float(row["op_setting_2"]),
                    "op_setting_3": float(row["op_setting_3"]),
                }
                for s in SENSOR_COLS:
                    rec[s] = float(row[s])
                cycles_payload.append(rec)

            resp = requests.post(
                f"{api_url.rstrip('/')}/predict",
                json={"unit_id": int(uid), "cycles": cycles_payload},
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
            total_sent += 1
            flag = "ALERT!" if data["alert_flag"] else "ok"
            if data["alert_flag"]:
                alerts += 1
            true_rul = int(g.iloc[i]["rul"])
            print(
                f"  cycle={data['cycle']:3d} | true_RUL={true_rul:3d} | "
                f"prob={data['failure_probability']:.3f} | risk={data['risk_level']:6s} | "
                f"{flag:6s} | latency={data['latency_ms']:.1f}ms"
            )
            if delay > 0:
                time.sleep(delay)

    print(f"\nReplay finished: {total_sent} predictions sent, {alerts} alerts triggered.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay C-MAPSS test engines into the FastAPI service.")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--units", nargs="+", type=int, default=[24, 31, 49, 81])
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--delay", type=float, default=0.05)
    parser.add_argument("--max-cycles", type=int, default=None)
    args = parser.parse_args()
    return replay_engines(
        api_url=args.api_url,
        raw_dir=args.raw_dir,
        unit_ids=args.units,
        window_size=args.window_size,
        delay=args.delay,
        step=args.step,
        max_cycles=args.max_cycles,
    )


if __name__ == "__main__":
    raise SystemExit(main())
