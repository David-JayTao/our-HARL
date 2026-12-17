#!/usr/bin/env python3
"""Sleep for 30 minutes, print a compact status summary, then exit.

Used only to get periodic background notifications during the long run.
No training impact; progress.md itself is updated every 30 s by monitor_training.py.
"""
import time
from datetime import datetime

SLEEP_S = 1800
print(f"heartbeat start {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}; sleeping {SLEEP_S}s", flush=True)
time.sleep(SLEEP_S)
print(f"heartbeat wake {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
