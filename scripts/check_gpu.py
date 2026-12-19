#!/usr/bin/env python3
"""Print GPU / PyTorch compatibility checks and the inference settings the studio will use."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.hardware import compatibility_report, detect_profile  # noqa: E402

rep = compatibility_report()
marks = {"ok": "[ ok ]", "warn": "[warn]", "error": "[FAIL]"}
print("GPU compatibility check")
print("-----------------------")
for c in rep["checks"]:
    print(f"{marks[c['level']]} {c['title']}\n       {c['detail']}")
p = detect_profile()
print("\nAutomatic inference settings")
print("----------------------------")
for k, v in p.as_dict().items():
    print(f"  {k:20} {v}")
sys.exit(1 if any(c["level"] == "error" for c in rep["checks"]) else 0)
