import os
import glob

for file in glob.glob("**/*.py", recursive=True):
    if ".venv" in file or "venv" in file:
        continue
    with open(file, "r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if "apply_filters" in line:
                print(f"{file}:{i+1}:{line.strip()}")
