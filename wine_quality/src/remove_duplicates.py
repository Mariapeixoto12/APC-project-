#!/usr/bin/env python3
"""Remove duplicate rows from the Wine Quality CSVs and save clean copies.

Usage (in the folder with the CSVs):
    python remove_duplicates.py
-> creates winequality-red-clean.csv and winequality-white-clean.csv

Other files:
    python remove_duplicates.py file1.csv file2.csv
"""
import sys
from pathlib import Path

import pandas as pd


def clean(path):
    path = Path(path)
    df = pd.read_csv(path, sep=";")
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)  # compares all columns, keeps the first copy
    out = path.with_name(path.stem + "-clean.csv")
    df.to_csv(out, sep=";", index=False)
    print(f"{path.name}: {before} -> {len(df)} rows "
          f"({before - len(df)} duplicates removed) -> saved as {out.name}")


if __name__ == "__main__":
    files = sys.argv[1:] or ["winequality-red.csv", "winequality-white.csv"]
    for f in files:
        clean(f)
