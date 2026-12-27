#!/usr/bin/env python3
"""General tool: remove values (MCAR / MAR / MNAR) from ANY tabular dataset.

Give it one or more data files (.csv, .data, .txt, .tsv, .xlsx). For each file it
detects automatically:
  - the separator ( , ; tab | or spaces ) and whether the first line is a header;
  - missing-value markers (empty, ?, NA, N/A, NaN, null, ...);
  - the type of each column: numeric or categorical (text);
  - ID-like columns (e.g. 'id', or text that is different in every row), which are
    kept but never removed.
The target column (default: the LAST column) is never touched.

Outputs (if the file is inside data/raw/, they go to data/; otherwise next to the file):
  complete/<name>.csv            cleaned table = the TRUE values (always with a header)
  complete/<name>_info.json      what was detected and done (separator, types, ...)
  missing/<name>/<name>_<MECH>_<rate>pct_seed<k>.csv   same table with empty cells
  missing/manifest.csv           one line per file created
Cells are copied exactly as written in the original file; the only changes are the
removed cells (left empty) and natural missing markers (also written as empty).

Examples:
  python make_missing.py ../data/raw/winequality-red.csv ../data/raw/winequality-white.csv --drop-duplicates
  python make_missing.py qualquer.csv --target classe --mechanisms MCAR MAR MNAR --rates 0.05 0.3 --seeds 5

Files are reproducible: the same file and options always give the same output.
Needs missingness.py in the same folder.
"""
import argparse
import csv
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from missingness import ampute  # noqa: E402

NA_MARKERS = {"", "?", "NA", "N/A", "n/a", "NaN", "nan", "null", "NULL", "None"}
ID_NAMES = {"id", "index", "unnamed: 0", "row", "rowid", "row_id"}
MECH_ID = {"MCAR": 1, "MAR": 2, "MNAR": 3}
KNOWN_IDS = {"winequality-red": 1, "winequality-white": 2}


# ----------------------------------------------------------------------------- reading
def is_number(s):
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def detect_separator(path):
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        lines = [ln for ln in (f.readline() for _ in range(30)) if ln.strip()]
    if not lines:
        raise ValueError("empty file")
    sample = "".join(lines)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        pass
    for sep in [",", ";", "\t", "|"]:  # fallback: same count on every line
        counts = {ln.count(sep) for ln in lines}
        if len(counts) == 1 and counts.pop() > 0:
            return sep
    if all(len(ln.split()) == len(lines[0].split()) > 1 for ln in lines):
        return r"\s+"
    raise ValueError("could not detect the separator: use --sep")


def detect_header(raw, na):
    """True if the first row looks like column names rather than data."""
    first, rest = raw.iloc[0], raw.iloc[1:2001]
    strong, appears_in_data = False, 0
    for c in raw.columns:
        v0 = first[c]
        r = rest[c][~rest[c].isin(na)]
        if v0 in set(r):
            appears_in_data += 1
            continue
        frac_num = pd.to_numeric(r, errors="coerce").notna().mean() if len(r) else 0.0
        if frac_num > 0.9 and not is_number(v0) and v0 not in na:
            strong = True  # text above a numeric column -> it's a name
    if strong:
        return True
    return appears_in_data == 0 and all(not is_number(v) and v not in na for v in first)


def read_table(path, sep, header, names, na):
    """Read everything as text (so values can be written back exactly as they were)."""
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        raw = pd.read_excel(path, header=None, dtype=str).fillna("")
        sep_used = ","
    else:
        sep_used = detect_separator(path) if sep == "auto" else sep
        raw = pd.read_csv(path, sep=sep_used, header=None, dtype=str, keep_default_na=False,
                          na_filter=False, skipinitialspace=True, encoding="utf-8-sig",
                          engine="python" if len(sep_used) > 1 else "c")
    raw = raw.apply(lambda s: s.str.strip())
    has_header = detect_header(raw, na) if header == "auto" else header == "yes"
    if has_header:
        cols = [c if c else f"col{i + 1}" for i, c in enumerate(raw.iloc[0])]
        raw = raw.iloc[1:].reset_index(drop=True)
    else:
        cols = [f"col{i + 1}" for i in range(raw.shape[1])]
    if names:
        if len(names) != raw.shape[1]:
            raise ValueError(f"--names has {len(names)} names but the file has "
                             f"{raw.shape[1]} columns")
        cols = names
    raw.columns = cols
    return raw, sep_used, has_header


# ----------------------------------------------------------------------------- types
def infer_column(s, na, force_categorical):
    """Return (type, parsed float values or None, notes). type: numeric/integer/categorical."""
    vals = s[~s.isin(na)]
    if force_categorical or len(vals) == 0:
        return "categorical", None, []
    num = pd.to_numeric(vals, errors="coerce")
    frac = num.notna().mean()
    if frac == 1.0 or frac >= 0.95:
        notes = []
        if frac < 1.0:
            bad = sorted(vals[num.isna()].unique().tolist())[:10]
            notes.append(f"non-numeric values treated as missing: {bad}")
        parsed = pd.to_numeric(s.where(~s.isin(na)), errors="coerce")
        p = parsed.dropna()
        kind = "integer" if len(p) and np.all(np.mod(p, 1) == 0) else "numeric"
        return kind, parsed.to_numpy(dtype=float), notes
    return "categorical", None, []


def looks_like_id(name, s, kind, parsed, na):
    if str(name).strip().lower() in ID_NAMES:
        return True
    vals = s[~s.isin(na)]
    if len(vals) < 20 or vals.nunique() != len(s):
        return False
    if kind == "categorical":
        return True
    p = np.sort(parsed)
    return kind == "integer" and np.all(np.diff(p) == 1)  # 0..n-1 or 1..n


# ----------------------------------------------------------------------------- main work
def output_name(path, args):
    if args.name and len(args.files) == 1:
        return args.name
    stems = [Path(f).stem for f in args.files]
    if stems.count(path.stem) > 1:  # e.g. data.csv and data.xlsx -> data_csv, data_xlsx
        return f"{path.stem}_{path.suffix.lstrip('.').lower()}"
    return path.stem


def process_file(path, args, na):
    name = output_name(path, args)
    raw, sep_used, has_header = read_table(path, args.sep, args.header,
                                           args.names.split(",") if args.names else None, na)
    info = dict(file=str(path), name=name, separator=sep_used, header_in_file=has_header,
                rows_in_file=len(raw), columns_in_file=raw.shape[1], warnings=[])

    # columns
    for c in args.drop_columns:
        if c not in raw.columns:
            raise ValueError(f"--drop-columns: '{c}' not found. Columns: {list(raw.columns)}")
    raw = raw.drop(columns=args.drop_columns)
    target = args.target if args.target else raw.columns[-1]
    if target not in raw.columns:
        raise ValueError(f"target '{target}' not found. Columns: {list(raw.columns)}")

    columns, X_parts, features, ignored = {}, {}, [], []
    for c in raw.columns:
        kind, parsed, notes = infer_column(raw[c], na, c in args.categorical)
        missing_mask = raw[c].isin(na) if parsed is None else np.isnan(parsed)
        role = "target" if c == target else "feature"
        if role == "feature" and (c in args.ignore or looks_like_id(c, raw[c], kind, parsed, na)):
            role = "ignored"
            if c not in args.ignore:
                info["warnings"].append(f"column '{c}' looks like an ID: kept but never removed "
                                        f"(use --ignore to choose these columns yourself)")
        if parsed is None:
            cats = sorted(raw[c][~missing_mask].unique().tolist())
            code = {v: i for i, v in enumerate(cats)}
            parsed = raw[c].map(code).to_numpy(dtype=float)  # missing -> NaN
        else:
            cats = None
        columns[c] = dict(type=kind, role=role, natural_missing=int(missing_mask.sum()),
                          distinct_values=int(raw[c][~missing_mask].nunique()))
        if cats is not None and len(cats) <= 50:
            columns[c]["categories"] = cats
        if notes:
            columns[c]["notes"] = notes
            info["warnings"] += [f"column '{c}': {n}" for n in notes]
        X_parts[c] = parsed
        (features if role == "feature" else ignored if role == "ignored" else []).append(c)
    if not features:
        raise ValueError("no feature columns left to remove values from")

    num = pd.DataFrame(X_parts)                 # numbers / category codes, NaN = missing
    text = raw.mask(num.isna(), "")             # original text, missing written as empty

    # rows: missing target, natural missing, duplicates
    keep = num[target].notna()
    info["rows_dropped_missing_target"] = int((~keep).sum())
    if args.natural == "drop":
        complete = num[features].notna().all(axis=1)
        info["rows_dropped_natural_missing"] = int((keep & ~complete).sum())
        keep &= complete
    num, text = num[keep].reset_index(drop=True), text[keep].reset_index(drop=True)
    dup = num[features + [target]].duplicated()  # ID columns are not compared
    info["duplicate_rows_found"] = int(dup.sum())
    if args.drop_duplicates:
        num, text = num[~dup].reset_index(drop=True), text[~dup].reset_index(drop=True)
        info["duplicate_rows_dropped"] = int(dup.sum())
    elif dup.any():
        info["warnings"].append(f"{int(dup.sum())} duplicate rows kept "
                                f"(use --drop-duplicates to remove them)")
    info["rows_final"] = len(num)
    info.update(target=target, features=features, ignored_columns=ignored, columns=columns,
                natural_missing=args.natural)

    out_base = Path(args.out_dir) if args.out_dir else (
        path.parent.parent if path.parent.name == "raw" else path.parent)
    complete_dir, missing_dir = out_base / "complete", out_base / "missing" / name
    complete_dir.mkdir(parents=True, exist_ok=True)
    missing_dir.mkdir(parents=True, exist_ok=True)
    out_sep = "," if sep_used == r"\s+" else sep_used
    text.to_csv(complete_dir / f"{name}.csv", sep=out_sep, index=False)
    (complete_dir / f"{name}_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))

    X = num[features].to_numpy(dtype=float)
    nominal = [i for i, f in enumerate(features) if columns[f]["type"] == "categorical"]
    ds_id = KNOWN_IDS.get(name, 10 + zlib.crc32(name.encode()) % 1000)
    manifest = []
    for mech in [m.upper() for m in args.mechanisms]:
        extra = {"nominal_cols": nominal} if mech == "MNAR" else {}
        if mech == "MAR":
            extra = {"p_obs": args.p_obs}
        for p in args.rates:
            pct = int(round(100 * p))
            for seed in range(args.seeds):
                rng = 100000 * ds_id + 10000 * MECH_ID[mech] + 100 * pct + seed
                try:
                    M = ampute(X, mech, p, rng=rng, **extra)
                except ValueError as e:
                    info["warnings"].append(f"{mech} {pct}% skipped: {e}")
                    break  # next rate
                out = text.copy()
                arr = out[features].to_numpy(dtype=object)
                arr[M] = ""
                out[features] = arr
                fname = f"{name}_{mech}_{pct:02d}pct_seed{seed}.csv"
                out.to_csv(missing_dir / fname, sep=out_sep, index=False)
                observed = ~np.isnan(X)
                manifest.append(dict(
                    file=f"{name}/{fname}", dataset=name, mechanism=mech, rate=p, seed=seed,
                    rows=len(out),
                    achieved_rate=round(float(M.sum() / max(observed.sum(), 1)), 4),
                    complete_rows_pct=round(float(100 * (~(M | ~observed).any(axis=1)).mean()), 1),
                    untouched_columns="|".join(f for f, m in zip(features, M.any(axis=0)) if not m),
                ))
    (complete_dir / f"{name}_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    return info, manifest, out_base


def update_manifest(out_base, rows):
    path = out_base / "missing" / "manifest.csv"
    new = pd.DataFrame(rows)
    if path.exists():  # keep entries of files created in earlier runs
        old = pd.read_csv(path)
        old = old[~old["file"].isin(new["file"]) &
                  old["file"].map(lambda f: (out_base / "missing" / f).exists())]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(["dataset", "mechanism", "rate", "seed"]).to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser(description="Remove values (MCAR/MAR/MNAR) from any table.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("Examples:")[1].split("Files are")[0])
    ap.add_argument("files", nargs="+", help="data files (.csv .data .txt .tsv .xlsx)")
    ap.add_argument("--target", help="target column name (default: last column)")
    ap.add_argument("--names", help="column names, comma separated (for files without header)")
    ap.add_argument("--name", help="output name (only with one file; default: file name)")
    ap.add_argument("--sep", default="auto", help="separator (default: detect)")
    ap.add_argument("--header", choices=["auto", "yes", "no"], default="auto")
    ap.add_argument("--na", nargs="*", default=[], help="extra missing-value markers")
    ap.add_argument("--drop-columns", nargs="*", default=[], help="columns to delete")
    ap.add_argument("--ignore", nargs="*", default=[], help="columns kept but never removed")
    ap.add_argument("--categorical", nargs="*", default=[],
                    help="numeric-coded columns that are categories without order")
    ap.add_argument("--drop-duplicates", action="store_true")
    ap.add_argument("--natural", choices=["keep", "drop"], default="keep",
                    help="rows that already have missing values: keep them (default) "
                         "or drop them so every cell has a known true value")
    ap.add_argument("--mechanisms", nargs="+", default=["MCAR", "MAR"])
    ap.add_argument("--rates", type=float, nargs="+", default=[0.1, 0.2, 0.4])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--p-obs", type=float, default=0.3,
                    help="MAR: fraction of columns that drive the missingness (default 0.3)")
    ap.add_argument("--out-dir", help="output folder (default: see above)")
    args = ap.parse_args()
    na = NA_MARKERS | set(args.na)

    bases = {}
    for f in args.files:
        path = Path(f)
        print(f"\n{path.name}")
        try:
            info, rows, base = process_file(path, args, na)
        except (ValueError, FileNotFoundError, pd.errors.ParserError) as e:
            print(f"    ERROR: {e}")
            continue
        types = {}
        for c, d in info["columns"].items():
            types.setdefault(f"{d['role']} {d['type']}", []).append(c)
        sep_name = {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe",
                    r"\s+": "spaces"}.get(info["separator"], info["separator"])
        print(f"    separator: {sep_name} | header: {'yes' if info['header_in_file'] else 'no'}"
              f" | rows: {info['rows_in_file']} -> {info['rows_final']}"
              f" | target: '{info['target']}'")
        for k, cols in types.items():
            shown = ", ".join(cols[:8]) + (f", ... (+{len(cols) - 8})" if len(cols) > 8 else "")
            print(f"    {k}: {shown}")
        nat = sum(d["natural_missing"] for c, d in info["columns"].items() if c in info["features"])
        if nat:
            print(f"    missing values already in the file (features): {nat}")
        for w in info["warnings"]:
            print(f"    note: {w}")
        if rows:
            bases.setdefault(base, []).extend(rows)
            print(f"    {len(rows)} files written")

    if not bases:
        sys.exit("\nNo files created.")
    for base, rows in bases.items():
        update_manifest(base, rows)
        man = pd.DataFrame(rows)
        print(f"\nSummary ({base / 'missing'}):")
        print(man.groupby(["dataset", "mechanism", "rate"])
                 .agg(files=("file", "count"), achieved_rate=("achieved_rate", "mean"),
                      complete_rows_pct=("complete_rows_pct", "mean"))
                 .round(3).to_string())


if __name__ == "__main__":
    main()
