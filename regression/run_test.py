#!/usr/bin/env python3
"""Run one regression case and compare it with its stored reference.

A case is a folder regression/<case>/ with
  parameters.prm        input of the (final) run
  parameters_part1.prm  optional: run first (e.g. to write a checkpoint)
  *.msh                 optional mesh files, copied along
  reference/            Energy.ref, Reaction_force.ref (copies of the .hist
                        files), summary.ref (Summary block of the log),
                        log_rows.sha256 (hash of the log from the first time
                        step, or the first after a restart, to the Summary,
                        checkpoint lines removed)
  check.py              optional: analytic check, called as
                        check.py <run directory>; must exit with 0

The run happens in <work dir>/<case>/ (default: regression_runs/ in the
repository). Comparison:
  default   .hist columns within --rtol of the column's largest magnitude,
            summary counts within --count-tol (relative)
  --exact   (or environment REGRESSION_EXACT=1) .hist files, summary and
            log rows identical; use for changes that must not alter results
  --update  overwrite the reference with the new results
The analytic check (if any) runs in every mode; --update refuses to store a
reference that fails it. Exit code 0 = pass.
"""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def log_file_name(prm: Path) -> str:
    for line in prm.read_text().splitlines():
        m = re.match(r"\s*set\s+Log file name\s*=\s*(\S+)", line)
        if m:
            return m.group(1)
    raise RuntimeError(f"{prm}: no 'Log file name' entry")


def run(binary: Path, work: Path, prm: str) -> None:
    with open(work / "run.out", "a") as out:
        result = subprocess.run([str(binary), prm], cwd=work, stdout=out,
                                stderr=subprocess.STDOUT)
    if result.returncode != 0:
        sys.exit(f"FAIL: {binary.name} {prm} exited with {result.returncode}"
                 f" (see {work / 'run.out'})")


def summary_block(log: str) -> list:
    lines = log.splitlines()
    start = max(i for i, l in enumerate(lines) if l.startswith("Summary"))
    block = []
    for l in lines[start:]:
        if not l.strip():
            break
        block.append(l.rstrip())
    return block


def log_rows_hash(log: str) -> str:
    # after a restart the log holds both runs; hash only the last one
    lines = log.splitlines()
    restarts = [i for i, l in enumerate(lines) if l.startswith("Restarted")]
    first = restarts[-1] if restarts else 0
    start = next(i for i, l in enumerate(lines)
                 if i >= first and l.startswith("Time step"))
    end = max(i for i, l in enumerate(lines) if l.startswith("Summary"))
    rows = [l for l in lines[start:end] if "Checkpoint written" not in l]
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def read_table(path: Path) -> list:
    return [[float(x) for x in l.split()]
            for l in path.read_text().splitlines() if l.strip()]


def compare_table(name, new, ref, rtol, errors):
    if len(new) != len(ref):
        errors.append(f"{name}: {len(new)} rows, reference {len(ref)}")
        return
    n_cols = len(ref[0])
    scale = [max(abs(r[c]) for r in ref) or 1.0 for c in range(n_cols)]
    worst = (0.0, 0, 0)
    for i, (a, b) in enumerate(zip(new, ref)):
        if len(a) != len(b):
            errors.append(f"{name}: row {i} has {len(a)} columns")
            return
        for c in range(n_cols):
            d = abs(a[c] - b[c]) / scale[c]
            if d > worst[0]:
                worst = (d, i, c)
    if worst[0] > rtol:
        d, i, c = worst
        errors.append(f"{name}: row {i} column {c}: {new[i][c]:.10e} vs "
                      f"{ref[i][c]:.10e} (relative to column max {d:.2e}"
                      f" > {rtol:.0e})")
    else:
        print(f"  {name}: max difference {worst[0]:.2e} of column max")


def compare_summary(new, ref, count_tol, errors):
    if len(new) != len(ref):
        errors.append("summary: different number of lines")
        return
    for a, b in zip(new, ref):
        na = [int(x) for x in re.findall(r"\d+", a)]
        nb = [int(x) for x in re.findall(r"\d+", b)]
        if re.sub(r"\d+", "#", a) != re.sub(r"\d+", "#", b) or \
           len(na) != len(nb):
            errors.append(f"summary: '{a.strip()}' vs '{b.strip()}'")
            continue
        for x, y in zip(na, nb):
            if abs(x - y) > count_tol * max(abs(y), 1):
                errors.append(f"summary: '{a.strip()}' vs '{b.strip()}'")
                break


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("--binary", default=str(REPO / "build" / "main"))
    p.add_argument("--work-dir", default=str(REPO / "regression_runs"))
    p.add_argument("--exact", action="store_true",
                   default=os.environ.get("REGRESSION_EXACT") == "1")
    p.add_argument("--update", action="store_true")
    p.add_argument("--rtol", type=float, default=1e-5)
    p.add_argument("--count-tol", type=float, default=0.02)
    args = p.parse_args()

    case = REPO / "regression" / args.case
    binary = Path(args.binary).resolve()
    work = Path(args.work_dir) / args.case
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    for f in case.iterdir():
        if f.is_file():
            shutil.copy(f, work)

    if (case / "parameters_part1.prm").exists():
        run(binary, work, "parameters_part1.prm")
    run(binary, work, "parameters.prm")

    log = (work / log_file_name(case / "parameters.prm")).read_text()
    summary = summary_block(log)
    rows_hash = log_rows_hash(log)
    ref = case / "reference"

    check_failed = False
    if (case / "check.py").exists():
        check_failed = subprocess.run(
            [sys.executable, str(case / "check.py"), str(work)]).returncode != 0
        if check_failed and args.update:
            sys.exit(f"{args.case}: analytic check failed, reference not "
                     "updated")

    if args.update:
        ref.mkdir(exist_ok=True)
        shutil.copy(work / "Energy.hist", ref / "Energy.ref")
        shutil.copy(work / "Reaction_force.hist", ref / "Reaction_force.ref")
        (ref / "summary.ref").write_text("\n".join(summary) + "\n")
        (ref / "log_rows.sha256").write_text(rows_hash + "\n")
        print(f"{args.case}: reference updated")
        return

    errors = ["analytic check (check.py) failed"] if check_failed else []
    mode = "exact" if args.exact else \
        f"rtol {args.rtol:.0e}, counts {args.count_tol:.0%}"
    print(f"{args.case} ({mode}):")
    for name in ("Energy", "Reaction_force"):
        new_file, ref_file = work / f"{name}.hist", ref / f"{name}.ref"
        if args.exact:
            if new_file.read_bytes() != ref_file.read_bytes():
                errors.append(f"{name}.hist differs from the reference")
        else:
            compare_table(name, read_table(new_file), read_table(ref_file),
                          args.rtol, errors)
    ref_summary = (ref / "summary.ref").read_text().splitlines()
    compare_summary(summary, ref_summary, 0 if args.exact else args.count_tol,
                    errors)
    if args.exact and \
       rows_hash != (ref / "log_rows.sha256").read_text().strip():
        errors.append("log rows (iteration table) differ from the reference")

    if errors:
        print("FAIL")
        for e in errors:
            print("  " + e)
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
