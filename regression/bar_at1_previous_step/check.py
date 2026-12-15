#!/usr/bin/env python3
"""Analytic check of the bound d >= d_n for AT1 (called by run_test.py).

1D bar (L x H = 200 x 1, scenario 1), AT1, lower bound "previous step". With
this bound the crack driving force is the current positive strain energy
psi+, without the floor at the elastic threshold psi_c = 3 gc / (16 l)
(AT1: gc / (2 l c_alpha), c_alpha = 8/3). The threshold must follow from the
bound instead: at d = 0 the residual pushes d below 0 while psi+ < psi_c, the
DoF is held at the bound, and the bar stays undamaged. Checks:
  1. on the loading branch (strain energy U still increasing, homogeneous
     state) with U / (L H) < psi_c, the crack energy is exactly 0 (psi+ <= psi
     = U / (L H) there);
  2. after the bar breaks, the crack energy is gc H within 5% (one fully
     developed crack; the excess comes from the coarse mesh, h ~ l / 3);
  3. the crack energy never decreases by more than 1e-9 relative (the bound
     keeps d from healing).
Usage: check.py <run directory>; exit code 0 = pass.
"""

import re
import sys
from pathlib import Path

LENGTH = 200.0  # make_grid_case_1
WIDTH = 1.0
RTOL_BROKEN = 0.05
RTOL_MONOTONE = 1e-9


def prm_value(prm: str, name: str) -> str:
    m = re.search(r"^\s*set\s+" + re.escape(name) + r"\s*=\s*(.+?)\s*$",
                  prm, re.MULTILINE)
    if not m:
        sys.exit(f"FAIL: no '{name}' in parameters.prm")
    return m.group(1)


def main():
    work = Path(sys.argv[1])
    prm = (work / "parameters.prm").read_text()
    assert prm_value(prm, "Scenario number") == "1"
    assert prm_value(prm, "Phase-field model") == "AT1"
    assert prm_value(prm, "Lower bound") == "previous step"
    gc = float(prm_value(prm, "Critical energy release rate"))
    l = float(prm_value(prm, "Length scale"))
    psi_c = 3.0 * gc / (16.0 * l)

    energy = [[float(x) for x in s.split()] for s in
              (work / "Energy.hist").read_text().splitlines() if s.strip()]

    errors = []
    n_elastic = 0
    previous_strain = 0.0
    for t, strain, crack, _ in energy[1:]:
        if strain < previous_strain:
            break  # past the peak: the bar has broken and unloaded
        previous_strain = strain
        if strain / (LENGTH * WIDTH) < psi_c:
            n_elastic += 1
            if crack != 0.0:
                errors.append(f"t = {t:g}: crack energy {crack:.3e} with "
                              f"U / (L H) = {strain / (LENGTH * WIDTH):.3e} "
                              f"< psi_c = {psi_c:.3e}, expected 0")
    if n_elastic == 0:
        errors.append("no time step below the elastic threshold")

    final = energy[-1][2]
    if abs(final - gc * WIDTH) > RTOL_BROKEN * gc * WIDTH:
        errors.append(f"final crack energy {final:.6e}, expected gc H = "
                      f"{gc * WIDTH:.6e} within {RTOL_BROKEN:.0%} "
                      "(bar not broken?)")

    for prev, row in zip(energy[1:], energy[2:]):
        if row[2] < prev[2] - RTOL_MONOTONE * gc * WIDTH:
            errors.append(f"t = {row[0]:g}: crack energy decreased from "
                          f"{prev[2]:.10e} to {row[2]:.10e}")

    if errors:
        print("  analytic check FAIL")
        for e in errors:
            print("    " + e)
        sys.exit(1)
    print(f"  analytic check: no damage in {n_elastic} steps below psi_c, "
          f"final crack energy {final / (gc * WIDTH):.4f} gc H, "
          "crack energy non-decreasing")


if __name__ == "__main__":
    main()
