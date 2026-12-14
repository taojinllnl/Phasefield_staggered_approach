#!/usr/bin/env python3
"""Analytic check of the surface traction (called by run_test.py).

1D bar (length L = 200, scenario 1), normal traction q on the top face
(boundary id 3, n = +y), linear ramp, right end held at u_x = 0. The only
y supports are the two bottom corner pins, one on each end, so statics and
symmetry give each pin q L / 2 at any time, independent of material and
mesh. The reaction on boundary 0 (sum of -R over its DoFs = force of the
body on the support) must therefore be
    R_y(t) = + q L / 2 * t / t_end,
and the bar stays undamaged (zero crack energy). R_x is not checked: with
both end faces held in x it is statically indeterminate (the Poisson
contraction under the transverse load gives R_x ~ nu q h / 2, not 0).

External work (calculate_external_work_u, used by the u line search, logged
as "External work of the dead loads"): the converged state is linear
elastic, every prescribed displacement is zero and the traction is a dead
load, so Clapeyron's theorem gives W_ext = int t . u ds = 2 U, with U the
strain energy in Energy.hist.
Usage: check.py <run directory>; exit code 0 = pass.
"""

import re
import sys
from pathlib import Path

LENGTH = 200.0  # make_grid_case_1
RTOL = 1e-4     # Reaction_force.hist holds 6 significant digits
RTOL_WORK = 1e-6


def prm_value(prm: str, name: str) -> str:
    m = re.search(r"^\s*set\s+" + re.escape(name) + r"\s*=\s*(.+?)\s*$",
                  prm, re.MULTILINE)
    if not m:
        sys.exit(f"FAIL: no '{name}' in parameters.prm")
    return m.group(1)


def main():
    work = Path(sys.argv[1])
    prm = (work / "parameters.prm").read_text()
    assert prm_value(prm, "Surface traction boundary id") == "3"
    assert prm_value(prm, "Surface traction ramp") == "linear"
    assert prm_value(prm, "Reaction force boundary id") == "0"
    q = float(prm_value(prm, "Surface normal traction"))
    t_end = float(prm_value(prm, "Time intervals").split(";")[-1]
                  .split(",")[0])

    reaction = [[float(x) for x in l.split()] for l in
                (work / "Reaction_force.hist").read_text().splitlines()
                if l.strip()]
    energy = [[float(x) for x in l.split()] for l in
              (work / "Energy.hist").read_text().splitlines() if l.strip()]

    log = (work / prm_value(prm, "Log file name")).read_text()
    work_ext = [float(x) for x in re.findall(
        r"External work of the dead loads: (\S+)", log)]

    errors = []
    if len(work_ext) != len(energy) - 1:
        errors.append(f"{len(work_ext)} 'External work' log lines for "
                      f"{len(energy) - 1} time steps")
    for w, row in zip(work_ext, energy[1:]):
        if abs(w - 2.0 * row[1]) > RTOL_WORK * abs(2.0 * row[1]):
            errors.append(f"t = {row[0]:g}: W_ext = {w:.10e}, expected 2 U "
                          f"= {2.0 * row[1]:.10e} (Clapeyron)")
    if len(reaction) < 2:
        errors.append("Reaction_force.hist has no time steps")
    full = q * LENGTH / 2.0
    for t, _, ry in reaction[1:]:
        expected = full * t / t_end
        if abs(ry - expected) > RTOL * abs(full):
            errors.append(f"t = {t:g}: R_y = {ry:.6e}, expected "
                          f"{expected:.6e} (q L / 2 * t / t_end)")
    for row in energy[1:]:
        if row[2] != 0.0:
            errors.append(f"t = {row[0]:g}: crack energy {row[2]:.3e}, "
                          "expected 0 (bar must stay undamaged)")

    if errors:
        print("  analytic check FAIL")
        for e in errors:
            print("    " + e)
        sys.exit(1)
    print(f"  analytic check: R_y = q L / 2 * t / t_end within {RTOL:.0e} "
          f"at {len(reaction) - 1} steps, W_ext = 2 U within {RTOL_WORK:.0e}, "
          "no damage")


if __name__ == "__main__":
    main()
