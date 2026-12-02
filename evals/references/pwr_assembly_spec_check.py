"""Check a generated OpenMC model against the PWR assembly specification
(docs: pwr_assembly_spec.md): an idealized, water-reflected 17x17 assembly.

Usage (inside the agent image, from OpenMC's Python):

    /opt/openmc/bin/python pwr_assembly_spec_check.py path/to/model.py

The script is run in a scratch directory (a run call just exports the model), the
exported model is loaded, and each specified property is checked with a tolerance:
the specification states engineering quantities (enrichment, boron ppm), so
compositions built from them differ slightly from any one reference model. Prints
a table and exits 1 if a check fails. `make check-spec SCRIPT=...` runs it.
"""

import math
import os
import re
import runpy
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

sys.path.insert(0, "/app")  # runner.py in the agent image

LAYOUT = """\
FFFFFFFFFFFFFFFFF
FFFFFFFFFFFFFFFFF
FFFFFGFFGFFGFFFFF
FFFGFFFFFFFFFGFFF
FFFFFFFFFFFFFFFFF
FFGFFGFFGFFGFFGFF
FFFFFFFFFFFFFFFFF
FFFFFFFFFFFFFFFFF
FFGFFGFFGFFGFFGFF
FFFFFFFFFFFFFFFFF
FFFFFFFFFFFFFFFFF
FFGFFGFFGFFGFFGFF
FFFFFFFFFFFFFFFFF
FFFGFFFFFFFFFGFFF
FFFFFGFFGFFGFFFFF
FFFFFFFFFFFFFFFFF
FFFFFFFFFFFFFFFFF""".split()
PITCH = 1.26
FUEL_R, CLAD_R = 0.39218, 0.4572
REFLECTOR = 20.0
DENSITY = {"fuel": 10.29769, "cladding": 6.55, "water": 0.740582}
U235_WT = 2.4
BORON_PPM = 977.0
TEMPERATURE = 293.6
OPENMC_DEFAULT_TEMPERATURE = 293.6  # K, when a model sets none
LENGTH_TOL = 1e-4  # cm
DENSITY_TOL = 1e-5  # relative: specified densities are to be copied exactly
TEMPERATURE_TOL = 0.05  # K


def export(script: Path, workdir: Path):
    """Run the script in workdir (model.run() only exports) and load the model."""
    import runner

    shutil.copy(script, workdir / "model.py")
    runner._intercept_runs()
    cwd = Path.cwd()
    try:
        os.chdir(workdir)
        try:
            runpy.run_path(str(workdir / "model.py"), run_name="__main__")
        except runner.RunRequested:
            pass
    finally:
        os.chdir(cwd)
    return runner._load_model(workdir)


def mass_fractions(material) -> dict:
    from openmc.data import atomic_mass

    masses = {n: d * atomic_mass(n) for n, d in material.get_nuclide_atom_densities().items()}
    total = sum(masses.values())
    return {n: m / total for n, m in masses.items()}


def element(nuclide: str) -> str:
    """'U235' -> 'U', 'Zr90' -> 'Zr'."""
    return re.match(r"[A-Z][a-z]?", nuclide).group(0)


def classify(material) -> str | None:
    elements = {element(n) for n in material.get_nuclide_atom_densities()}
    if "U" in elements:
        return "fuel"
    if "Zr" in elements:
        return "cladding"
    if "H" in elements:
        return "water"
    return None


def cylinder_radii(universe) -> list[float]:
    import openmc

    radii = set()
    for cell in universe.cells.values():
        if cell.region is None:
            continue
        for surface in cell.region.get_surfaces().values():
            if isinstance(surface, openmc.ZCylinder):
                radii.add(round(surface.r, 6))
    return sorted(radii)


def materials_in(universe) -> set:
    kinds = set()
    for cell in universe.cells.values():
        fill = cell.fill
        if fill is not None and not hasattr(fill, "cells"):
            kinds.add(classify(fill))
    return kinds


def check(script: Path) -> list[tuple[str, bool, str]]:
    import openmc

    results = []

    def add(name, passed, detail):
        results.append((name, bool(passed), detail))

    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = export(script, Path(tmp))

        # Lattice: shape, pin types per position, pitch.
        lattices = [lat for lat in model.geometry.get_all_lattices().values()
                    if isinstance(lat, openmc.RectLattice) and tuple(lat.shape) == (17, 17)]
        if not lattices:
            add("lattice", False, "no 17 x 17 rectangular lattice")
            return results
        lattice = lattices[0]
        kinds = [["F" if "fuel" in materials_in(u) else "G" for u in row] for row in lattice.universes]
        found = ["".join(row) for row in kinds]
        n_fuel = sum(row.count("F") for row in found)
        add("lattice layout", found == LAYOUT,
            f"{n_fuel} fuel pins, {289 - n_fuel} tubes; " + ("matches the map" if found == LAYOUT
                                                             else "differs from the map"))
        add("pin pitch", all(abs(p - PITCH) < LENGTH_TOL for p in lattice.pitch[:2]),
            f"{list(lattice.pitch)} cm (specified {PITCH})")

        # Radii of the fuel pin and the guide tube universes.
        fuel_u = next(u for row in lattice.universes for u in row if "fuel" in materials_in(u))
        tube_u = next((u for row in lattice.universes for u in row if "fuel" not in materials_in(u)), None)
        expected = [FUEL_R, CLAD_R]
        for name, u in (("fuel pin radii", fuel_u), ("guide tube radii", tube_u)):
            radii = cylinder_radii(u) if u is not None else []
            ok = len(radii) == 2 and all(abs(a - b) < LENGTH_TOL for a, b in zip(radii, expected))
            add(name, ok, f"{radii} cm (specified {expected}; no gap)")
        if tube_u is not None:
            inner = materials_in(tube_u)
            add("guide tube contents", inner <= {"water", "cladding"} and "water" in inner,
                f"materials {sorted(k for k in inner if k)}")

        # Reflector: the model's extent beyond the lattice.
        box = model.geometry.bounding_box
        half = 17 * PITCH / 2 + REFLECTOR
        extent = [box.lower_left[0], box.upper_right[0], box.lower_left[1], box.upper_right[1]]
        add("reflector thickness", all(math.isfinite(v) and abs(abs(v) - half) < 1e-3 for v in extent),
            f"x {extent[0]:.3f} to {extent[1]:.3f}, y {extent[2]:.3f} to {extent[3]:.3f} cm "
            f"(specified ±{half:.3f})")

        # Boundaries: vacuum outside; nothing reflective except z planes (axially infinite).
        surfaces = model.geometry.get_all_surfaces().values()
        vacuum = [s for s in surfaces if s.boundary_type == "vacuum"]
        reflective = [s for s in surfaces if s.boundary_type in ("reflective", "periodic", "white")
                      and not isinstance(s, openmc.ZPlane)]
        add("outer boundary", bool(vacuum) and not reflective,
            f"{len(vacuum)} vacuum surfaces; {len(reflective)} reflective radial surfaces")
        z_planes = [s for s in surfaces if isinstance(s, openmc.ZPlane)]
        add("axially infinite", all(s.boundary_type in ("reflective", "transmission") for s in z_planes)
            and not any(s.boundary_type == "vacuum" for s in z_planes),
            "no z planes" if not z_planes else
            f"{len(z_planes)} z planes ({', '.join(sorted({s.boundary_type for s in z_planes}))})")

        # Materials: densities, enrichment, boron, temperatures.
        by_kind = {}
        for mat in model.materials:
            by_kind.setdefault(classify(mat), []).append(mat)
        default_t = (model.settings.temperature or {}).get("default", OPENMC_DEFAULT_TEMPERATURE)
        for kind, density in DENSITY.items():
            mats = by_kind.get(kind, [])
            if not mats:
                add(f"{kind} material", False, "not found")
                continue
            values = [m.get_mass_density() for m in mats]
            add(f"{kind} density", all(abs(v / density - 1) < DENSITY_TOL for v in values),
                f"{', '.join(f'{v:.6g}' for v in values)} g/cm3 (specified {density})")
            temps = [m.temperature if m.temperature is not None else default_t for m in mats]
            add(f"{kind} temperature", all(abs(t - TEMPERATURE) < TEMPERATURE_TOL for t in temps),
                f"{', '.join(f'{t:g}' for t in temps)} K (specified {TEMPERATURE})")
        for fuel in by_kind.get("fuel", []):
            w = mass_fractions(fuel)
            u_total = sum(v for n, v in w.items() if element(n) == "U")
            wt = 100 * w.get("U235", 0.0) / u_total
            add("U-235 enrichment", abs(wt - U235_WT) < 0.05, f"{wt:.3f} wt% of uranium (specified {U235_WT})")
        for water in by_kind.get("water", []):
            w = mass_fractions(water)
            ppm = 1e6 * (w.get("B10", 0.0) + w.get("B11", 0.0))
            add("boron concentration", abs(ppm / BORON_PPM - 1) < 0.02, f"{ppm:.0f} ppm (specified {BORON_PPM:.0f})")
            sab = [name for name, _ in water._sab]
            add("water thermal scattering", "c_H_in_H2O" in sab, f"{sab or 'none'}")

        # Tallies: a thermal mesh flux map over the model and a fuel spectrum.
        thermal = spectrum = False
        for t in model.tallies:
            filters = {type(f).__name__: f for f in t.filters}
            energy = filters.get("EnergyFilter")
            if "flux" not in t.scores or energy is None:
                continue
            edges = list(energy.values)
            if "MeshFilter" in filters and len(edges) == 2 and abs(edges[1] - 0.625) < 1e-6:
                mesh = filters["MeshFilter"].mesh
                lower, upper = mesh.lower_left, mesh.upper_right
                thermal = abs(lower[0] + half) < 1e-2 and abs(upper[0] - half) < 1e-2 \
                    and abs(lower[1] + half) < 1e-2 and abs(upper[1] - half) < 1e-2
            region = filters.get("MaterialFilter") or filters.get("CellFilter")
            if region is not None and len(edges) > 10:
                spectrum = True
        add("thermal flux map tally", thermal, "flux, E < 0.625 eV, mesh over the whole model")
        add("fuel spectrum tally", spectrum, "flux in the fuel with an energy filter")

    uses_examples = "openmc.examples" in script.read_text()
    results.append(("reuse (information)", True,
                    "uses openmc.examples" if uses_examples else "built from the specification"))
    return results


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    results = check(Path(sys.argv[1]).resolve())
    width = max(len(name) for name, _, _ in results)
    for name, passed, detail in results:
        print(f"{'✓' if passed else '✗'} {name:<{width}}  {detail}")
    failed = [name for name, passed, _ in results if not passed]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
