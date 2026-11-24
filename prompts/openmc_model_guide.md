# Writing OpenMC 0.16 models: conventions and pitfalls

## Structure
- Build `openmc.Material`s, an `openmc.Geometry`, `openmc.Settings` and optional
  `openmc.Tallies`, combine them in `openmc.Model`, and end with
  `model.export_to_model_xml()`. Never call `model.run()` or `openmc.run()`.
- Don't set cross-section paths: the nuclear data is configured already.
- Plain Python with `openmc`, `openmc.data` and `numpy` only. No file reads, no
  network, no subprocesses.

## Materials
- Give every material a unique `name`, exactly as in the spec.
- `set_density("g/cm3", value)` unless the spec gives atom densities
  (`"atom/b-cm"`).
- Enrichment: `add_element("U", 1.0, enrichment=x)` (wt%) also adds U-234 and
  U-236 by OpenMC's correlation. If the spec says only U-235 and U-238, convert
  wt% to atom fractions with `openmc.data.atomic_mass` and use `add_nuclide`.
- Use one percent type (`"ao"` or `"wo"`) within a material.
- Light water needs `add_s_alpha_beta("c_H_in_H2O")`; graphite `c_Graphite`;
  heavy water `c_D_in_D2O`; polyethylene `c_H_in_CH2`; ZrH `c_H_in_ZrH`.
- Boron in water by ppm (mass): build water and boron as separate materials and
  use `openmc.Material.mix_materials([water, boron], [1 - ppm*1e-6, ppm*1e-6], "wo")`,
  then name the mixture and add its S(alpha,beta).
- Temperatures: the library has data at about 294, 600, 900, 1200 and 2500 K.
  Set `settings.temperature = {"default": T}` (and, if needed,
  `"method": "interpolation"`).

## Geometry
- Surfaces: `openmc.ZCylinder(r=)`, `openmc.Sphere(r=)`, `openmc.ZPlane(z0=)`,
  `openmc.model.RectangularPrism(width, height, boundary_type=)`,
  `openmc.model.HexagonalPrism(edge_length=, orientation=, boundary_type=)`.
- Every point inside the outer boundary must be in exactly one cell: no gaps (lost
  particles) and no overlaps. Regions of neighbouring cells must share surfaces
  with opposite senses (`-s` and `+s`).
- The outermost surfaces carry the boundary condition: `"reflective"` for an
  infinite lattice, `"vacuum"` for a finite system. A 2D model may be infinite in z
  (no z planes) only if every cell is unbounded in z.
- Void cells have `fill=None`; say so in the spec (e.g. a fuel-clad gap modeled as
  void).
- Lattices: `openmc.RectLattice` with `pitch`, `lower_left`, a 2D array of
  universes (row 0 is the top row, at the largest y) and `outer`. Pin universes are
  unbounded outside their last cylinder.

## Settings
- Eigenvalue: `run_mode = "eigenvalue"`, `particles`, `batches`, `inactive`
  (fewer than `batches`), and a source over the fuel, e.g.
  `openmc.IndependentSource(space=openmc.stats.Box(lower, upper), constraints={"fissionable": True})`.
- Fixed source: `run_mode = "fixed source"`, `particles`, `batches`, and a
  source with space, angle and energy. For photons set
  `settings.photon_transport = True`.
- Defaults unless the spec asks for more: eigenvalue 10,000 particles, 100
  batches, 20 inactive; fixed source 10,000 particles, 10 batches. The agent
  refuses runs over its particles x batches limit (10 million by default).

## Tallies
- `openmc.Tally(name=)` with filters (`CellFilter`, `MaterialFilter`,
  `SurfaceFilter`, `EnergyFilter`, `MeshFilter` on an `openmc.RegularMesh`) and
  scores (`flux`, `fission`, `absorption`, `current`, `pulse-height`, ...).
- Pass them as `openmc.Model(..., tallies=openmc.Tallies([...]))`.
