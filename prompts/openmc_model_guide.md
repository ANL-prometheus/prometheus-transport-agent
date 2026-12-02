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
- Natural elements (e.g. "natural zirconium") with `add_element`; an enrichment
  given only as wt% U-235 with `add_element("U", 1.0, enrichment=x)`.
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
- A lattice given as a map of letters (one per pin) has its first row at the top
  (+y), like `RectLattice.universes`; each letter names a universe.
- Pin cells, assemblies and cores are 2D (infinite in z: no z planes, every cell
  unbounded in z) unless the spec gives a height or axial features. A reflector or
  vacuum boundary then applies radially only.
- A standard 17x17 PWR assembly has 24 guide tubes and a central instrument tube
  (water-filled Zr tubes) at these (row, column) lattice positions, 0-based;
  never a regular grid:
  (2, 5), (2, 8), (2, 11), (3, 3), (3, 13), (5, 2), (5, 5), (5, 8), (5, 11), (5, 14),
  (8, 2), (8, 5), (8, 8), (8, 11), (8, 14), (11, 2), (11, 5), (11, 8), (11, 11), (11, 14),
  (13, 3), (13, 13), (14, 5), (14, 8), (14, 11)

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
- For a flux map: a `flux` tally with a `MeshFilter` on a 2D `openmc.RegularMesh`
  (two dimensions, x and y) covering the region asked for (the fuel, the lattice,
  or the whole model), with about one mesh cell per pin or finer (e.g. 17x17 pins:
  34x34 or more). A "fine" map has a few hundred bins per side (e.g. 300x300); it
  looks smooth but needs more particles. For a thermal flux map, add a one-bin
  `EnergyFilter([0.0, 0.625])`. Name it e.g. "thermal flux map".
- In a 3D geometry (e.g. a sphere), a 2D flux map is a mesh one bin thick in z
  through the plane of interest (e.g. z from -1 to 1 cm), about 200x200 bins.
- For an energy spectrum: a `flux` tally with
  `openmc.EnergyFilter.from_group_structure("CCFE-709")` (a fine structure, so
  the plot is a smooth curve), plus a one-bin `CellFilter` or `MaterialFilter`
  for the region (e.g. the fuel). Name it e.g. "fuel flux spectrum".
- A tally is plotted over its one filter with more than one bin; every other
  filter on it must have a single bin.
