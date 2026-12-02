"""Reference model for the PWR assembly specification (pwr_assembly_spec.md):
OpenMC's simplified BEAVRS-derived assembly (openmc.examples.pwr_assembly) with
the specification's changes: a 20 cm radial reflector of the same borated water,
vacuum outside, an open assembly perimeter, and the two requested tallies.
pwr_assembly_spec_check.py must pass on it."""

import openmc
import openmc.examples

model = openmc.examples.pwr_assembly()
lattice = next(iter(model.geometry.get_all_lattices().values()))
water = next(m for m in model.materials if "water" in m.name.lower())

half = 17 * 1.26 / 2
outer = half + 20.0
assembly = openmc.model.RectangularPrism(2 * half, 2 * half)  # open: transmission
boundary = openmc.model.RectangularPrism(2 * outer, 2 * outer, boundary_type="vacuum")
model.geometry = openmc.Geometry([
    openmc.Cell(name="assembly", fill=lattice, region=-assembly),
    openmc.Cell(name="reflector", fill=water, region=+assembly & -boundary),
])

model.settings.particles = 10_000
model.settings.batches = 100
model.settings.inactive = 20
model.settings.source = openmc.IndependentSource(
    space=openmc.stats.Box([-half, -half, -1.0], [half, half, 1.0]),
    constraints={"fissionable": True},
)

mesh = openmc.RegularMesh()
mesh.dimension = [300, 300]
mesh.lower_left = [-outer, -outer]
mesh.upper_right = [outer, outer]
thermal = openmc.Tally(name="thermal flux map")
thermal.filters = [openmc.MeshFilter(mesh), openmc.EnergyFilter([0.0, 0.625])]
thermal.scores = ["flux"]
fuel = next(m for m in model.materials if m.name == "Fuel")
spectrum = openmc.Tally(name="fuel flux spectrum")
spectrum.filters = [openmc.MaterialFilter([fuel]), openmc.EnergyFilter.from_group_structure("CCFE-709")]
spectrum.scores = ["flux"]
model.tallies = openmc.Tallies([thermal, spectrum])

model.export_to_model_xml()
