"""Example: fixed-source shielding: a point source inside a concrete shell.

Pattern: fixed-source run mode, a monoenergetic isotropic point source, nested
spheres with a vacuum outer boundary, and tallies: an energy spectrum in a cell
and the current leaving through a surface.

The concrete composition and dimensions are representative values for
illustration, not from a cited benchmark.
"""

import openmc

concrete = openmc.Material(name="Ordinary concrete")
# Mass fractions; a simplified ordinary concrete, 2.3 g/cm3 (state the source in the spec).
for element, fraction in [("H", 0.01), ("O", 0.532), ("Si", 0.337), ("Al", 0.034),
                          ("Ca", 0.044), ("Fe", 0.014), ("Na", 0.029)]:
    concrete.add_element(element, fraction, percent_type="wo")
concrete.set_density("g/cm3", 2.3)

air = openmc.Material(name="Air")
air.add_element("N", 0.755, percent_type="wo")
air.add_element("O", 0.232, percent_type="wo")
air.add_element("Ar", 0.013, percent_type="wo")
air.set_density("g/cm3", 0.0012)

inner = openmc.Sphere(r=50.0)
outer = openmc.Sphere(r=80.0)
boundary = openmc.Sphere(r=100.0, boundary_type="vacuum")

cavity = openmc.Cell(name="cavity", fill=air, region=-inner)
shield = openmc.Cell(name="shield", fill=concrete, region=+inner & -outer)
outside = openmc.Cell(name="outside", fill=air, region=+outer & -boundary)
geometry = openmc.Geometry([cavity, shield, outside])

settings = openmc.Settings()
settings.run_mode = "fixed source"
settings.particles = 10_000
settings.batches = 10
settings.source = openmc.IndependentSource(
    space=openmc.stats.Point((0.0, 0.0, 0.0)),
    angle=openmc.stats.Isotropic(),
    energy=openmc.stats.Discrete([14.1e6], [1.0]),  # 14.1 MeV D-T neutrons
)

spectrum = openmc.Tally(name="flux spectrum outside the shield")
spectrum.filters = [openmc.CellFilter(outside),
                    openmc.EnergyFilter.from_group_structure("CCFE-709")]
spectrum.scores = ["flux"]

leakage = openmc.Tally(name="current through the outer shield surface")
leakage.filters = [openmc.SurfaceFilter(outer)]
leakage.scores = ["current"]

model = openmc.Model(geometry, openmc.Materials([concrete, air]), settings,
                     tallies=openmc.Tallies([spectrum, leakage]))
model.export_to_model_xml()
