"""Example: a 2D PWR pin cell in an infinite lattice (eigenvalue).

Pattern: materials with explicit nuclides, cylinders inside a reflective square
prism, a fission source constrained to fissionable material.

Dimensions and densities are representative values for illustration, not
from a cited benchmark.
"""

import openmc
from openmc.data import atomic_mass

# UO2 at 4.0 wt% U-235, only U-235 and U-238: convert wt% to atom fractions.
n235, n238 = 0.04 / atomic_mass("U235"), 0.96 / atomic_mass("U238")
fuel = openmc.Material(name="UO2 fuel")
fuel.add_nuclide("U235", n235 / (n235 + n238))
fuel.add_nuclide("U238", n238 / (n235 + n238))
fuel.add_element("O", 2.0)
fuel.set_density("g/cm3", 10.4)

clad = openmc.Material(name="Zircaloy")
clad.add_element("Zr", 1.0)
clad.set_density("g/cm3", 6.55)

water = openmc.Material(name="Water")
water.add_element("H", 2.0)
water.add_element("O", 1.0)
water.set_density("g/cm3", 0.74)
water.add_s_alpha_beta("c_H_in_H2O")

fuel_or = openmc.ZCylinder(r=0.4096)
clad_ir = openmc.ZCylinder(r=0.4178)
clad_or = openmc.ZCylinder(r=0.4750)
cell_box = openmc.model.RectangularPrism(1.26, 1.26, boundary_type="reflective")

cells = [
    openmc.Cell(name="fuel", fill=fuel, region=-fuel_or),
    openmc.Cell(name="gap", fill=None, region=+fuel_or & -clad_ir),  # void gap
    openmc.Cell(name="clad", fill=clad, region=+clad_ir & -clad_or),
    openmc.Cell(name="water", fill=water, region=+clad_or & -cell_box),
]
geometry = openmc.Geometry(openmc.Universe(cells=cells))

settings = openmc.Settings()
settings.run_mode = "eigenvalue"
settings.particles = 10_000
settings.batches = 100
settings.inactive = 20
settings.temperature = {"default": 294.0}
settings.source = openmc.IndependentSource(
    space=openmc.stats.Box([-0.4096, -0.4096, -1.0], [0.4096, 0.4096, 1.0]),
    constraints={"fissionable": True},
)

model = openmc.Model(geometry, openmc.Materials([fuel, clad, water]), settings)
model.export_to_model_xml()
