"""Example: a 17x17 PWR fuel assembly with guide tubes (eigenvalue).

Pattern: pin universes, a RectLattice with an outer universe, a reflective box
around the lattice, and a fission source over the lattice.

Dimensions and densities are representative values for illustration, not
from a cited benchmark. The guide-tube positions are the standard 17x17 layout
(as in openmc.examples.pwr_assembly).
"""

import numpy as np
import openmc

fuel = openmc.Material(name="UO2 fuel")
fuel.add_element("U", 1.0, enrichment=3.1)  # also adds U-234 and U-236
fuel.add_element("O", 2.0)
fuel.set_density("g/cm3", 10.3)

clad = openmc.Material(name="Zircaloy")
clad.add_element("Zr", 1.0)
clad.set_density("g/cm3", 6.55)

water = openmc.Material(name="Water")
water.add_element("H", 2.0)
water.add_element("O", 1.0)
water.set_density("g/cm3", 0.74)
water.add_s_alpha_beta("c_H_in_H2O")

pitch = 1.26
fuel_or = openmc.ZCylinder(r=0.4096)
clad_ir = openmc.ZCylinder(r=0.4178)
clad_or = openmc.ZCylinder(r=0.4750)
tube_ir = openmc.ZCylinder(r=0.5715)
tube_or = openmc.ZCylinder(r=0.6121)

fuel_pin = openmc.Universe(name="fuel pin", cells=[
    openmc.Cell(fill=fuel, region=-fuel_or),
    openmc.Cell(fill=None, region=+fuel_or & -clad_ir),
    openmc.Cell(fill=clad, region=+clad_ir & -clad_or),
    openmc.Cell(fill=water, region=+clad_or),
])
guide_tube = openmc.Universe(name="guide tube", cells=[
    openmc.Cell(fill=water, region=-tube_ir),
    openmc.Cell(fill=clad, region=+tube_ir & -tube_or),
    openmc.Cell(fill=water, region=+tube_or),
])
water_universe = openmc.Universe(name="water", cells=[openmc.Cell(fill=water)])

# Standard 17x17 guide-tube positions (row, column), plus the central instrument tube.
positions = [(2, 5), (2, 8), (2, 11), (3, 3), (3, 13), (5, 2), (5, 5), (5, 8), (5, 11),
             (5, 14), (8, 2), (8, 5), (8, 8), (8, 11), (8, 14), (11, 2), (11, 5), (11, 8),
             (11, 11), (11, 14), (13, 3), (13, 13), (14, 5), (14, 8), (14, 11)]
universes = np.full((17, 17), fuel_pin)
for row, col in positions:
    universes[row, col] = guide_tube

lattice = openmc.RectLattice(name="assembly")
lattice.pitch = (pitch, pitch)
lattice.lower_left = (-17 * pitch / 2, -17 * pitch / 2)
lattice.universes = universes
lattice.outer = water_universe

box = openmc.model.RectangularPrism(17 * pitch, 17 * pitch, boundary_type="reflective")
geometry = openmc.Geometry([openmc.Cell(name="assembly", fill=lattice, region=-box)])

settings = openmc.Settings()
settings.run_mode = "eigenvalue"
settings.particles = 10_000
settings.batches = 100
settings.inactive = 20
settings.temperature = {"default": 294.0}
half = 17 * pitch / 2
settings.source = openmc.IndependentSource(
    space=openmc.stats.Box([-half, -half, -1.0], [half, half, 1.0]),
    constraints={"fissionable": True},
)

model = openmc.Model(geometry, openmc.Materials([fuel, clad, water]), settings)
model.export_to_model_xml()
