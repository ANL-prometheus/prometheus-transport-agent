"""Reference model for the task pincell_uo2_3pct (reviewed by hand).

Exactly the model the task's prompt describes, run with many particles so its
uncertainty is small. Run it with `make eval-reference TASK=pincell_uo2_3pct`.
"""

import openmc
from openmc.data import atomic_mass

# Uranium: 3.0 wt% U-235, the rest U-238 (no U-234 or U-236), as atom fractions.
n235 = 0.03 / atomic_mass("U235")
n238 = 0.97 / atomic_mass("U238")

fuel = openmc.Material(name="UO2, 3.0 wt% U-235")
fuel.add_nuclide("U235", n235 / (n235 + n238))
fuel.add_nuclide("U238", n238 / (n235 + n238))
fuel.add_element("O", 2.0)
fuel.set_density("g/cm3", 10.4)

clad = openmc.Material(name="Zirconium")
clad.add_element("Zr", 1.0)
clad.set_density("g/cm3", 6.55)

water = openmc.Material(name="Light water")
water.add_element("H", 2.0)
water.add_element("O", 1.0)
water.set_density("g/cm3", 0.74)
water.add_s_alpha_beta("c_H_in_H2O")

fuel_or = openmc.ZCylinder(r=0.39)
gap_or = openmc.ZCylinder(r=0.40)
clad_or = openmc.ZCylinder(r=0.46)
box = openmc.model.RectangularPrism(1.26, 1.26, boundary_type="reflective")

cells = [
    openmc.Cell(fill=fuel, region=-fuel_or),
    openmc.Cell(fill=None, region=+fuel_or & -gap_or),  # void gap
    openmc.Cell(fill=clad, region=+gap_or & -clad_or),
    openmc.Cell(fill=water, region=+clad_or & -box),
]
geometry = openmc.Geometry(openmc.Universe(cells=cells))

settings = openmc.Settings()
settings.run_mode = "eigenvalue"
settings.particles = 100_000
settings.batches = 250
settings.inactive = 50
settings.temperature = {"default": 294.0}
settings.source = openmc.IndependentSource(
    space=openmc.stats.Point(), constraints={"fissionable": True}
)

model = openmc.Model(geometry, openmc.Materials([fuel, clad, water]), settings)
model.export_to_model_xml()
