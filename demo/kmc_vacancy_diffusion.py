"""Kinetic Monte Carlo demo: vacancy-mediated tracer diffusion in a bcc random alloy.

A single vacancy hops on a periodic bcc lattice. The jump rate to swap with a
neighbouring atom depends on that atom's species:

    rate = NU * exp(-E_m(species) / (k_B T))

The unwrapped displacement of every atom is tracked, the tracer diffusivity of
each species follows from the Einstein relation D = <dr^2> / (6 t), and an
Arrhenius fit gives an apparent activation energy per species.

The migration barriers below are ILLUSTRATIVE numbers chosen for this demo.
They are not fitted to any potential and are not results.
"""
import argparse
import math
import random

import numpy as np

K_B = 8.617333e-5  # Boltzmann constant [eV/K]
NU = 1.0e13        # attempt frequency [1/s]
A0 = 3.2           # lattice parameter [Angstrom], typical for refractory bcc metals

# Illustrative migration barriers [eV]
E_M = {"W": 1.00, "Mo": 0.90, "Nb": 0.80, "Zr": 0.60, "Ti": 0.65, "Ta": 0.85}

# The 8 nearest-neighbour vectors of bcc, in units of a0/2
OFFSETS = [(dx, dy, dz) for dx in (-1, 1) for dy in (-1, 1) for dz in (-1, 1)]


def bcc_lattice(n_cells):
    """Return site coordinates (units of a0/2) and the nearest-neighbour table.

    Periodic box of n_cells^3 cubic cells, 2 sites per cell.
    """
    L = 2 * n_cells
    coords = []
    for i in range(n_cells):
        for j in range(n_cells):
            for k in range(n_cells):
                coords.append((2 * i, 2 * j, 2 * k))
                coords.append((2 * i + 1, 2 * j + 1, 2 * k + 1))
    index = {c: n for n, c in enumerate(coords)}
    neighbours = [
        [index[((x + dx) % L, (y + dy) % L, (z + dz) % L)] for dx, dy, dz in OFFSETS]
        for x, y, z in coords
    ]
    return coords, neighbours


def random_alloy(n_sites, composition, rng):
    """Assign species to sites at random, with the given atomic fractions."""
    names = list(composition)
    counts = [int(round(composition[s] * n_sites)) for s in names]
    counts[-1] = n_sites - sum(counts[:-1])  # make the total exact
    species = [s for s, c in zip(names, counts) for _ in range(c)]
    rng.shuffle(species)
    return species


def run_kmc(T, n_cells=6, n_steps=200_000, composition=None, seed=0):
    """Run one KMC trajectory at temperature T [K].

    Returns the simulated time [s] and the tracer diffusivity per species [m^2/s].
    The vacancy concentration is fixed at 1/N_sites (one vacancy in the box).
    """
    if composition is None:
        composition = {s: 1.0 / len(E_M) for s in E_M}
    rng = random.Random(seed)
    coords, neighbours = bcc_lattice(n_cells)
    n_sites = len(coords)

    species = random_alloy(n_sites, composition, rng)  # species of atom a
    site_atom = list(range(n_sites))                   # atom on each site, -1 = vacancy
    vac = rng.randrange(n_sites)
    removed = site_atom[vac]                           # this atom is taken out
    site_atom[vac] = -1
    disp = [[0, 0, 0] for _ in range(n_sites)]         # unwrapped displacement, units a0/2

    rate_of = {s: NU * math.exp(-E_M[s] / (K_B * T)) for s in composition}
    t = 0.0
    for _ in range(n_steps):
        nbrs = neighbours[vac]
        rates = [rate_of[species[site_atom[s]]] for s in nbrs]
        total = sum(rates)
        # choose one jump with probability rate / total
        r = rng.random() * total
        k = 0
        acc = rates[0]
        while acc < r:
            k += 1
            acc += rates[k]
        s = nbrs[k]
        a = site_atom[s]
        dx, dy, dz = OFFSETS[k]
        # the atom moves from s into the vacancy, i.e. by -offset
        disp[a][0] -= dx
        disp[a][1] -= dy
        disp[a][2] -= dz
        site_atom[vac], site_atom[s] = a, -1
        vac = s
        t += -math.log(1.0 - rng.random()) / total  # residence-time increment

    d = np.array(disp, dtype=float) * (A0 / 2) * 1e-10  # [m]
    r2 = (d ** 2).sum(axis=1)
    sp = np.array(species)
    alive = np.ones(n_sites, dtype=bool)
    alive[removed] = False
    D = {s: r2[(sp == s) & alive].mean() / (6 * t) for s in composition}
    return t, D


def arrhenius_fit(T, D):
    """Fit ln D = ln D0 - Ea / (k_B T). Returns (Ea [eV], D0 [m^2/s])."""
    slope, intercept = np.polyfit(1.0 / np.asarray(T, float), np.log(D), 1)
    return -slope * K_B, math.exp(intercept)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--temps", type=float, nargs="+", default=[1200, 1400, 1600, 1800, 2000])
    p.add_argument("--cells", type=int, default=6, help="bcc cells per edge (6 -> 432 sites)")
    p.add_argument("--steps", type=int, default=200_000, help="vacancy jumps per temperature")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plot", default="arrhenius.png", help="output figure ('' to skip)")
    args = p.parse_args()

    results = {}
    for T in args.temps:
        t, D = run_kmc(T, args.cells, args.steps, seed=args.seed)
        results[T] = D
        print(f"T = {T:6.0f} K   t = {t:.2e} s   " +
              "  ".join(f"{s}: {D[s]:.2e}" for s in E_M))

    print("\nApparent activation energies (migration only, fixed vacancy concentration):")
    fits = {}
    for s in E_M:
        Ea, D0 = arrhenius_fit(args.temps, [results[T][s] for T in args.temps])
        fits[s] = (Ea, D0)
        print(f"  {s:2s}  Ea = {Ea:.2f} eV   D0 = {D0:.2e} m^2/s   (input E_m = {E_M[s]:.2f} eV)")

    if args.plot:
        import matplotlib.pyplot as plt
        invT = 1e4 / np.array(args.temps)
        fig, ax = plt.subplots(figsize=(5, 4))
        for s in E_M:
            ax.semilogy(invT, [results[T][s] for T in args.temps], "o-", label=s)
        ax.set_xlabel("10$^4$ / T  [1/K]")
        ax.set_ylabel("tracer D  [m$^2$/s]")
        ax.set_title("KMC demo, equiatomic W-Mo-Nb-Zr-Ti-Ta")
        ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"\nFigure written to {args.plot}")


if __name__ == "__main__":
    main()
