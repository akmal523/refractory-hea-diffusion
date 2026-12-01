# Diffusion in Refractory High-Entropy Alloys (W–Mo–Nb–Zr–Ti–Ta)

Molecular-dynamics study of vacancy-mediated diffusion in bcc refractory high-entropy alloys across about
100 compositions of the W–Mo–Nb–Zr–Ti–Ta system. This repository describes the workflow and contains a small,
self-contained demo of the analysis chain. The production code and data are not public.

## Workflow

1. **Compositions**: sample about 100 alloys from the six-element composition space.
2. **Reference data per alloy**: lattice parameter, vacancy formation energy and entropy.
3. **Melting temperature**: solid–liquid coexistence (modified Z-method) with the GRACE machine-learning
   interatomic potential; sets the temperature grid at 0.5–0.8 T_m.
4. **Chemical equilibration**: Monte Carlo swaps before the diffusion runs, to obtain realistic short-range order.
5. **Diffusion**: long MD runs with a single vacancy using a classical ADP potential, run as SLURM job arrays.
6. **Analysis**: mean-squared displacement per species, tracer diffusivities via the Einstein relation,
   scaling to the equilibrium vacancy concentration, Arrhenius fits (activation energy, prefactor).
7. **Ordering and trends**: Warren–Cowley short-range order parameters, and a Ridge-regression model of the
   activation energy as a function of composition.

Tools: LAMMPS (ADP, GRACE), Python (NumPy, SciPy, pandas, scikit-learn), SLURM.

## Demo: kinetic Monte Carlo of vacancy diffusion

`demo/kmc_vacancy_diffusion.py` replaces MD with a lattice kinetic Monte Carlo model, so it runs on a laptop
in a few seconds. A single vacancy hops on a periodic bcc lattice (432 sites, equiatomic random alloy). The
jump rate depends on the species of the atom that swaps with the vacancy. From the unwrapped trajectories it
computes the tracer diffusivity of each species and fits an Arrhenius law, which is the same analysis chain
as in step 6.

```bash
pip install -r requirements.txt
python demo/kmc_vacancy_diffusion.py            # table + arrhenius.png
python demo/kmc_vacancy_diffusion.py --help     # temperatures, box size, number of jumps
python -m pytest -q                             # tests
```

The migration barriers in the demo are illustrative values, not results. Even so, the demo shows a real
effect of concentrated alloys: fast species (Zr, Ti) come out with a higher apparent activation energy than
their own migration barrier, because their long-range transport depends on jumps of the slower neighbours.

Simplifications compared with the MD workflow: fixed barriers instead of an interatomic potential, no
lattice relaxation, no short-range order, and a fixed vacancy concentration (1/N), so the fitted energies
contain only the migration part.

## References

- S. Starikov et al., *Phys. Rev. Materials* **8**, 043603 (2024): ADP potential, diffusion in refractory alloys.
- A. V. Karavaev et al., *J. Chem. Phys.* **144**, 194507 (2016): modified Z-method.
- J. M. Cowley, *Phys. Rev.* **77**, 669 (1950): short-range order parameters.

## License

MIT, see `LICENSE`.
