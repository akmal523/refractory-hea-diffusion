import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
import kmc_vacancy_diffusion as kmc  # noqa: E402


def test_bcc_has_8_distinct_neighbours():
    coords, nbrs = kmc.bcc_lattice(3)
    assert len(coords) == 54
    assert all(len(set(n)) == 8 for n in nbrs)


def test_composition_is_exact():
    import random
    sp = kmc.random_alloy(432, {s: 1 / 6 for s in kmc.E_M}, random.Random(0))
    assert len(sp) == 432 and all(sp.count(s) == 72 for s in kmc.E_M)


def test_pure_metal_recovers_migration_barrier():
    temps = [1200, 1600, 2000]
    D = [kmc.run_kmc(T, n_cells=4, n_steps=20_000, composition={"W": 1.0}, seed=1)[1]["W"]
         for T in temps]
    Ea, _ = kmc.arrhenius_fit(temps, D)
    assert abs(Ea - kmc.E_M["W"]) < 0.1
