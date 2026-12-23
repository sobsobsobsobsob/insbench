"""Golden snapshots of the random streams and the numpy primitives insbench relies on.

``raw_streams`` pins the bit streams themselves (PCG64DXSM + SeedSequence + stream
keys). numpy guarantees these are stable, so any change is a bug in insbench.

``primitives`` pins numpy's distribution methods, which numpy does *not* promise to
keep stable across releases (NEP 19). CI runs this file at both ends of the supported
numpy range, so a numpy release that changes a sampler is caught before it silently
changes generated data. Each primitive draws from its own sub-stream, so adding a
primitive here never changes the others.

``keyed_streams`` pins the bit streams of keyed sample seeds (spec §14.5.5, D-160): the
HMAC-SHA-256 entropy on top of the same PCG64DXSM + SeedSequence + stream keys. It is an
addition: plain seeds keep the streams of ``raw_streams``.
"""

import numpy as np

from insbench.rng import STREAMS, Domain, KeyedSeed, sample_stream, world_stream

N = 1_000
SEEDS = (0, 2**127 + 12345)
KEYED_SEEDS = (*SEEDS, 137036052288502636482370491255370861971)
"""The seeds above and the sample seed of ``suite-practice`` ``L2-H01`` under the public
practice key (spec §14.5.6)."""
KEYED_PATHS = (("features", "density"), ("corruption", "errors", "fuel"))
"""Sub-streams pinned besides the roots: a feature and a level-4 corruption column."""


def test_raw_streams(golden):
    columns = {}
    for seed in SEEDS:
        for name, domain in sorted(STREAMS.items()):
            factory = world_stream if domain is Domain.WORLD else sample_stream
            columns[f"{name}/{seed}"] = factory(seed, name).bit_generator.random_raw(64)
    golden("rng_raw_streams", columns)


def test_keyed_streams(golden):
    columns = {}
    for seed in KEYED_SEEDS:
        keyed = KeyedSeed(seed)
        paths = [(name,) for name, domain in sorted(STREAMS.items()) if domain is Domain.SAMPLE]
        for path in (*paths, *KEYED_PATHS):
            stream = sample_stream(keyed, *path)
            columns[f"{'/'.join(path)}/{seed}"] = stream.bit_generator.random_raw(16)
    golden("keyed_streams", columns)


def primitive(name: str) -> np.random.Generator:
    return sample_stream(20261008, "features", "golden", name)


def test_primitives(golden):
    brand_p = np.array([12, 10, 9, 8, 7, 6, 5, 4, 3, 3, 2, 1], dtype=float)
    columns = {
        "random": primitive("random").random(N),
        "uniform": primitive("uniform").uniform(1.0, 30.0, N),
        "integers_small": primitive("integers_small").integers(0, 100, N),
        "integers_wide": primitive("integers_wide").integers(0, 2**40, N),
        # The claim keys of the amounts stream (spec §10.2, §10.4).
        "integers_52": primitive("integers_52").integers(0, 2**52, N, dtype=np.int64),
        "standard_normal": primitive("standard_normal").standard_normal(N),
        "normal": primitive("normal").normal(3.0, 2.0, N),
        "lognormal": primitive("lognormal").lognormal(4.0, 1.3, N),
        "exponential": primitive("exponential").exponential(3.0, N),
        "gamma_frailty": primitive("gamma_frailty").gamma(1 / 0.3, 0.3, N),
        "gamma_small_shape": primitive("gamma_small_shape").gamma(0.5, 2.0, N),
        "gamma_large_shape": primitive("gamma_large_shape").gamma(3.3, 1.0, N),
        "beta": primitive("beta").beta(2.0, 3.2, N),
        "beta_below_one": primitive("beta_below_one").beta(0.9, 1.3, N),
        "poisson_rare": primitive("poisson_rare").poisson(0.05, N),
        "poisson_mid": primitive("poisson_mid").poisson(3.7, N),
        "poisson_large": primitive("poisson_large").poisson(25.0, N),
        "binomial": primitive("binomial").binomial(11, 0.22, N),
        "choice_weighted": primitive("choice_weighted").choice(12, N, p=brand_p / brand_p.sum()),
        "permutation": primitive("permutation").permutation(N),
    }
    golden("rng_primitives", columns)
