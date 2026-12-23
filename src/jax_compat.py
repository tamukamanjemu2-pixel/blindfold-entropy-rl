"""JAX / Brax version shims (Brax 0.14 + JAX 0.10)."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _device_put_replicated(x, devices):
    """Drop-in for deprecated jax.device_put_replicated (see JAX migrate_pmap)."""
    devices = np.asarray(devices)
    mesh = Mesh(devices, ("x",))
    sharding = NamedSharding(mesh, P("x"))

    def _put_leaf(y):
        stacked = jnp.stack([y] * len(devices))
        return jax.device_put(stacked, sharding)

    return jax.tree.map(_put_leaf, x)


try:
    _has_put_replicated = callable(jax.device_put_replicated)  # type: ignore[attr-defined]
except AttributeError:
    _has_put_replicated = False

if not _has_put_replicated:
    jax.device_put_replicated = _device_put_replicated  # type: ignore[attr-defined]