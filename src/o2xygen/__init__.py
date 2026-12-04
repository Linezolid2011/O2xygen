"""o2xygen — a real-time N-body worldbuilding engine (worlds are files)."""
from . import constants, kepler, system, temperature  # noqa: F401
from . import mass_radius, structure, world, optimize, astroframe, sky  # noqa: F401
from . import nbody  # noqa: F401
# These modules load their grids lazily. Import errors must remain visible rather
# than being silently converted into missing attributes much later at runtime.
from . import stars, star_evolution, wd_mist3, wdcool, lifecycle  # noqa: F401
