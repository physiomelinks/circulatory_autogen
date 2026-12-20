'''1D partial differential equations: a definition (the mathematics, ``definition``), kept apart
from the discretisers that turn it into ODEs (``fd``, finite differences; ``fem``, finite
elements on FEniCSx) and the solvers that integrate them. ``verification`` holds the convergence checks every discretiser and solver pair must pass.'''

from libcuflynx.pde.definition import PDEDefinition, load_pde_definition, parse_pde_definition

__all__ = ['PDEDefinition', 'load_pde_definition', 'parse_pde_definition']
