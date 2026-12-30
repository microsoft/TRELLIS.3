from types import MappingProxyType

from . import remeshing, topology
from ._version import __version__
from .cumesh import CuMesh
from .xatlas import Atlas
from .unbake import unbake_normals
from .unbake_gn import (
    ALGORITHM_ID as UNBAKE_GN_ALGORITHM_ID,
	FINAL_GN_CONFIG as _UNBAKE_GN_CONFIG,
	RAW_DIAGNOSTIC_SCHEMA_VERSION as UNBAKE_GN_RAW_DIAGNOSTIC_SCHEMA_VERSION,
    unbake_normals as unbake_normals_gn,
)


UNBAKE_GN_CONFIG = MappingProxyType(_UNBAKE_GN_CONFIG)


__all__ = [
	"Atlas",
	"CuMesh",
	"UNBAKE_GN_ALGORITHM_ID",
	"UNBAKE_GN_CONFIG",
	"UNBAKE_GN_RAW_DIAGNOSTIC_SCHEMA_VERSION",
	"__version__",
	"remeshing",
	"topology",
	"unbake_normals",
	"unbake_normals_gn",
]