# src/cotxp/__init__.py
from importlib.metadata import version, PackageNotFoundError
try:
    __version__ = version("cotxp")
except PackageNotFoundError:
    __version__ = "0.0.0"
