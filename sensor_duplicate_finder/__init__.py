"""Find stretches of sensor recordings that were written twice, bit for bit."""

from .matching import find_duplicates

__all__ = ["find_duplicates"]
__version__ = "0.1.0"
