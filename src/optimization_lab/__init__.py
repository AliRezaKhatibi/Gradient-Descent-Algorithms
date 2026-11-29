"""Numerical optimization tools."""
from .core import Optimizer, Result, minimize, minimize_batches, native_available
from .schedules import schedule

__version__ = "1.0.0.2"
__all__ = ["Optimizer", "Result", "minimize", "minimize_batches", "native_available", "schedule"]
