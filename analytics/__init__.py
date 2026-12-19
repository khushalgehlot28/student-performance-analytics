"""Student Performance Analytics — EDA and regression from scratch."""
from .dataset import generate_students, load_students
from .report import analyze
__all__ = ["generate_students", "load_students", "analyze"]
__version__ = "1.0.0"
