"""Make the src/ layout importable when running pytest without install."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
