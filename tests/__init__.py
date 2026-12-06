"""Test package for beidan_three_agents.

Ensures src directory is added to sys.path so pytest runs cleanly out of the box.
"""

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
