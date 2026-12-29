import sys
from pathlib import Path

# Make the project root importable (tools.py, config.py live there).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
