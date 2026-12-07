import pathlib
import sys

# always test the repository copy of pylimma, not a site-packages install
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
