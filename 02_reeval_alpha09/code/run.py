"""Read-only table regeneration entry; experiments are never launched here."""
from pathlib import Path
import subprocess,sys
subprocess.run([sys.executable,'-B',str(Path(__file__).resolve().parents[1]/'make_tables.py'),*sys.argv[1:]],check=True)
