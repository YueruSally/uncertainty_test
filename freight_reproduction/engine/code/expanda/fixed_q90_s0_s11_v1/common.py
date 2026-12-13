from pathlib import Path
from release_common import canonical, digest, read, write, require
HERE=Path(__file__).resolve().parent
EXP=HERE.parent
ENGINE=EXP/"formal_icm_s0_v1/src"
DATA=EXP/"formal_icm_s0_v1/assets/data/data_expanded.xlsx"
OBJECTIVES=("cost","emission","makespan")
def verify(files):
    for p,h in files.items(): require(digest(p)==h,"Input hash mismatch: "+str(p))
