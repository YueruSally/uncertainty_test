from s10_common import *
import argparse
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','report']);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--source',required=True,type=Path);a=ap.parse_args()
    if a.mode=='prepare':
        from prepare import prepare
        prepare(a.out,a.source)
    else:
        from report import summary
        folder=summary(a.out);write(a.out/'LATEST_REPORT.json',dict(directory=str(folder)));print('[REPORT]',folder,flush=True)
