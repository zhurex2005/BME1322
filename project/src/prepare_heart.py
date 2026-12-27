"""Convert UCI's headerless processed.cleveland.data into the expected CSV."""
import argparse
from pathlib import Path
import pandas as pd
from checks import HEART_COLUMNS


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    frame=pd.read_csv(args.input,header=None,na_values=['?'])
    if frame.shape[1] != len(HEART_COLUMNS):
        p.error(f'Expected {len(HEART_COLUMNS)} columns, found {frame.shape[1]}')
    frame.columns=HEART_COLUMNS
    args.out.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(args.out,index=False)
    print(f'Converted {frame.shape[0]} rows × {frame.shape[1]} columns: {args.out}')
