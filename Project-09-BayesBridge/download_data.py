from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO
import pandas as pd
URL='https://archive.ics.uci.edu/static/public/73/mushroom.zip'
OUT=Path(__file__).parent/'data'/'mushrooms.csv'
COLUMNS=['class','cap-shape','cap-surface','cap-color','bruises','odor','gill-attachment','gill-spacing','gill-size','gill-color','stalk-shape','stalk-root','stalk-surface-above-ring','stalk-surface-below-ring','stalk-color-above-ring','stalk-color-below-ring','veil-type','veil-color','ring-number','ring-type','spore-print-color','population','habitat']
def main():
    OUT.parent.mkdir(parents=True,exist_ok=True); print('Downloading official UCI Mushroom dataset...')
    with urlopen(URL,timeout=40) as response: archive=ZipFile(BytesIO(response.read()))
    matches=[n for n in archive.namelist() if n.lower().endswith('agaricus-lepiota.data')]
    if not matches: raise RuntimeError(f'agaricus-lepiota.data not found: {archive.namelist()}')
    with archive.open(matches[0]) as raw: df=pd.read_csv(raw,header=None,names=COLUMNS,dtype=str)
    df.to_csv(OUT,index=False); print(f'Saved {len(df):,} rows to {OUT}'); print('stalk-root ? values:',(df['stalk-root']=='?').sum()); print(df.head())
if __name__=='__main__': main()
