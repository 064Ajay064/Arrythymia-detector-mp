import wfdb
import os

os.makedirs('mitdb', exist_ok=True)
records = ['100', '101']

for r in records:
    try:
        print(f'Downloading record {r}...')
        wfdb.dl_database('mitdb', dl_dir='mitdb', records=[r])
        print(f'Downloaded {r}')
    except Exception as e:
        print(f'Error downloading {r}: {e}')
