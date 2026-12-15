'''Загрузка одного снимка в транзакции PostgreSQL.'''

import hashlib, os, urllib.request, zipfile
from pathlib import Path
from datetime import date
import psycopg
import pandas as pd
from src.plots import save_plots

RAW = Path('data/raw/cs-training.csv')
URL = 'https://huggingface.co/datasets/algcache/GiveMeSomeCredit/resolve/main/Give-Me-Some-Credit.zip'
SHA = '1bd46da486a5708c58c7b01a034fae2a13b327f6f7b62ea7ba4fe3b5824b24ac'
COLS = 'id,y,util,age,d30,debt,income,lines,d90,estate,d60,deps'
SNAP = os.getenv('SNAPSHOT', date.today().isoformat())


def download():
    RAW.parent.mkdir(parents=True, exist_ok=True)

    if not RAW.exists():
        archive = RAW.with_suffix('.zip')

        urllib.request.urlretrieve(URL, archive)

        with zipfile.ZipFile(archive) as z:
            RAW.write_bytes(z.read('cs-training.csv'))

    if hashlib.sha256(RAW.read_bytes()).hexdigest() != SHA:
        raise ValueError('Проверьте версию cs-training.csv')


def load(con, path, snap):
    for name in ['schema', 'layers']:
        con.execute(Path(f'sql/{name}.sql').read_text())

    con.execute('DELETE FROM raw.credit WHERE snapshot=%s', (snap,))

    # COPY сохраняет исходные значения, дату загрузки назначаем отдельно.
    con.execute(
        'CREATE TEMP TABLE stage ON COMMIT DROP AS SELECT '
        + COLS
        + ' FROM raw.credit LIMIT 0'
    )

    with con.cursor().copy(
        'COPY stage FROM STDIN (FORMAT csv,HEADER, NULL "NA")'
    ) as stream:
        stream.write(path.read_bytes())

    con.execute('INSERT INTO raw.credit SELECT *,%s FROM stage', (snap,))

    return con.execute('SELECT features.backfill(%s,%s)', (snap, snap)).fetchone()[0]


def dataset(con, snap):
    cur = con.execute(
        'SELECT f.*,c.y,c.age FROM features.credit f JOIN cleaned.credit c USING(snapshot,id) WHERE snapshot=%s ORDER BY id',
        (snap,),
    )

    return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description]).drop(
        columns=['snapshot', 'id']
    )


def eda(frame, out):
    out.mkdir(parents=True, exist_ok=True)
    frame.info()

    stats = frame.describe(percentiles=[0.25, 0.5, 0.75, 0.99]).T

    q = stats['75%'] - stats['25%']

    stats['outside_iqr'] = (
        (frame < stats['25%'] - 1.5 * q) | (frame > stats['75%'] + 1.5 * q)
    ).sum()

    stats['nulls'] = frame.isna().sum()

    stats.to_csv(out / 'stats.csv')

    corr = frame.corr()

    save_plots(frame, corr, out)

    print(stats, frame.y.value_counts(normalize=True))


if __name__ == '__main__':
    download()

    eda(
        pd.read_csv(RAW, header=0, names=COLS.split(',')).drop(columns='id'),
        Path('docs/eda'),
    )

    with psycopg.connect(os.environ['DATABASE_URL']) as con:
        print('Количество строк', load(con, RAW, SNAP))