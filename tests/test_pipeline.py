import os
from pathlib import Path
import psycopg, pytest, numpy as np, pandas as pd
from src.etl_pipeline import load, dataset, eda
from src.train import run
from src.monitor import check
from api.main import Application


def test_sql(tmp_path):
    # Все изменения тестовой даты откатываются вместе с DDL.
    path = tmp_path / 'input.csv'

    path.write_text(
        'header\n1,0,9,40,98,12,NA,3,0,4,0,NA\n2,0,9,40,98,12,NA,3,0,4,0,NA\n3,1,1,0,0,1,2,2,1,1,2,2\n'
    )

    snap = '2099-01-01'
    
    with psycopg.connect(os.environ['DATABASE_URL']) as con, con.transaction(
        force_rollback=True
    ):
        assert load(con, path, snap) == 1
        assert con.execute(
            'select features.backfill(%s,%s)', (snap, snap)
        ).fetchone() == (1,)

        row = dataset(con, snap).drop(columns=['age', 'y']).iloc[0].to_dict()

        assert (
            row
            == Application(
                util=9,
                d30=98,
                debt=12,
                income=None,
                lines=3,
                d90=0,
                estate=4,
                d60=0,
                deps=None,
            ).vector()
        )


def test_training(tmp_path):
    # Искусственный набор используется только для проверки конвейера.
    rng = np.random.default_rng(42)

    df = pd.DataFrame(rng.random((2000, 3)), columns=['a', 'b', 'c'])

    df['y'] = rng.integers(0, 2, len(df))
    df['age'] = rng.integers(18, 85, len(df))

    eda(df, tmp_path)

    models = tmp_path / 'models'

    result = run(df, models, trees=2)

    for name in ('results.json', 'errors.csv', 'calibration.csv'):
        assert (tmp_path / 'docs' / 'training' / name).is_file()
        assert not (models / name).exists()
    assert (models / 'manifest.json').is_file()
    assert (models / 'credit.cbm').is_file()

    assert len(result['scores']) == 4
    assert sum(v['n'] for v in result['audit'].values()) + result['train'] == len(df)


def test_quality():
    df = pd.DataFrame({'y': [1, 0], 'p': [0.2, 0.9]})

    assert check(df)[1]

    with pytest.raises(ValueError):
        check(df.assign(p=2))


def test_release_gate():
    from src.fairness import gate

    group = dict(fpr=0.1, recall=0.6)

    assert gate({'a': group, 'b': group})['passed']

    assert not gate({'a': group, 'b': group | {'recall': 0.3}})['passed']

    with pytest.raises(ValueError):
        gate({'a': group})