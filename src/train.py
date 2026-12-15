'''Выбор на обучении, затем единая контрольная оценка.'''

import os, json, hashlib, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd, psycopg
from sklearn import metrics as m
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from catboost import CatBoostClassifier
from src.etl_pipeline import dataset, SNAP
from src.model_plots import save_model_plots

THRESHOLD = 0.15

def candidates(trees):
    return {
        'LR': [
            (
                dict(C=c),
                make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500)),
            )
            for c in [0.01, 1]
        ],
        'Tree': [
            (
                dict(max_depth=d),
                DecisionTreeClassifier(
                    max_depth=d, min_samples_leaf=60, random_state=42
                ),
            )
            for d in [4, 8]
        ],
        'RF': [
            (
                dict(max_depth=d),
                RandomForestClassifier(
                    n_estimators=trees,
                    max_depth=d,
                    min_samples_leaf=12,
                    n_jobs=2,
                    random_state=42,
                ),
            )
            for d in [6, 12]
        ],
        'CatBoost': [
            (
                dict(depth=d),
                CatBoostClassifier(
                    depth=d,
                    iterations=trees * 3,
                    learning_rate=0.09,
                    verbose=False,
                    random_seed=42,
                    thread_count=2,
                    allow_writing_files=False,
                ),
            )
            for d in [4, 6]
        ],
    }


def evaluate(y, p, t=THRESHOLD):
    pred = p >= t

    tn, fp, fn, tp = m.confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()

    return dict(
        auc=m.roc_auc_score(y, p),
        ap=m.average_precision_score(y, p),
        brier=m.brier_score_loss(y, p),
        precision=tp / max(tp + fp, 1),
        recall=tp / (tp + fn),
        fpr=fp / (tn + fp),
        f1=2 * tp / max(2 * tp + fp + fn, 1),
        review=pred.mean(),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        n=len(y),
    )


def run(df, out, trees=60, plots_dir=None):
    out = Path(out)
    out.mkdir(exist_ok=True)

    # Модели остаются в models, а метрики и графики сохраняем вместе.
    reports = out.parent / 'docs' / 'training'
    reports.mkdir(parents=True, exist_ok=True)

    X = df.drop(columns=['y', 'age'])
    y = df.y

    # Идентичные векторы не должны пересекать границу выборок.
    groups = pd.util.hash_pandas_object(X, index=False)

    train, test = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(
            X, y, groups
        )
    )

    a, b = X.iloc[train], y.iloc[train]

    folds = list(
        StratifiedGroupKFold(3, shuffle=True, random_state=42).split(
            a, b, groups.iloc[train]
        )
    )

    scores = {}
    fitted = {}

    for name, options in candidates(trees).items():
        rows = []

        for params, model in options:
            vals = []

            for i, j in folds:
                model.fit(a.iloc[i], b.iloc[i])

                vals.append(
                    m.roc_auc_score(b.iloc[j], model.predict_proba(a.iloc[j])[:, 1])
                )

            rows.append(
                dict(params=params, folds=vals, mean=np.mean(vals), sd=np.std(vals))
            )

            print(name, rows[-1], flush=True)

        k = int(np.argmax([r['mean'] for r in rows]))

        fitted[name] = options[k][1].fit(a, b)

        scores[name] = dict(grid=rows, best=rows[k])\
    
    winner = max(scores, key=lambda n: scores[n]['best']['mean'])

    z = X.iloc[test]

    labels = y.iloc[test]

    ages = df.age.iloc[test]

    predictions = {}

    for name, model in fitted.items():
        p = model.predict_proba(z)[:, 1]

        predictions[name] = p

        scores[name]['test'] = evaluate(labels, p)

        if name == 'CatBoost':
            model.save_model(str(out / 'credit.cbm'))
        else:
            joblib.dump(model, out / (name + '.joblib'), compress=3)

    if winner != 'CatBoost' and trees >= 60:
        raise RuntimeError('Проверить формат публикации нового победителя')
    
    model = fitted['CatBoost']

    p = model.predict_proba(z)[:, 1]

    audit = {
        key: evaluate(labels[mask], p[mask])
        for key, mask in zip(
            ['18–29', '30–44', '45–59', '60+'],
            [ages < 30, ages.between(30, 44), ages.between(45, 59), ages >= 60],
        )
    }

    errors = (
        z.assign(score=p, truth=labels)
        .groupby(
            [labels.rename('y'), pd.Series(p >= THRESHOLD, index=z.index, name='flag')]
        )
        .mean()
    )

    errors.to_csv(reports / 'errors.csv')

    cal = pd.DataFrame(dict(p=p, y=labels))

    cal.groupby(pd.qcut(p, 10, duplicates='drop'), observed=True).agg(
        {'p': ['mean', 'size'], 'y': 'mean'}
    ).to_csv(reports / 'calibration.csv')

    result = dict(
        winner=winner,
        scores=scores,
        audit=audit,
        thresholds={t: evaluate(labels, p, t) for t in [0.1, 0.15, 0.2]},
        importance=dict(zip(X.columns, model.feature_importances_)),
        train=len(a),
        train_rate=b.mean(),
        test_rate=labels.mean(),
    )

    (reports / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))

    meta = dict(
        python=sys.version.split()[0],
        sha256=hashlib.sha256((out / 'credit.cbm').read_bytes()).hexdigest(),
        features=list(X),
        threshold=THRESHOLD,
        rows=len(a),
    )

    (out / 'manifest.json').write_text(json.dumps(meta, indent=2))

    save_model_plots(
        labels, predictions, result['importance'], THRESHOLD, plots_dir or reports
    )

    return result


if __name__ == '__main__':
    with psycopg.connect(os.environ['DATABASE_URL']) as con:
        df = dataset(con, SNAP)

    run(df, Path('models'))