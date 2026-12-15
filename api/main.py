'''Локальный сервис оценки заявки. Персональные данные не журналируются.'''

from pathlib import Path
from typing import Annotated
from time import perf_counter
import hashlib, json
from catboost import CatBoostClassifier, Pool
from fastapi import FastAPI, Response
from pydantic import BaseModel, ConfigDict, Field
from prometheus_client import Histogram, Counter, generate_latest, CONTENT_TYPE_LATEST

Number = Annotated[float, Field(ge=0, le=1e10)]
Count = Annotated[int, Field(ge=0, le=100000)]


class Application(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)
    util: Number
    d30: Count
    debt: Number
    income: Number | None
    lines: Count
    d90: Count
    estate: Count
    d60: Count
    deps: Count | None

    def vector(self):
        # Те же ограничения, что в cleaned.refresh. Ноль отличается от пропуска.
        vals = self.model_dump()
        caps = [3, 10, 10, 50000, 50, 10, 10, 10, 10]

        row = {
            k: min(v, cap) if v is not None else -1
            for (k, v), cap in zip(vals.items(), caps)
        }

        row.update(
            missing_income=int(self.income is None),
            late_total=row['d30'] + row['d60'] + row['d90'],
            unsecured=max(row['lines'] - row['estate'], 0),
        )

        return row


def load_model(folder):
    meta = json.loads((folder / 'manifest.json').read_text())

    file = folder / 'credit.cbm'

    if hashlib.sha256(file.read_bytes()).hexdigest() != meta['sha256']:
        raise ValueError('Нарушена целостность модели')
    
    model = CatBoostClassifier().load_model(str(file))

    if (model.feature_names_ != meta['features'] or list(Application.model_fields) != meta['features'][:9]):
        raise ValueError('Не совпадает схема признаков')
    
    return model, meta


model, meta = load_model(Path('models'))

app = FastAPI(title='Скоринг кредитоспособности (Credit Scoring)', version='1.0')

latency = Histogram(
    'credit_seconds',
    'Время оценки с объяснением',
    buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 1],
)

risk = Histogram(
    'credit_risk',
    'Распределение риска',
    buckets=[0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1],
)

reviews = Counter('credit_review', 'Направлено на проверку')


@app.get('/health')
def health():
    return dict(status='ok')


@app.get('/metrics')
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post('/predict')
@latency.time()
def predict(request: Application):
    row = request.vector()

    data = Pool(
        [[row[k] for k in meta['features']]],
        feature_names=meta['features'],
        thread_count=1,
    )

    p = float(model.predict_proba(data, thread_count=1)[0, 1])

    # Сумма вкладов и базового значения равна логарифму шансов.
    shap = model.get_feature_importance(data, type='ShapValues', thread_count=1)[0]

    flag = p >= meta['threshold']

    risk.observe(p)

    if flag:
        reviews.inc()
        
    return dict(
        probability=p,
        manual_review=flag,
        threshold=meta['threshold'],
        base_log_odds=float(shap[-1]),
        contributions=dict(zip(meta['features'], shap[:-1].tolist())),
    )
