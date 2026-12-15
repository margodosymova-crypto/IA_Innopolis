import json, math, shutil
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from api.main import app, load_model, Application

client = TestClient(app)
sample = json.loads(Path('data/samples/request.json').read_text())


@pytest.mark.parametrize(
    'changes', [{}, dict(d90=8, d30=9, util=2), dict(deps=None, income=None)]
)
def test_score(changes):
    response = client.post('/predict', json=sample | changes)

    assert response.status_code == 200, response.text

    data = response.json()

    p = data['probability']

    assert math.log(p / (1 - p)) == pytest.approx(
        data['base_log_odds'] + sum(data['contributions'].values()), abs=1e-6
    )

    assert data['manual_review'] == (p >= 0.15)

    assert client.get("/health").json()["status"] == "ok"
    
    assert 'credit_seconds_count' in client.get('/metrics').text


@pytest.mark.parametrize(
    'changes',
    [dict(age=22), dict(d30=-1), dict(util='1'), dict(income=-2), dict(lines=1.5)],
)
def test_invalid(changes):
    assert client.post('/predict', json=sample | changes).status_code == 422


def test_integrity(tmp_path):
    shutil.copy('models/manifest.json', tmp_path)

    (tmp_path / 'credit.cbm').write_bytes(b'bad')

    with pytest.raises(ValueError):
        load_model(tmp_path)