'''Замер последовательных запросов к работающему HTTP-сервису.'''

import json, time, os
from pathlib import Path
import httpx, numpy as np

def measure(url, n=500):
    data = json.loads(Path('data/samples/request.json').read_text())

    times = []

    with httpx.Client(base_url=url, trust_env=False) as client:
        for i in range(n + 20):
            start = time.perf_counter()

            result = client.post(
                '/predict', json=data | dict(util=i % 150 / 100, d30=i % 4)
            )

            result.raise_for_status()

            if i >= 20:
                times.append((time.perf_counter() - start) * 1000)

    return dict(
        n=n,
        p50=np.median(times),
        p95=np.percentile(times, 95),
        p99=np.percentile(times, 99),
        maximum=max(times),
    )


if __name__ == '__main__':
    # Выполняем замеры производительности API
    result = measure(os.getenv('API_URL', 'http://127.0.0.1:8088'))

    # Сохраняем результаты измерений
    Path('docs/checks').mkdir(exist_ok=True)
    report = json.dumps(result, indent=2)
    
    Path('docs/checks/latency.json').write_text(report + '\n', encoding='utf-8')

    # Выводим результаты в консоль
    print(report)