'''Сохраняем итоговую сводку pytest в каталоге проекта.'''

from pathlib import Path

from coverage import Coverage
from coverage.exceptions import NoDataError


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    # Отчёт общий для всех тестовых модулей.
    path = Path(__file__).resolve().parents[1] / 'docs' / 'checks' / 'tests.txt'
    path.parent.mkdir(exist_ok=True)
    stats = terminalreporter.stats

    with path.open('w', encoding='utf-8') as report:
        print(f'Код завершения pytest: {int(exitstatus)}', file=report)
        for status in ('passed', 'failed', 'error', 'skipped', 'xfailed', 'xpassed'):
            items = stats.get(status, [])
            print(f'{status}: {len(items)}', file=report)
            if status in ('failed', 'error'):
                for item in items:
                    print(item.nodeid, item.longrepr, sep='\n', file=report)

        # Читаем данные покрытия, собранные pytest-cov при текущем запуске.
        if config.getoption('cov_source', default=None) and not config.getoption('no_cov', default=False):
            cov = Coverage()
            cov.load()
            try:
                print('\nПокрытие кода', file=report)
                cov.report(file=report, precision=2)
            except NoDataError:
                print('Нет данных о покрытии.', file=report)