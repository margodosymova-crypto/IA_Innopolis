'''Проверка допуска к пилоту. Отрицательный результат блокирует выпуск.'''
import json
from pathlib import Path


def gate(audit, tolerance=0.05):
    # Сравниваем крайние группы, не задавая привилегированную категорию.
    if len(audit) < 2:
        raise ValueError('Недостаточно возрастных групп')
    
    gaps = {}

    for key in ['fpr', 'recall']:
        values = [group[key] for group in audit.values()]
        gaps[key] = max(values) - min(values)
        
    return dict(gaps=gaps, tolerance=tolerance, passed=max(gaps.values()) <= tolerance)


if __name__ == '__main__':
    audit = json.loads(Path('docs/training/results.json').read_text())['audit']
    result = gate(audit)

    # Сохраняем результат проверки справедливости модели
    Path('docs/checks').mkdir(exist_ok=True)
    report = json.dumps(result, indent=2)

    Path('docs/checks/fairness.json').write_text(report + '\n', encoding='utf-8')

    print(report)
    
    raise SystemExit(0 if result['passed'] else 2)