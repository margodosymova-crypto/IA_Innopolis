'''Графики для оценки моделей. Работают в Docker без графической среды.'''

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import auc, confusion_matrix, roc_curve


def save_model_plots(labels, predictions, importance, threshold, out):
    out.mkdir(parents=True, exist_ok=True)

    # Используем тот же порог и то же правило сравнения, что и в API.
    matrix = confusion_matrix(
        labels, predictions['CatBoost'] >= threshold, labels=[0, 1]
    )

    fig = Figure(figsize=(9, 5.4), layout='constrained')
    ax = fig.subplots()
    ax.set_title(
        f'Матрица ошибок CatBoost (Порог {threshold:.0%})', fontsize=18, pad=20
    )

    ax.imshow([[1, 0], [0, 1]], cmap='RdBu', vmin=-0.5, vmax=1.6, aspect='auto')
    ax.set_xticks([0, 1], ['Обычная очередь', 'Ручная проверка'], fontsize=12)
    ax.set_yticks([0, 1], ['Без просрочки 90+ дней', 'Просрочка 90+ дней'], fontsize=11)
    ax.set_ylabel('Фактический исход', labelpad=15)
    ax.set_xlabel('Решение по заявке', labelpad=12)
    ax.tick_params(length=0, pad=9)
    ax.spines[:].set_visible(False)

    names = [
        ['TN - Верно исключены', 'FP - Ложные тревоги'],
        ['FN - Пропущены', 'TP - Выявлены'],
    ]

    for i, j in np.ndindex(2, 2):
        color = '#103955' if i == j else '#73270e'
        ax.text(
            j,
            i - 0.07,
            f'{matrix[i,j]:,}'.replace(',', ' '),
            ha='center',
            va='center',
            color=color,
            fontsize=25,
            weight='bold',
        )
        ax.text(j, i + 0.14, names[i][j], ha='center', color=color, fontsize=12)

    fig.savefig(out / 'confusion_matrix.png', dpi=160)

    # Все кривые строятся по вероятностям на одной тестовой выборке.
    fig = Figure(figsize=(10, 6), layout='constrained')
    ax = fig.subplots()

    styles = {
        'LR': ('Регрессия', '#8d5496', '--'),
        'Tree': ('Дерево решений', '#bb5918', ':'),
        'RF': ('Случайный лес', '#1a4977', '-.'),
        'CatBoost': ('CatBoost', '#008776', '-'),
    }

    for key in ['CatBoost', 'RF', 'Tree', 'LR']:
        name, color, style = styles[key]
        x, y, _ = roc_curve(labels, predictions[key])
        score = f'{auc(x,y):.4f}'.replace('.', ',')
        ax.plot(x, y, style, color=color, lw=2, label=f'{name}   {score}')

    ax.plot([0, 1], [0, 1], '--', color='#9ba9b4', label='Случайный прогноз   0,5000')

    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.015),
        xlabel='Доля ложных тревог (FPR)',
        ylabel='Полнота (TPR)',
    )

    ax.set_title('ROC-кривые на тестовой выборке', fontsize=18, pad=15)
    ax.legend(title='Модель и ROC-AUC', loc='lower right', frameon=False, fontsize=11)
    ax.grid(alpha=0.18)
    ax.spines[['top', 'right']].set_visible(False)

    fig.savefig(out / 'roc_curves.png', dpi=160)

    # Глобальная важность описывает модель в целом, без направления влияния.
    names = {
        'util': 'Использование лимита',
        'late_total': 'Всего просрочек',
        'd30': 'Просрочки 30–59 дней',
        'd60': 'Просрочки 60–89 дней',
        'd90': 'Просрочки 90+ дней',
        'debt': 'Долговая нагрузка',
        'income': 'Месячный доход',
        'estate': 'Кредиты на недвижимость',
        'lines': 'Открытые кредитные линии',
        'deps': 'Иждивенцы',
        'unsecured': 'Линии за вычетом недвижимости',
        'missing_income': 'Доход не указан',
    }

    order = sorted(importance, key=importance.get)

    fig = Figure(figsize=(11, 6.6), layout='constrained')
    ax = fig.subplots()

    bars = ax.barh(
        [names.get(k, k) for k in order],
        [importance[k] for k in order],
        height=0.65,
        color='#126a76',
    )

    ax.bar_label(
        bars,
        labels=[f'{importance[k]:.2f}%'.replace('.', ',') for k in order],
        padding=6,
    )

    ax.set_xlim(0, max(1, max(importance.values())) * 1.17)
    ax.set_title('Важность признаков CatBoost', fontsize=18, pad=14)
    ax.set_xlabel('Относительная важность (PredictionValuesChange), %')
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0, pad=8)

    fig.savefig(out / 'feature_importance.png', dpi=160)