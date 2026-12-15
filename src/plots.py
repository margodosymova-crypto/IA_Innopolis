'''Графики исходной выборки до очистки и разделения на train/test.'''

from matplotlib.figure import Figure
import pandas as pd


def save_plots(frame, corr, out):
    # Рисуем без графического интерфейса, чтобы код работал в Docker.
    fig = Figure(figsize=(11, 9), layout='constrained')

    ax = fig.subplots()

    matrix = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)

    fig.colorbar(matrix, ax=ax, shrink=0.8)

    ticks = range(len(corr))

    ax.set_xticks(ticks, corr.columns, rotation=45, ha='right')
    ax.set_yticks(ticks, corr.index)
    ax.set_title('Корреляции Пирсона до очистки данных', fontsize=18, pad=18)

    for i in ticks:
        for j in ticks:
            value = corr.iloc[i, j]
            label = '—' if value != value else f'{value:.2f}'.replace('-0.00', '0.00')
            ax.text(
                j,
                i,
                label,
                ha='center',
                va='center',
                color='white' if abs(value) > 0.55 else '#122b46',
            )

    fig.savefig(out / 'correlation_matrix.png', dpi=160)

    # В знаменатель включаем только анкеты с известной меткой.
    counts = frame.y.value_counts().reindex([0, 1], fill_value=0)

    total = int(counts.sum())

    fig = Figure(figsize=(10, 4), layout='constrained')

    ax = fig.subplots()

    bars = ax.barh([1, 0], counts, height=0.48, color=['#126a76', '#bc521d'])

    ax.set_yticks([1, 0], ['0   Без просрочки 90+', '1   Просрочка 90+ дней'])
    ax.set_title('Распределение классов в исходной выборке', fontsize=16, pad=20)
    ax.set_xlim(0, max(1, total) * 1.28)
    ax.set_xlabel('Количество анкет')
    ax.spines[['top', 'right', 'left']].set_visible(False)

    labels = [
        f'{n:,}'.replace(',', ' ') + f'  ({n/max(total, 1):.2%})'.replace('.', ',')
        for n in counts
    ]

    ax.bar_label(bars, labels=labels, padding=6, fontsize=11)

    fig.savefig(out / 'class_distribution.png', dpi=160)

    # Построение графика распределения просрочек по возрасту
    save_age_plot(frame, out)




def age_counts(frame):
    # Сохраняем исходные границы групп, в том числе для проверки аномалий.
    labels = ['0–17', '18–29', '30–44', '45–59', '60–110']

    groups = pd.cut(
        frame.age, [0, 17, 29, 44, 59, 110], labels=labels, include_lowest=True
    )

    return pd.crosstab(groups, frame.y).reindex(
        index=labels, columns=[0, 1], fill_value=0
    )


def save_age_plot(frame, out):
    counts = age_counts(frame)
    # Малочисленную группу до 18 лет показываем отдельно под графиком.
    adults = counts.iloc[1:]
    total = adults.sum(axis=1)
    rates = adults[1].div(total.where(total > 0)) * 100

    fig = Figure(figsize=(11, 5))
    ax = fig.add_axes([0.11, 0.23, 0.48, 0.55])

    fig.text(
        0.035,
        0.89,
        'Доля просрочек на 90 дней и более по возрасту',
        fontsize=18,
        weight='bold',
        color='#122b46',
    )

    fig.text(
        0.035,
        0.82,
        'Исходные данные до очистки. Доля внутри каждой группы.',
        fontsize=11,
        color='#506578',
    )

    ax.barh(range(4), rates.fillna(0), height=0.52, color='#126a76')
    ax.set_yticks(range(4), adults.index, fontsize=12)
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(0, max(1, rates.fillna(0).max()) * 1.32)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks([])

    for x, label in [(1.18, 'Без просрочки 90+ дней'), (1.61, 'С просрочкой 90+ дней')]:
        ax.text(
            x,
            1.02,
            label,
            transform=ax.transAxes,
            ha='center',
            color='#506578',
            fontsize=11,
        )

    for i, rate in enumerate(rates):
        label = 'нет данных' if total.iloc[i] == 0 else f'{rate:.2f}%'.replace('.', ',')
        ax.annotate(
            label,
            (rates.fillna(0).iloc[i], i),
            xytext=(7, 0),
            textcoords='offset points',
            va='center',
            weight='bold',
            fontsize=12,
        )
        for k, x in enumerate([1.18, 1.61]):
            ax.text(
                x,
                i,
                f'{adults.iloc[i, k]:,}'.replace(',', ' '),
                transform=ax.get_yaxis_transform(),
                va='center',
                ha='center',
                fontsize=13,
            )

    fig.text(
        0.035,
        0.09,
        f'Группа 0–17 лет. Эта группа исключается при очистке.',
        fontsize=10,
        color='#506578',
    )
    
    fig.savefig(out / 'age_distribution.png', dpi=160)