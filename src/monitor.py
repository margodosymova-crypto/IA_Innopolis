'''Оценка после созревания меток по выгрузке одного периода и версии.'''

import sys
import pandas as pd
from src.train import evaluate


def check(df):
    if df.y.nunique() != 2 or not set(df.y) <= {0, 1} or not df.p.between(0, 1).all():
        raise ValueError('Требуются оба класса и корректные вероятности')
    
    scores = evaluate(df.y, df.p)
    
    return scores, scores['auc'] < 0.75


if __name__ == '__main__':
    scores, alert = check(pd.read_csv(sys.argv[1]))

    print(scores)
    
    sys.exit(int(alert))