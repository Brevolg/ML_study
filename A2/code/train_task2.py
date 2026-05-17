import sys
from pathlib import Path

from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import pandas as pd
from sklearn.pipeline import Pipeline

path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(path))

from submission_helper import save_task2_model

def make_pipeline():
    return Pipeline(
        steps=[
            ('kbest', SelectKBest(score_func=f_classif, k=10)),
            ('scaler', StandardScaler()),
            ('logreg', LogisticRegression(C=10.0, solver='liblinear', max_iter=2000, random_state=33))
        ]
    )

def main():
    df = pd.read_csv(path / 'task2_train.csv')
    feature_clms = [c for c in df.columns if c != 'y']
    x_train = df[feature_clms].values
    y_train = df['y'].values

    pipeline = make_pipeline()
    pipeline.fit(x_train, y_train)

    print(pipeline.named_steps['kbest'].get_support(indices=True))

    save_task2_model(pipeline, str(path / 'task2_model.pkl'))

if __name__ == '__main__':
    main()