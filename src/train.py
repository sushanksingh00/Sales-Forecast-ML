import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from features import add_time_features, FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
DATA_PROCESSED = ROOT / 'data' / 'processed' / 'cleaned_sales.csv'
MODELS_DIR = ROOT / 'models'
VIS_DIR = ROOT / 'visuals'
MODEL_PATH = MODELS_DIR / 'linear_regression.pkl'


def train_and_evaluate():
    df = pd.read_csv(DATA_PROCESSED)
    if {'Year','Month','Day'}.issubset(df.columns) and 'Date' not in df.columns:
        df['Date'] = pd.to_datetime(df[['Year','Month','Day']])
    df = df.rename(columns={'Revenue':'Revenue'})

    feats = add_time_features(df)
    X = feats[FEATURE_COLUMNS]
    y = feats['Revenue']

    # time-aware split
    split_idx = int(len(feats) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', Ridge(alpha=10.0))
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred, squared=False)

    print(f"R2: {r2:.4f}\nMAE: {mae:.2f}\nRMSE: {rmse:.2f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

    VIS_DIR.mkdir(parents=True, exist_ok=True)

    # Revenue trend
    plt.figure(figsize=(10,4))
    plt.plot(feats['Date'], feats['Revenue'])
    plt.title('Revenue Trend Over Time')
    plt.xlabel('Date')
    plt.ylabel('Revenue')
    plt.tight_layout()
    plt.savefig(VIS_DIR / 'revenue_trend.png')
    plt.close()

    # Weekday sales
    weekday_avg = feats.groupby('dayofweek')['Revenue'].mean()
    day_map = {0:'Mon',1:'Tue',2:'Wed',3:'Thu',4:'Fri',5:'Sat',6:'Sun'}
    weekday_avg.index = weekday_avg.index.map(day_map)
    plt.figure(figsize=(6,4))
    plt.bar(weekday_avg.index, weekday_avg.values)
    plt.title('Average Revenue by Weekday')
    plt.xlabel('Day')
    plt.ylabel('Avg Revenue')
    plt.tight_layout()
    plt.savefig(VIS_DIR / 'weekday_sales.png')
    plt.close()

    # Predictions vs Actual
    plt.figure(figsize=(10,4))
    plt.plot(y_test.values, label='Actual')
    plt.plot(y_pred, label='Predicted')
    plt.legend()
    plt.title('Predictions vs Actual')
    plt.tight_layout()
    plt.savefig(VIS_DIR / 'predictions_vs_actual.png')
    plt.close()

if __name__ == '__main__':
    train_and_evaluate()
