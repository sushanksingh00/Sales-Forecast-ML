import joblib
import pandas as pd
from pathlib import Path
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from features import add_time_features, FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
DATA_PROCESSED = ROOT / 'data' / 'processed' / 'cleaned_sales.csv'
MODEL_PATH = ROOT / 'models' / 'linear_regression.pkl'


def evaluate_model():
    pipe = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PROCESSED)
    if {'Year','Month','Day'}.issubset(df.columns) and 'Date' not in df.columns:
        df['Date'] = pd.to_datetime(df[['Year','Month','Day']])

    feats = add_time_features(df)
    X = feats[FEATURE_COLUMNS]
    y = feats['Revenue']

    split_idx = int(len(feats) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    y_pred = pipe.predict(X_test)
    print('R2:', r2_score(y_test, y_pred))
    print('MAE:', mean_absolute_error(y_test, y_pred))
    print('RMSE:', mean_squared_error(y_test, y_pred, squared=False))

if __name__ == '__main__':
    evaluate_model()
