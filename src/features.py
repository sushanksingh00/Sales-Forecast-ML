import numpy as np
import pandas as pd

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expects columns: Date, Revenue (daily aggregated) OR Year, Month, Day then aggregates.
    Returns a DataFrame with engineered features for modeling.
    """
    out = df.copy()
    if {'Year','Month','Day'}.issubset(out.columns) and 'Date' not in out.columns:
        out['Date'] = pd.to_datetime(out[['Year','Month','Day']])
    if 'Revenue' not in out.columns and 'Amount' in out.columns:
        out = out.rename(columns={'Amount':'Revenue'})
    # aggregate daily if multiple rows per date
    out = out.groupby('Date')['Revenue'].sum().reset_index()

    out['dayofweek'] = out['Date'].dt.dayofweek
    out['month'] = out['Date'].dt.month
    out['is_weekend'] = out['dayofweek'].isin([5,6]).astype(int)

    # cyclic encodings
    out['dow_sin'] = np.sin(2*np.pi * out['dayofweek'] / 7.0)
    out['dow_cos'] = np.cos(2*np.pi * out['dayofweek'] / 7.0)
    out['mon_sin'] = np.sin(2*np.pi * out['month'] / 12.0)
    out['mon_cos'] = np.cos(2*np.pi * out['month'] / 12.0)

    # lag features and rolling stats
    out['rev_lag_1'] = out['Revenue'].shift(1)
    out['rev_lag_7'] = out['Revenue'].shift(7)
    out['roll_mean_7'] = out['Revenue'].shift(1).rolling(7).mean()
    out['roll_std_7']  = out['Revenue'].shift(1).rolling(7).std()

    out = out.dropna().reset_index(drop=True)
    return out

FEATURE_COLUMNS = [
    'dow_sin','dow_cos','mon_sin','mon_cos','is_weekend',
    'rev_lag_1','rev_lag_7','roll_mean_7','roll_std_7'
]