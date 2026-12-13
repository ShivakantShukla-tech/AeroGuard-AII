import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score
import joblib

index_names = ['unit_nr', 'time_cycles']
setting_names = ['setting_1', 'setting_2', 'setting_3']
sensor_names = ['s_{}'.format(i) for i in range(1, 22)]
col_names = index_names + setting_names + sensor_names

train_df = pd.read_csv('train_FD001.txt', sep=r'\s+', header=None, names=col_names)
print("डेटा सफलतापूर्वक लोड हो गया! कुल पंक्तियाँ:", train_df.shape[0])

max_cycle = train_df.groupby('unit_nr')['time_cycles'].max().reset_index()
max_cycle.columns = ['unit_nr', 'max_cycle']

train_df = train_df.merge(max_cycle, on='unit_nr', how='left')
train_df['RUL'] = train_df['max_cycle'] - train_df['time_cycles']
train_df['RUL'] = train_df['RUL'].clip(upper=125)
train_df.drop('max_cycle', axis=1, inplace=True)

useful_sensors = ['s_2', 's_3', 's_4', 's_7', 's_8', 's_9', 's_11', 
                  's_12', 's_13', 's_14', 's_15', 's_17', 's_20', 's_21']

X_train = train_df[useful_sensors]
y_train = train_df['RUL']

print("XGBoost मॉडल ट्रेन हो रहा है...")
model = xgb.XGBRegressor(
    n_estimators=150,
    learning_rate=0.05,
    max_depth=5,
    random_state=42
)
model.fit(X_train, y_train)

predictions = model.predict(X_train)
rmse = np.sqrt(mean_squared_error(y_train, predictions))
r2 = r2_score(y_train, predictions)

print(f"ट्रेनिंग पूरी हुई! RMSE Error: {rmse:.2f} cycles | Accuracy (R2 Score): {r2*100:.2f}%")

joblib.dump(model, 'engine_model.pkl')
joblib.dump(useful_sensors, 'useful_sensors.pkl')
print("मॉडल 'engine_model.pkl' नाम से सेव हो गया है!")