import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score
import joblib

index_names = ['unit_nr', 'time_cycles']
setting_names = ['setting_1', 'setting_2', 'setting_3']
sensor_names = ['s_{}'.format(i) for i in range(1, 22)]
col_names = index_names + setting_names + sensor_names

# चारों डेटासेट को एक साथ लोड और मर्ज करने का फंक्शन
datasets = ['FD001', 'FD002', 'FD003', 'FD004']
all_train = []

for ds in datasets:
    df = pd.read_csv(f'train_{ds}.txt', sep=r'\s+', header=None, names=col_names)
    df['dataset'] = ds
    
    # हर डेटासेट के लिए अलग से RUL निकालें
    max_cycle = df.groupby('unit_nr')['time_cycles'].max().reset_index()
    max_cycle.columns = ['unit_nr', 'max_cycle']
    df = df.merge(max_cycle, on='unit_nr', how='left')
    df['RUL'] = (df['max_cycle'] - df['time_cycles']).clip(upper=125)
    df.drop('max_cycle', axis=1, inplace=True)
    all_train.append(df)

master_train_df = pd.concat(all_train, ignore_index=True)
print("चारों डेटासेट मर्ज हो गए! कुल डेटा पंक्तियाँ:", master_train_df.shape[0])

# अब Settings + Useful Sensors दोनों का उपयोग करेंगे (ताकि ऊँचाई/मौसम का असर समझ आए)
features = setting_names + ['s_2', 's_3', 's_4', 's_7', 's_8', 's_9', 's_11', 
                            's_12', 's_13', 's_14', 's_15', 's_17', 's_20', 's_21']

X_train = master_train_df[features]
y_train = master_train_df['RUL']

print("Master XGBoost मॉडल ट्रेन हो रहा है (इसमें 15-20 सेकंड लग सकते हैं)...")
model = xgb.XGBRegressor(
    n_estimators=250,
    learning_rate=0.05,
    max_depth=6,
    random_state=42
)
model.fit(X_train, y_train)

preds = model.predict(X_train)
rmse = np.sqrt(mean_squared_error(y_train, preds))
r2 = r2_score(y_train, preds)
print(f"ट्रेनिंग पूरी! RMSE: {rmse:.2f} cycles | Accuracy (R2): {r2*100:.2f}%")

# पुराना मॉडल और फीचर्स अपडेट करें
joblib.dump(model, 'engine_model.pkl')
joblib.dump(features, 'useful_sensors.pkl')
print("नया Master Model सेव हो गया है!")
