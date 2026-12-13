import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import mean_squared_error

model = joblib.load('engine_model.pkl')
features = joblib.load('useful_sensors.pkl')

index_names = ['unit_nr', 'time_cycles']
setting_names = ['setting_1', 'setting_2', 'setting_3']
sensor_names = ['s_{}'.format(i) for i in range(1, 22)]
col_names = index_names + setting_names + sensor_names

datasets = ['FD001', 'FD002', 'FD003', 'FD004']

print("📊 चारों डेटासेट पर मॉडल की टेस्टिंग रिपोर्ट:\n" + "="*55)

for ds in datasets:
    test_df = pd.read_csv(f'test_{ds}.txt', sep=r'\s+', header=None, names=col_names)
    true_rul_df = pd.read_csv(f'RUL_{ds}.txt', header=None, names=['True_RUL'])
    
    # हर इंजन का आखिरी डेटा (जहाँ से आगे की उम्र प्रेडिक्ट करनी है)
    last_cycle_df = test_df.groupby('unit_nr').last().reset_index()
    
    X_test = last_cycle_df[features]
    preds = np.clip(model.predict(X_test), 0, 125)
    true_rul = np.clip(true_rul_df['True_RUL'].values, 0, 125)
    
    rmse = np.sqrt(mean_squared_error(true_rul, preds))
    
    # परिणामों की तालिका बनाएं
    res_df = pd.DataFrame({
        'Engine_ID': last_cycle_df['unit_nr'],
        'Asli_RUL': true_rul,
        'AI_Predicted_RUL': np.round(preds, 1)
    })
    
    # सबसे खराब (Critical) और सबसे सही (Healthy) इंजन ढूंढें
    worst_engines = res_df[res_df['AI_Predicted_RUL'] < 20]['Engine_ID'].tolist()[:4]
    healthy_engines = res_df[res_df['AI_Predicted_RUL'] > 100]['Engine_ID'].tolist()[:4]
    
    print(f"✈️ Dataset {ds}:")
    print(f"   ✅ RMSE Error (औसत अंतर): {rmse:.2f} उड़ानें")
    print(f"   🚨 खराब इंजन (RUL < 20): Engine IDs {worst_engines}")
    print(f"   🟢 सही इंजन (RUL > 100): Engine IDs {healthy_engines}")
    print("-" * 55)