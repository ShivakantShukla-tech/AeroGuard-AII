from getpass import getpass
import pandas as pd
import numpy as np
import joblib
import shap
from google import genai

model = joblib.load('engine_model.pkl')
useful_sensors = joblib.load('useful_sensors.pkl')

sensor_descriptions = {
    's_2': 'LPC Outlet Temperature (कम दबाव कंप्रेसर तापमान)',
    's_3': 'HPC Outlet Temperature (उच्च दबाव कंप्रेसर तापमान)',
    's_4': 'LPT Outlet Temperature (टर्बाइन एग्जॉस्ट तापमान)',
    's_7': 'HPC Outlet Pressure (कंप्रेसर दबाव)',
    's_8': 'Physical Fan Speed (पंखे की गति)',
    's_9': 'Physical Core Speed (कोर इंजन की गति)',
    's_11': 'HPC Static Pressure (इंजन के अंदर का स्थिर दबाव)',
    's_12': 'Fuel Flow Ratio (ईंधन प्रवाह अनुपात)',
    's_13': 'Corrected Fan Speed (संतुलित फैन गति)',
    's_14': 'Corrected Core Speed (संतुलित कोर गति)',
    's_15': 'Bypass Ratio (हवा का बाईपास अनुपात)',
    's_17': 'Bleed Enthalpy (इंजन हीट एनर्जी)',
    's_20': 'HPT Coolant Bleed (हाई-प्रेशर टर्बाइन कूलिंग)',
    's_21': 'LPT Coolant Bleed (लो-प्रेशर टर्बाइन कूलिंग)'
}

index_names = ['unit_nr', 'time_cycles']
setting_names = ['setting_1', 'setting_2', 'setting_3']
sensor_names = ['s_{}'.format(i) for i in range(1, 22)]
col_names = index_names + setting_names + sensor_names

test_df = pd.read_csv('test_FD001.txt', sep=r'\s+', header=None, names=col_names)

# किसी एक इंजन (जैसे Engine #34, जो काफी खराब स्थिति में है) का आखिरी डेटा लें
engine_id = 34
engine_data = test_df[test_df['unit_nr'] == engine_id].iloc[[-1]][useful_sensors]

# --- 1. ML Prediction (RUL) ---
predicted_rul = model.predict(engine_data)[0]
print(f"\n✈️ Engine #{engine_id} विश्लेषण रिपोर्ट:")
print(f"⏳ बची हुई अनुमानित उम्र (RUL): {predicted_rul:.1f} उड़ानें (Cycles)")

# --- 2. XAI (SHAP से खराबी का असली कारण निकालना) ---
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(engine_data)[0]

# जिन सेंसर्स की वजह से RUL सबसे ज़्यादा कम हो रहा है (Negative SHAP values)
sensor_impacts = list(zip(useful_sensors, shap_values))
sensor_impacts.sort(key=lambda x: x[1])  # सबसे ज़्यादा निगेटिव पहले

top_3_culprits = sensor_impacts[:3]
print("\n🔍 XAI (SHAP) द्वारा पकड़े गए टॉप-3 समस्या वाले सेंसर्स:")
culprit_text = ""
for sensor, impact in top_3_culprits:
    desc = sensor_descriptions.get(sensor, sensor)
    print(f"   - {sensor} ({desc}) | प्रभाव स्कोर: {impact:.2f}")
    culprit_text += f"{sensor} ({desc}), "

# --- 3. GenAI Copilot (Gemini से मरम्मत की सलाह लेना) ---
print("\n🤖 GenAI Maintenance Copilot की सलाह तैयार हो रही है...\n")

try:
    api_key = getpass("Gemini API key (input hidden): ").strip()
    if not api_key:
        raise RuntimeError("No API key entered.")
    client = genai.Client(api_key=api_key)
    
    prompt = f"You are a senior aircraft maintenance engineer. Engine #{engine_id} has a Remaining Useful Life (RUL) of only {predicted_rul:.1f} cycles. Explainable AI (SHAP) shows top anomalies in these 3 sensors: {culprit_text}. Provide a concise 3-bullet maintenance checklist in simple Hinglish: 1) Which engine component is likely failing? 2) What should ground staff inspect on next landing? 3) Is it safe to fly right now?"
    
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    print(response.text)
except Exception as e:
    print("GenAI Error:", e)