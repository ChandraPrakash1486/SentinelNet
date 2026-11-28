"""AI-Powered Network Intrusion Detection System (NIDS)

Transparency Note: Portions of this codebase were generated with AI assistance
and manually reviewed, adapted, and validated by the author.
License: MIT
"""


from datetime import datetime
import os
import joblib
import numpy as np
import pandas as pd
import requests
import shap
import streamlit as st

# --- Page Config ---
st.set_page_config(
    page_title="AI-Powered NIDS", page_icon="🛡️", layout="wide"
)

LOG_FILE = "traffic_logs.csv"
SAMPLE_FILE = "test_samples.csv"

# --- Sidebar: Model & Alert Configuration ---
st.sidebar.header("⚙️ System Configuration")

use_saved_model = st.sidebar.checkbox("Use Saved Model (.joblib)", value=True)
model_choice = st.sidebar.selectbox(
    "Active XGBoost Model",
    options=[
        f
        for f in ["xgb_model.joblib", "final_xgboost_hardmode.joblib"]
        if os.path.exists(f)
    ]
    or ["xgb_model.joblib"],
)
slack_webhook_url = st.sidebar.text_input(
    "Slack Webhook URL",
    value=os.getenv("SLACK_WEBHOOK_URL", ""),
    type="password",
    placeholder="https://hooks.slack.com/services/...",
)
alert_threshold = st.sidebar.slider("Anomaly Alert Threshold", 0.50, 0.99, 0.80)


# --- Load Artifacts & SHAP Explainer ---
@st.cache_resource
def load_artifacts(selected_xgb_file):
  scaler = joblib.load("scaler.joblib")
  top_features = joblib.load("top_features.joblib")
  model_features = (
      joblib.load("model_features.joblib")
      if os.path.exists("model_features.joblib")
      else list(getattr(scaler, "feature_names_in_", top_features))
  )
  xgb_model = joblib.load(selected_xgb_file)
  iso_model = (
      joblib.load("iso_model.joblib")
      if os.path.exists("iso_model.joblib")
      else None
  )
  explainer = shap.TreeExplainer(xgb_model)
  return scaler, top_features, model_features, xgb_model, iso_model, explainer


def get_shap_explanation(explainer, input_array, feature_names, raw_row_dict):
  """Computes per-feature SHAP contributions for a single flow."""
  shap_vals = explainer.shap_values(input_array)
  if isinstance(shap_vals, list):
    vals = np.array(shap_vals[-1])[0]
  elif shap_vals.ndim == 3:
    vals = shap_vals[0, :, -1]
  else:
    vals = shap_vals[0]

  df_shap = pd.DataFrame({
      "Feature": feature_names,
      "Raw Value": [raw_row_dict.get(f, 0.0) for f in feature_names],
      "SHAP Impact": vals,
      "Abs Impact": np.abs(vals),
  }).sort_values(by="Abs Impact", ascending=False)

  return df_shap


def log_transaction(
    input_dict, prediction, confidence, iso_flag, top_drivers_str
):
  row = {
      "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
      "prediction": "ANOMALY" if prediction == 1 else "NORMAL",
      "xgb_confidence": round(float(confidence), 4),
      "iso_anomaly": iso_flag,
      "top_shap_drivers": top_drivers_str,
      **input_dict,
  }
  df_log = pd.DataFrame([row])

  # Archive existing CSV if column count/names changed (e.g., 24 -> 25 columns)
  if os.path.exists(LOG_FILE):
    try:
      existing_cols = pd.read_csv(LOG_FILE, nrows=0).columns.tolist()
      if existing_cols != df_log.columns.tolist():
        backup_name = (
            f"traffic_logs_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )
        os.rename(LOG_FILE, backup_name)
    except Exception:
      pass

  file_exists = os.path.exists(LOG_FILE)
  df_log.to_csv(LOG_FILE, mode="a", header=not file_exists, index=False)


def send_slack_alert(webhook_url, confidence, iso_flag, top_shap_df):
  if not webhook_url:
    return False, "No Slack Webhook URL configured."

  drivers_lines = []
  for _, r in top_shap_df.head(3).iterrows():
    direction = "↑ threat" if r["SHAP Impact"] > 0 else "↓ benign"
    drivers_lines.append(
        f"• *{r['Feature']}*: `{r['Raw Value']:.4f}` "
        f"(SHAP: `{r['SHAP Impact']:+.3f}` {direction})"
    )
  drivers_text = "\n".join(drivers_lines)

  payload = {
      "text": (
          "🚨 *NIDS Security Alert: Malicious Network Flow Detected!*\n"
          f"*Timestamp:* {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
          f"*XGBoost Threat Confidence:* {confidence:.2%}\n"
          f"*Isolation Forest Baseline:* {iso_flag}\n"
          f"*Top Root-Cause Drivers (SHAP XAI):*\n{drivers_text}"
      )
  }
  try:
    resp = requests.post(webhook_url, json=payload, timeout=5)
    if resp.status_code == 200:
      return True, "Slack alert sent with SHAP explanation."
    return False, f"Slack returned status {resp.status_code}: {resp.text}"
  except Exception as e:
    return False, f"Slack request failed: {e}"


# --- Main UI ---
st.title("🛡️ AI-Powered Network Intrusion Detection System (NIDS)")
st.markdown(
    "Real-time network flow classification with **SHAP Explainable AI (XAI)** and **Slack Alerting**."
)

if not use_saved_model:
  st.warning(
      "Enable **'Use Saved Model (.joblib)'** in the sidebar to load the pre-trained artifacts into memory."
  )
  st.stop()

try:
  scaler, top_features, model_features, xgb_model, iso_model, explainer = (
      load_artifacts(model_choice)
  )
  st.sidebar.success(
      f"Loaded `{model_choice}` ({getattr(xgb_model, 'n_features_in_', len(model_features))} features) + SHAP."
  )
except Exception as e:
  st.error(
      f"Could not load artifacts or initialize SHAP. Ensure `.joblib` files are present and `shap` is installed. Details: {e}"
  )
  st.stop()

# --- Optional Quick-Fill from test_samples.csv ---
all_default_values = {feat: 0.0 for feat in model_features}

if os.path.exists(SAMPLE_FILE):
  samples_df = pd.read_csv(SAMPLE_FILE)
  st.subheader("🧪 Quick Load from `test_samples.csv`")
  col_sel, col_info = st.columns([2, 3])
  with col_sel:
    row_idx = st.selectbox(
        "Select a sample row (Rows 0–9 = Normal, Rows 10–19 = Attack):",
        options=range(len(samples_df)),
        format_func=lambda i: (
            f"Row {i} ({'Likely Normal' if i < 10 else 'Likely Attack'})"
        ),
    )
  for feat in model_features:
    if feat in samples_df.columns:
      all_default_values[feat] = float(samples_df.loc[row_idx, feat])

# --- 20-Feature Input Form ---
st.subheader(
    f"📊 Key Network Flow Feature Inputs ({len(top_features)} RFE Features)"
)
with st.form("nids_inference_form"):
  cols = st.columns(4)
  ui_inputs = {}
  for idx, feat in enumerate(top_features):
    with cols[idx % 4]:
      ui_inputs[feat] = st.number_input(
          label=feat, value=all_default_values.get(feat, 0.0), format="%.6f"
      )
  submitted = st.form_submit_button(
      "🔍 Analyze Network Flow", use_container_width=True
  )

# --- Prediction, SHAP XAI, Logging & Alerting ---
if submitted:
  full_feature_row = {**all_default_values, **ui_inputs}

  # 1. Scale features expected by scaler.joblib
  s_cols = list(getattr(scaler, "feature_names_in_", top_features))
  if len(s_cols) != getattr(scaler, "n_features_in_", len(s_cols)):
    s_cols = (
        top_features
        if getattr(scaler, "n_features_in_", 20) == len(top_features)
        else model_features
    )

  s_df = pd.DataFrame([{col: full_feature_row.get(col, 0.0) for col in s_cols}])[
      s_cols
  ]
  scaled_values = scaler.transform(s_df)
  scaled_map = dict(zip(s_cols, scaled_values[0]))

  # 2. Assemble feature vector expected by XGBoost (47 or 20)
  xgb_expected = getattr(xgb_model, "n_features_in_", len(model_features))
  x_cols = (
      model_features if xgb_expected == len(model_features) else top_features
  )
  xgb_input = pd.DataFrame(
      [{col: scaled_map.get(col, full_feature_row.get(col, 0.0)) for col in x_cols}]
  )[x_cols].values

  xgb_proba = xgb_model.predict_proba(xgb_input)[0][1]
  prediction = 1 if xgb_proba >= alert_threshold else 0

  # 3. Compute SHAP Feature Attribution
  shap_df = get_shap_explanation(explainer, xgb_input, x_cols, full_feature_row)
  top_drivers_summary = "; ".join(
      [
          f"{r['Feature']} ({r['SHAP Impact']:+.3f})"
          for _, r in shap_df.head(3).iterrows()
      ]
  )

  # 4. Assemble feature vector expected by Isolation Forest (47 or 20)
  if iso_model is not None:
    iso_expected = getattr(iso_model, "n_features_in_", len(model_features))
    i_cols = (
        model_features if iso_expected == len(model_features) else top_features
    )
    iso_input = pd.DataFrame(
        [{col: scaled_map.get(col, full_feature_row.get(col, 0.0)) for col in i_cols}]
    )[i_cols].values
    iso_pred = iso_model.predict(iso_input)[0]
    iso_flag = "Anomaly (-1)" if iso_pred == -1 else "Normal (1)"
  else:
    iso_flag = "Not Loaded"

  # 5. Log transaction with top SHAP drivers
  log_transaction(
      ui_inputs, prediction, xgb_proba, iso_flag, top_drivers_summary
  )

  st.divider()
  res_col1, res_col2, res_col3 = st.columns(3)
  res_col1.metric(
      "Classification", "🚨 MALICIOUS" if prediction == 1 else "✅ BENIGN"
  )
  res_col2.metric("XGBoost Attack Probability", f"{xgb_proba:.2%}")
  res_col3.metric("Isolation Forest Check", iso_flag)

  # --- SHAP Explainability Panel ---
  st.subheader("🧠 SHAP Root-Cause Feature Attribution")
  st.caption(
      "Positive SHAP values push the model toward **MALICIOUS**; negative values push toward **BENIGN**."
  )
  shap_col1, shap_col2 = st.columns([3, 2])
  top_10_shap = shap_df.head(10).copy()

  with shap_col1:
    chart_df = top_10_shap.set_index("Feature")[["SHAP Impact"]]
    st.bar_chart(chart_df, horizontal=True)

  with shap_col2:
    st.dataframe(
        top_10_shap[["Feature", "Raw Value", "SHAP Impact"]].style.format(
            {"Raw Value": "{:.4f}", "SHAP Impact": "{:+.4f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

  if prediction == 1:
    st.error(
        f"Threat Detected! Logged to `{LOG_FILE}` and triggering Slack Webhook..."
    )
    ok, msg = send_slack_alert(
        slack_webhook_url, xgb_proba, iso_flag, shap_df
    )
    if ok:
      st.success(f"Slack Notification: {msg}")
    else:
      st.warning(f"Slack Notification: {msg}")
  else:
    st.success(f"Traffic is benign. Transaction appended to `{LOG_FILE}`.")

# --- Recent Audit Logs Viewer ---
if os.path.exists(LOG_FILE):
  st.subheader("📁 Recent Audit Logs (`traffic_logs.csv`)")
  try:
    logs_df = pd.read_csv(LOG_FILE, on_bad_lines="skip")
    st.dataframe(logs_df.tail(10), use_container_width=True)
  except Exception as e:
    st.warning(f"Audit log will initialize cleanly on next flow analysis. ({e})")