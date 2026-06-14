import streamlit as st
import numpy as np
import pandas as pd
import warnings
import os

warnings.filterwarnings("ignore")

# ── Safe imports ────────────────────────────────────────────────────────────
try:
    import joblib
    JOBLIB_OK = True
except ImportError:
    JOBLIB_OK = False

try:
    from groq import Groq
    GROQ_OK = True
except ImportError:
    GROQ_OK = False

# ── Config ──────────────────────────────────────────────────────────────────
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]          # ← paste your key here
GROQ_MODEL   = "llama-3.1-8b-instant"

FEATURE_COLS = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)

MODEL_FILES = {
    "XGBoost"             : "models/xgboost.pkl",
    "Random Forest"       : "models/random_forest.pkl",
    "Logistic Regression" : "models/logistic_regression.pkl",
    "Decision Tree"       : "models/decision_tree.pkl",
}

# ── Page config (must be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="FraudGuard AI",
    page_icon="🛡️",
    layout="wide"
)

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .fraud-box {
        background-color:#FFEBEE; border:2px solid #F44336;
        border-radius:12px; padding:24px; text-align:center;
    }
    .legit-box {
        background-color:#E8F5E9; border:2px solid #4CAF50;
        border-radius:12px; padding:24px; text-align:center;
    }
    .kpi-box {
        background-color:#E3F2FD; border-radius:10px;
        padding:18px; text-align:center; border:1px solid #90CAF9;
    }
    .ai-box {
        background-color:#F3E5F5; border:2px solid #9C27B0;
        border-radius:12px; padding:20px;
    }
    .section-header {
        font-size:15px; font-weight:bold; color:#1A237E;
        margin-top:14px; margin-bottom:6px;
    }
    .stButton > button {
        background-color:#1565C0; color:white; font-size:16px;
        font-weight:bold; border-radius:8px; height:48px; width:100%;
    }
    .stButton > button:hover { background-color:#0D47A1; }
    .warn-box {
        background:#FFF8E1; border:1px solid #FFC107;
        border-radius:8px; padding:12px; margin-bottom:10px;
    }
</style>
""", unsafe_allow_html=True)

# ── Dependency warnings ───────────────────────────────────────────────────────
if not JOBLIB_OK:
    st.error("❌ `joblib` is not installed. Run: `pip install joblib`")
    st.stop()

if not GROQ_OK:
    st.warning("⚠️ `groq` package not found. AI explanations will be disabled. Run: `pip install groq`")

# ── Model loading ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading models…")
def load_all_models():
    loaded = {}
    if not os.path.isdir("models"):
        return loaded
    for name, path in MODEL_FILES.items():
        if os.path.exists(path):
            try:
                loaded[name] = joblib.load(path)
            except Exception as e:
                st.warning(f"Could not load {name}: {e}")
    return loaded

@st.cache_resource(show_spinner="Loading best model…")
def load_best_model():
    path = "models/best_model.pkl"
    if not os.path.exists(path):
        # Fall back to Random Forest if best_model.pkl is missing
        path = "models/random_forest.pkl"
    if os.path.exists(path):
        try:
            return joblib.load(path)
        except Exception as e:
            st.error(f"Could not load best model: {e}")
    return None

models     = load_all_models()
best_model = load_best_model()

# ── Model status banner ───────────────────────────────────────────────────────
if not models and not best_model:
    st.error(
        "❌ **No models found.** Make sure a `models/` folder exists in the same "
        "directory as `app.py` and contains your `.pkl` files.\n\n"
        "Expected files: `xgboost.pkl`, `random_forest.pkl`, "
        "`logistic_regression.pkl`, `decision_tree.pkl`, `best_model.pkl`"
    )
    st.info("The app will still render — you can explore the UI while you fix the model paths.")

# ── Groq helpers ──────────────────────────────────────────────────────────────
def get_groq_explanation(prediction, confidence, prob_fraud,
                          prob_legit, amount, time_val,
                          model_name, chat_history):
    if not GROQ_OK:
        return "Groq package not installed (`pip install groq`).", chat_history
    if not GROQ_API_KEY:
        return "Please set your GROQ_API_KEY on line 15 of app.py.", chat_history

    label  = "FRAUDULENT" if prediction == 1 else "LEGITIMATE"
    prompt = (
        f"You are a fraud detection AI assistant for a bank.\n"
        f"MODEL: {model_name} | RESULT: {label} | CONFIDENCE: {confidence:.2%}\n"
        f"FRAUD PROB: {prob_fraud:.4f} | LEGIT PROB: {prob_legit:.4f}\n"
        f"AMOUNT (scaled): {amount:.4f} | TIME (scaled): {time_val:.4f}\n\n"
        f"In under 120 words:\n"
        f"1. Explain why the transaction was predicted {label}.\n"
        f"2. Explain what the confidence score means.\n"
        f"3. Give 1 practical recommendation.\n"
        f"Keep it simple and non-technical."
    )
    try:
        client   = Groq(api_key=GROQ_API_KEY)
        messages = [
            {"role": "system",
             "content": "You are FraudGuard AI, an expert in credit card fraud detection. Be clear, concise, and helpful."}
        ] + chat_history + [{"role": "user", "content": prompt}]

        resp  = client.chat.completions.create(model=GROQ_MODEL, max_tokens=300, messages=messages)
        reply = resp.choices[0].message.content
        chat_history.append({"role": "user",      "content": prompt})
        chat_history.append({"role": "assistant",  "content": reply})
        return reply, chat_history
    except Exception as e:
        return f"Groq API error: {e}", chat_history

def get_groq_chat_reply(user_message, chat_history):
    if not GROQ_OK:
        return "Groq package not installed (`pip install groq`).", chat_history
    if not GROQ_API_KEY:
        return "Please set your GROQ_API_KEY on line 15 of app.py.", chat_history
    try:
        client   = Groq(api_key=GROQ_API_KEY)
        messages = [
            {"role": "system",
             "content": "You are FraudGuard AI, an expert in credit card fraud detection and financial security. Answer clearly in under 150 words."}
        ] + chat_history + [{"role": "user", "content": user_message}]

        resp  = client.chat.completions.create(model=GROQ_MODEL, max_tokens=300, messages=messages)
        reply = resp.choices[0].message.content
        chat_history.append({"role": "user",      "content": user_message})
        chat_history.append({"role": "assistant",  "content": reply})
        return reply, chat_history
    except Exception as e:
        return f"Groq API error: {e}", chat_history

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("chat_history",  []),
    ("chat_messages", []),
    ("last_result",   None),
    ("ai_explanation", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 🛡️ FraudGuard AI")
st.markdown("### AI-Powered Credit Card Fraud Detection System")
st.markdown("---")

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown('<div class="kpi-box"><h4>Models Available</h4><h2>4</h2></div>', unsafe_allow_html=True)
with k2:
    st.markdown('<div class="kpi-box"><h4>Input Features</h4><h2>30</h2></div>', unsafe_allow_html=True)
with k3:
    st.markdown('<div class="kpi-box"><h4>Dataset Rows</h4><h2>283,726</h2></div>', unsafe_allow_html=True)
with k4:
    loaded_count = len(models)
    st.markdown(f'<div class="kpi-box"><h4>Models Loaded</h4><h2>{loaded_count} / 4</h2></div>', unsafe_allow_html=True)

st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🔍 Fraud Detection", "🤖 AI Chatbot"])

# ═══════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("## 🔍 Analyze a Transaction")

    left_col, right_col = st.columns([1, 1])

    with left_col:
        st.markdown('<p class="section-header">⚙️ Model Selection</p>', unsafe_allow_html=True)

        available_models = list(models.keys()) if models else list(MODEL_FILES.keys())
        selected_model_name = st.selectbox(
            "Choose model for prediction:",
            available_models,
            help="Random Forest is the best model for this dataset"
        )

        st.markdown('<p class="section-header">💳 Transaction Details</p>', unsafe_allow_html=True)

        amount = st.number_input(
            "Amount (scaled value from cleaned_data.csv)",
            min_value=-5.0, max_value=30.0, value=0.0, step=0.1,
        )
        time_val = st.number_input(
            "Time (scaled value from cleaned_data.csv)",
            min_value=-5.0, max_value=5.0, value=0.0, step=0.1,
        )

        st.markdown('<p class="section-header">📊 PCA Features V1 – V14</p>', unsafe_allow_html=True)
        v_vals = {}
        ca, cb = st.columns(2)
        for i in range(1, 15):
            col = ca if i % 2 != 0 else cb
            with col:
                v_vals[f"V{i}"] = st.number_input(
                    f"V{i}", min_value=-30.0, max_value=30.0,
                    value=0.0, step=0.1, key=f"v{i}"
                )

    with right_col:
        st.markdown('<p class="section-header">📊 PCA Features V15 – V28</p>', unsafe_allow_html=True)
        cc, cd = st.columns(2)
        for i in range(15, 29):
            col = cc if i % 2 != 0 else cd
            with col:
                v_vals[f"V{i}"] = st.number_input(
                    f"V{i}", min_value=-30.0, max_value=30.0,
                    value=0.0, step=0.1, key=f"v{i}"
                )

        st.markdown("---")
        st.markdown('<p class="section-header">📁 Or Upload a CSV Row</p>', unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Upload a single-row CSV from cleaned_data.csv",
            type=["csv"],
        )

        if uploaded_file is not None:
            try:
                uploaded_df = pd.read_csv(uploaded_file)
                if "Class" in uploaded_df.columns:
                    uploaded_df = uploaded_df.drop(columns=["Class"])
                missing = [c for c in FEATURE_COLS if c not in uploaded_df.columns]
                if missing:
                    st.error(f"Missing columns: {missing}")
                else:
                    row      = uploaded_df.iloc[0]
                    amount   = float(row["Amount"])
                    time_val = float(row["Time"])
                    for i in range(1, 29):
                        v_vals[f"V{i}"] = float(row[f"V{i}"])
                    st.success("✅ CSV loaded — values updated")
                    st.dataframe(uploaded_df.head(1), use_container_width=True)
            except Exception as e:
                st.error(f"Error reading CSV: {e}")

    st.markdown("---")

    predict_btn = st.button("🔍 Analyze Transaction")

    if predict_btn:
        if not models or best_model is None:
            st.error("❌ Models not loaded. Check the `models/` folder and restart the app.")
        else:
            input_data = {"Time": time_val, "Amount": amount}
            for i in range(1, 29):
                input_data[f"V{i}"] = v_vals[f"V{i}"]
            input_df = pd.DataFrame([input_data])[FEATURE_COLS]

            # All 4 models comparison
            all_results = []
            for name, model in models.items():
                try:
                    pred = int(model.predict(input_df)[0])
                    prob = model.predict_proba(input_df)[0]
                    conf = float(prob[pred])
                    all_results.append({
                        "Model"      : name,
                        "Prediction" : "🚨 FRAUD" if pred == 1 else "✅ LEGIT",
                        "Confidence" : f"{conf:.2%}",
                        "Fraud Prob" : f"{float(prob[1]):.4f}",
                    })
                except Exception as e:
                    all_results.append({
                        "Model": name, "Prediction": "Error",
                        "Confidence": "—", "Fraud Prob": str(e)
                    })

            # Best model final prediction
            try:
                prediction  = int(best_model.predict(input_df)[0])
                probability = best_model.predict_proba(input_df)[0]
                confidence  = float(probability[prediction])
                prob_fraud  = float(probability[1])
                prob_legit  = float(probability[0])

                if prob_fraud >= 0.70:
                    risk = "🔴 HIGH RISK — Block Transaction"
                elif prob_fraud >= 0.30:
                    risk = "🟡 MEDIUM RISK — Flag for Manual Review"
                else:
                    risk = "🟢 LOW RISK — Approve Transaction"

                st.session_state.last_result = {
                    "prediction" : prediction,
                    "confidence" : confidence,
                    "prob_fraud" : prob_fraud,
                    "prob_legit" : prob_legit,
                    "amount"     : amount,
                    "time_val"   : time_val,
                    "model_name" : "Random Forest (Best Model)",
                    "all_results": all_results,
                    "risk"       : risk,
                }
                st.session_state.ai_explanation = None   # reset old explanation
            except Exception as e:
                st.error(f"Prediction error: {e}")

    # ── Results ────────────────────────────────────────────────────────────
    if st.session_state.last_result is not None:
        r          = st.session_state.last_result
        prediction = r["prediction"]
        confidence = r["confidence"]
        prob_fraud = r["prob_fraud"]
        prob_legit = r["prob_legit"]
        model_name = r["model_name"]

        st.markdown("---")
        st.markdown("## 📊 Prediction Result")

        st.markdown("#### 📊 All Models Comparison")
        st.dataframe(pd.DataFrame(r["all_results"]), use_container_width=True, hide_index=True)
        st.success("⭐ Final prediction below is from Best Model — Random Forest")
        st.markdown(f"### Risk Level: {r['risk']}")

        rc1, rc2 = st.columns(2)
        with rc1:
            if prediction == 1:
                st.markdown(f"""
                <div class="fraud-box">
                    <h1>🚨 FRAUDULENT</h1>
                    <h3>Confidence: {confidence:.2%}</h3>
                    <p style="color:#555">Model: {model_name}</p>
                    <p style="color:#C62828;font-weight:bold">This transaction is flagged as suspicious</p>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="legit-box">
                    <h1>✅ LEGITIMATE</h1>
                    <h3>Confidence: {confidence:.2%}</h3>
                    <p style="color:#555">Model: {model_name}</p>
                    <p style="color:#2E7D32;font-weight:bold">This transaction appears normal</p>
                </div>""", unsafe_allow_html=True)

        with rc2:
            st.markdown("#### Probability Breakdown")
            st.dataframe(pd.DataFrame({
                "Class"      : ["✅ Legitimate (0)", "🚨 Fraud (1)"],
                "Probability": [f"{prob_legit:.6f}", f"{prob_fraud:.6f}"],
                "Percentage" : [f"{prob_legit*100:.4f}%", f"{prob_fraud*100:.4f}%"],
            }), use_container_width=True, hide_index=True)

            st.markdown("#### Prediction Info")
            st.dataframe(pd.DataFrame({
                "Parameter": ["Model Used", "Amount (scaled)", "Time (scaled)", "Prediction"],
                "Value"    : [
                    model_name,
                    f"{r['amount']:.4f}",
                    f"{r['time_val']:.4f}",
                    "FRAUD" if prediction == 1 else "LEGITIMATE",
                ],
            }), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("## 🤖 Groq AI Explanation")

        if st.button("🧠 Get AI Explanation for This Prediction"):
            with st.spinner("Groq AI is analyzing the prediction…"):
                explanation, updated_history = get_groq_explanation(
                    prediction, confidence, prob_fraud, prob_legit,
                    r["amount"], r["time_val"], model_name,
                    st.session_state.chat_history
                )
                st.session_state.chat_history  = updated_history
                st.session_state.ai_explanation = explanation

        if st.session_state.ai_explanation:
            st.markdown('<div class="ai-box">', unsafe_allow_html=True)
            st.markdown("**🤖 Groq says:**")
            st.write(st.session_state.ai_explanation)
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.info(
        "💡 To trigger a FRAUD prediction — set these values:\n\n"
        "**V14 = -5.0 | V12 = -4.0 | V17 = -4.0 | Amount = 5.0**\n\n"
        "All other fields stay at 0.0 — then click Analyze Transaction."
    )

# ═══════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("## 🤖 FraudGuard AI Chatbot")
    st.markdown("Ask anything about fraud detection, machine learning, or this project.")
    st.markdown("---")

    # Render existing messages
    for msg in st.session_state.chat_messages:
        if msg["role"] == "user":
            st.markdown(f"""
            <div style="background:#E3F2FD;border-radius:10px;padding:12px;margin:6px 0;">
                <b>👤 You:</b> {msg["content"]}
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="background:#F3E5F5;border-radius:10px;padding:12px;margin:6px 0;">
                <b>🤖 Groq:</b> {msg["content"]}
            </div>""", unsafe_allow_html=True)

    st.markdown("---")

    chat_input = st.text_input(
        "Type your question here:",
        placeholder="e.g. Why is Recall more important than Accuracy for fraud detection?",
        key="chat_input_box"
    )

    send_col, clear_col, _ = st.columns([1, 1, 3])

    with send_col:
        send_btn = st.button("📨 Send", use_container_width=True)

    with clear_col:
        clear_btn = st.button("🗑️ Clear Chat", use_container_width=True)

    # Handle clear — use flag to avoid double-rerun issues
    if clear_btn:
        st.session_state.chat_messages = []
        st.session_state.chat_history  = []
        st.rerun()

    if send_btn and chat_input.strip():
        user_msg = chat_input.strip()
        st.session_state.chat_messages.append({"role": "user", "content": user_msg})

        with st.spinner("Groq is thinking…"):
            reply, updated_history = get_groq_chat_reply(
                user_msg, st.session_state.chat_history
            )
            st.session_state.chat_history = updated_history

        st.session_state.chat_messages.append({"role": "assistant", "content": reply})
        st.rerun()

    st.markdown("---")
    st.markdown("**💡 Example questions:**")
    for ex in [
        "What is credit card fraud detection?",
        "Why did we use SMOTE in this project?",
        "What does ROC-AUC score mean?",
        "Why is XGBoost better than Logistic Regression for fraud?",
        "What are PCA features V1 to V28?",
        "Why is Recall more important than Accuracy here?",
    ]:
        st.markdown(f"- *{ex}*")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("🛡️ FraudGuard AI — Supervised ML Fraud Detection | Streamlit + XGBoost + Random Forest + Decision Tree + Logistic Regression + Groq AI")
st.caption("Made By: Bhoomika Keswani | DS Student @ DHA SUFFA University | Data Analyst | Machine Learning Engineer | AI Engineer")