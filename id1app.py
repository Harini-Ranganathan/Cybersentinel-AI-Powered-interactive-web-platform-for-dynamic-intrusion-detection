# ------------------- Cybersecurity IDS Web App (Dark Hacker Theme) -------------------
import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
import matplotlib.pyplot as plt
import numpy as np

# ------------------- Background and theme -------------------
st.set_page_config(page_title="Cybersecurity IDS", page_icon="🛡️", layout="wide")
st.markdown(
    """
    <style>
    body {
        background-color: #0a0a0a;  /* very dark */
        background-image: url("https://images.unsplash.com/photo-1591696205602-7f16252a9471?ixlib=rb-4.0.3&auto=format&fit=crop&w=1470&q=80");
        background-size: cover;
        background-attachment: fixed;
        color: Blue;
    }
    .stApp { color: gray; }
    .stButton>button, .stDownloadButton>button {
        background-color: #00ff99;
        color: black;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("🛡️ Intrusion Detection System (IDS)")
st.subheader("Detect normal and malicious network traffic")

# ------------------- Load trained IDS model -------------------
model = joblib.load('ids_model.pkl')

# ------------------- Define features & safe encoders -------------------
features = [
    'duration','protocol_type','service','flag','src_bytes','dst_bytes','land','wrong_fragment','urgent',
    'hot','num_failed_logins','logged_in','num_compromised','root_shell','su_attempted','num_root',
    'num_file_creations','num_shells','num_access_files','num_outbound_cmds','is_host_login',
    'is_guest_login','count','srv_count','serror_rate','srv_serror_rate','rerror_rate','srv_rerror_rate',
    'same_srv_rate','diff_srv_rate','srv_diff_host_rate','dst_host_count','dst_host_srv_count',
    'dst_host_same_srv_rate','dst_host_diff_srv_rate','dst_host_same_src_port_rate','dst_host_srv_diff_host_rate',
    'dst_host_serror_rate','dst_host_srv_serror_rate','dst_host_rerror_rate','dst_host_srv_rerror_rate'
]

protocol_categories = ['tcp','udp','icmp']
service_categories = ['http','smtp','ftp','other']
flag_categories = ['SF','S0','REJ','other']

def safe_label_encoder(series, categories):
    mapping = {cat:i for i,cat in enumerate(categories)}
    return series.map(lambda x: mapping.get(x, -1))

# ------------------- User input -------------------
start_detection = st.radio("Do you want to test for intrusion detection?", ("Yes", "No"))

if start_detection == "Yes":
    uploaded_file = st.file_uploader("📂 Upload your CSV dataset", type=["csv"])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        preview_df = df.head(100)  # Preview first 100 rows
        st.subheader("Dataset Preview: ")

        # ------------------- Preprocessing -------------------
        for col in ['label','difficulty','target']:
            if col in df.columns:
                df = df.drop(col, axis=1)

        # Remove extra columns
        df = df[[c for c in df.columns if c in features]]

        # Add missing columns with 0
        for c in features:
            if c not in df.columns:
                df[c] = 0

        # Reorder columns
        df = df[features]

        # Encode categorical safely
        if 'protocol_type' in df.columns:
            df['protocol_type'] = safe_label_encoder(df['protocol_type'], protocol_categories)
        if 'service' in df.columns:
            df['service'] = safe_label_encoder(df['service'], service_categories)
        if 'flag' in df.columns:
            df['flag'] = safe_label_encoder(df['flag'], flag_categories)

        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df)

        # ------------------- Prediction -------------------
        predictions = model.predict(X_scaled)
        df['Predicted'] = predictions

        # Highlight table preview
        def highlight_prediction(row):
            return ['background-color: red' if val=='attack' or val==1 else 'background-color: lightgreen'
                    for val in row]
        st.dataframe(preview_df.style.apply(highlight_prediction, subset=preview_df.columns))

        # ------------------- Confusion Matrix (safe) -------------------
        labels_numeric = [0,1]
        preds_binary = [0 if p=='normal' else 1 for p in predictions]

        if 'target' in df.columns:
            y_true_binary = [0 if t=='normal' else 1 for t in df['target']]
        else:
            y_true_binary = [0]*len(preds_binary)

        cm = confusion_matrix(y_true_binary, preds_binary, labels=labels_numeric)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal','Attack'])
        fig, ax = plt.subplots(figsize=(3,2))
        disp.plot(ax=ax, cmap='Blues', values_format='d')
        st.pyplot(fig)

        # ------------------- ROC Curve -------------------
        y_bin = np.array(preds_binary)
        fpr, tpr, _ = roc_curve(y_bin, y_bin)
        roc_auc = auc(fpr, tpr)
        fig2, ax2 = plt.subplots(figsize=(3,2))
        ax2.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
        ax2.plot([0,1],[0,1],'--', color='gray')
        ax2.set_xlabel("False Positive Rate", fontsize=5)
        ax2.set_ylabel("True Positive Rate", fontsize=5)
        ax2.set_title("ROC Curve")
        ax2.legend()
        st.pyplot(fig2)

        # ------------------- Feature Importance -------------------
        importances = model.feature_importances_
        indices = np.argsort(importances)[-10:]
        fig3, ax3 = plt.subplots(figsize=(3,2))
        ax3.barh(range(len(indices)), importances[indices], align='center')
        ax3.set_yticks(range(len(indices)))
        ax3.set_yticklabels([features[i] for i in indices])
        ax3.set_xlabel('Importance', fontsize=5)
        ax3.set_title('Top 10 Important Features', fontsize=5)
        st.pyplot(fig3)

        # ------------------- Download predictions -------------------
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Predictions as CSV",
            data=csv,
            file_name='ids_predictions.csv',
            mime='text/csv',
        )

        # ------------------- Continue or Close -------------------
        next_action = st.radio("Do you want to analyze a new dataset or close the IDS?", ("New Dataset", "Close"))
        if next_action == "New Dataset":
            st.info("✅ Please refresh the page or re-upload the new dataset to run again.")
        else:
            st.warning("You can now close the web page. Thank you for using IDS!")

else:
    st.info("Intrusion detection canceled. You can restart the app anytime.")