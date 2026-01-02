# AI-Based Intrusion Detection System (IDS) using Machine Learning
# Full, single-cell version — no setup needed

# 1️ Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, roc_curve, auc
)

# 2️ Load dataset (free online NSL-KDD)
url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt"
col_names = [
    'duration','protocol_type','service','flag','src_bytes','dst_bytes','land','wrong_fragment','urgent',
    'hot','num_failed_logins','logged_in','num_compromised','root_shell','su_attempted','num_root',
    'num_file_creations','num_shells','num_access_files','num_outbound_cmds','is_host_login',
    'is_guest_login','count','srv_count','serror_rate','srv_serror_rate','rerror_rate','srv_rerror_rate',
    'same_srv_rate','diff_srv_rate','srv_diff_host_rate','dst_host_count','dst_host_srv_count',
    'dst_host_same_srv_rate','dst_host_diff_srv_rate','dst_host_same_src_port_rate','dst_host_srv_diff_host_rate',
    'dst_host_serror_rate','dst_host_srv_serror_rate','dst_host_rerror_rate','dst_host_srv_rerror_rate',
    'label','difficulty'
]
df = pd.read_csv(url, names=col_names)

# 3️ Clean data
df = df.drop('difficulty', axis=1)
df['target'] = df['label'].apply(lambda x: 'attack' if x != 'normal' else 'normal')

# 4️ Encode categorical columns
cat_cols = ['protocol_type','service','flag']
encoders = {}
for col in cat_cols:
    enc = LabelEncoder()
    df[col] = enc.fit_transform(df[col])
    encoders[col] = enc

# 5️ Train-test split (keeps both classes)
train, test = train_test_split(df, test_size=0.2, stratify=df['target'], random_state=42)

# 6️ Prepare features
features = [c for c in df.columns if c not in ['label','target']]
X_train = train[features]
X_test  = test[features]
y_train = train['target']
y_test  = test['target']

# 7️ Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# 8️ Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 9️ Evaluation
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Test Accuracy: {acc*100:.2f}%\n")
print("Classification Report:\n", classification_report(y_test, y_pred))

# 10 Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=['normal','attack'])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal','Attack'])
disp.plot(cmap='Blues', values_format='d')
plt.title("Confusion Matrix")
plt.show()

# 11️ ROC Curve
y_test_bin = (y_test == 'attack').astype(int)
y_pred_prob = model.predict_proba(X_test)[:,1]
fpr, tpr, _ = roc_curve(y_test_bin, y_pred_prob)
roc_auc = auc(fpr, tpr)
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0,1],[0,1],'--',color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

# 12️ Feature Importance
importances = model.feature_importances_
indices = np.argsort(importances)[-10:]
plt.figure(figsize=(8,5))
plt.barh(range(len(indices)), importances[indices], align='center')
plt.yticks(range(len(indices)), [features[i] for i in indices])
plt.xlabel('Importance')
plt.title('Top 10 Important Features in IDS')
plt.show()
#type in terminal: python --version->if u have python installed->cd Downloads->pip install pandas scikit-learn seaborn matplotlib joblib numpy->python ids_project.py
import joblib

# Save the trained classifier
joblib.dump(model, 'ids_model.pkl')
print("Trained IDS model saved as ids_model.pkl")
