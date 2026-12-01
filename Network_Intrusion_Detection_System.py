import os, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

# Install dependency first if needed:  pip install kagglehub
import kagglehub
path = kagglehub.dataset_download("hassan06/nslkdd")
print("Dataset path:", path)
print(glob.glob(path + "/**/*", recursive=True))


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------
cols = ['duration','protocol_type','service','flag','src_bytes','dst_bytes','land',
        'wrong_fragment','urgent','hot','num_failed_logins','logged_in','num_compromised',
        'root_shell','su_attempted','num_root','num_file_creations','num_shells',
        'num_access_files','num_outbound_cmds','is_host_login','is_guest_login','count',
        'srv_count','serror_rate','srv_serror_rate','rerror_rate','srv_rerror_rate',
        'same_srv_rate','diff_srv_rate','srv_diff_srv_rate','dst_host_count',
        'dst_host_srv_count','dst_host_same_srv_rate','dst_host_diff_srv_rate',
        'dst_host_same_src_port_rate','dst_host_srv_diff_host_rate','dst_host_serror_rate',
        'dst_host_srv_serror_rate','dst_host_rerror_rate','dst_host_srv_rerror_rate',
        'label','difficulty']

train_file = glob.glob(path + "/**/KDDTrain+.txt", recursive=True)[0]
test_file  = glob.glob(path + "/**/KDDTest+.txt",  recursive=True)[0]

train = pd.read_csv(train_file, names=cols)
test  = pd.read_csv(test_file,  names=cols)

print(train.shape, test.shape)
print(train.head())


# ---------------------------------------------------------------------------
# Convert to normal vs suspicious
# ---------------------------------------------------------------------------
for df in (train, test):
    df['target'] = (df['label'] != 'normal').astype(int)   # 0 = normal, 1 = suspicious
    df.drop(columns=['label', 'difficulty'], inplace=True)

print(train['target'].value_counts(normalize=True))
sns.countplot(x='target', data=train)
plt.title("0 = Normal, 1 = Suspicious")
plt.show()


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
X_train, y_train = train.drop(columns='target'), train['target']
X_test,  y_test  = test.drop(columns='target'),  test['target']

cat_cols = ['protocol_type', 'service', 'flag']
num_cols = [c for c in X_train.columns if c not in cat_cols]

preprocess = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
    ('num', 'passthrough', num_cols)
])


# ---------------------------------------------------------------------------
# Train Random Forest
# ---------------------------------------------------------------------------
model = Pipeline([
    ('prep', preprocess),
    ('rf', RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        random_state=42,
        class_weight='balanced'
    ))
])

model.fit(X_train, y_train)
print("Training done")


# ---------------------------------------------------------------------------
# Evaluate Using Confusion Matrix
# ---------------------------------------------------------------------------
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=['Normal', 'Suspicious']))

cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=['Normal', 'Suspicious']).plot(cmap='Blues')
plt.show()


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------
rf = model.named_steps['rf']
names = model.named_steps['prep'].get_feature_names_out()
imp = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False).head(15)

imp.plot(kind='barh', figsize=(8, 6)).invert_yaxis()
plt.title("Top 15 Features")
plt.show()


# ---------------------------------------------------------------------------
# Predicting on a single connection and save the model
# ---------------------------------------------------------------------------
import joblib
joblib.dump(model, "nids_rf.pkl")

sample = X_test.iloc[[0]]
print("Prediction:", "Suspicious" if model.predict(sample)[0] == 1 else "Normal")
print("Actual:    ", "Suspicious" if y_test.iloc[0] == 1 else "Normal")
