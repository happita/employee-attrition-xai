import pandas as pd
import numpy as np
import random

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

# FIX 
random.seed(0)
np.random.seed(0)


# LOAD 
file_path = file_path = "IBM.csv"
data = pd.read_csv(file_path)


# PREPROCESSING

data['Attrition'] = data['Attrition'].apply(lambda x: 1 if x == 'Yes' else 0).astype(int)
data = data.drop(columns=['EmployeeNumber'])

X = data.drop(columns=['Attrition'])
y = data['Attrition']


# LABEL ENCODING

categorical_columns = X.select_dtypes(include=['object']).columns
for column in categorical_columns:
    le = LabelEncoder()
    X[column] = le.fit_transform(X[column])

# 5 FOLD

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)


acc_scores = []
prec_scores = []
rec_scores = []
f1_scores = []
auc_scores = []

fold = 1

for train_index, test_index in skf.split(X, y):

    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    # SCALING
  
    numerical_columns = X.select_dtypes(include=['int64', 'float64']).columns

    scaler = StandardScaler()

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[numerical_columns] = scaler.fit_transform(X_train[numerical_columns])
    X_test_scaled[numerical_columns] = scaler.transform(X_test[numerical_columns])


    # MODEL

    xgb = XGBClassifier(
        booster='gbtree',
        gamma=3.847132042098851,
        learning_rate=0.32522493046958567,
        max_depth=4,
        min_child_weight=5,
        n_estimators=338,
        reg_alpha=0.05259006728568035,
        reg_lambda=0.6946398838466616,
        subsample=0.5499424465753451,
        objective='binary:logistic',
        random_state=0
    )


    # TRAIN
    xgb.fit(X_train_scaled, y_train)

    y_prob = xgb.predict_proba(X_test_scaled)[:,1]

    #threshold
    threshold = 0.30
    y_pred = (y_prob >= threshold).astype(int)

  
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    acc_scores.append(acc)
    prec_scores.append(prec)
    rec_scores.append(rec)
    f1_scores.append(f1)
    auc_scores.append(auc)

    print(f"\nFold {fold}")
    print(f"Accuracy: {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall: {rec:.3f}")
    print(f"F1: {f1:.3f}")
    print(f"AUC: {auc:.3f}")

    fold += 1

from sklearn.metrics import confusion_matrix, classification_report

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix (Last Fold):")
print(cm)

print("\nClassification Report (Last Fold):")
print(classification_report(y_test, y_pred))



#  RESULTS

print("\n=== CROSS VALIDATION RESULTS ===")

print(f"Accuracy: {np.mean(acc_scores):.3f} ± {np.std(acc_scores):.3f}")
print(f"Precision: {np.mean(prec_scores):.3f} ± {np.std(prec_scores):.3f}")
print(f"Recall: {np.mean(rec_scores):.3f} ± {np.std(rec_scores):.3f}")
print(f"F1-score: {np.mean(f1_scores):.3f} ± {np.std(f1_scores):.3f}")
print(f"AUC: {np.mean(auc_scores):.3f} ± {np.std(auc_scores):.3f}")

# SHAP 

import shap
import matplotlib.pyplot as plt

print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(xgb)


shap_values = explainer.shap_values(X_test_scaled)


plt.figure()
shap.summary_plot(shap_values, X_test_scaled, feature_names=X.columns)

# SHAP(Feature Importance)
plt.figure()
shap.summary_plot(shap_values, X_test_scaled, feature_names=X.columns, plot_type="bar")

# SHAP DEPENDENCE PLOTS

plt.figure(figsize=(8,6))

shap.dependence_plot(
    "DistanceFromHome",
    shap_values,
    X_test,
    feature_names=X.columns
)

plt.show()

# LIME
import lime
import lime.lime_tabular

print("\nStarting Advanced LIME Error Analysis...")


explainer_lime = lime.lime_tabular.LimeTabularExplainer(
    training_data=np.array(X_train_scaled),
    feature_names=list(X.columns),
    class_names=['Stay', 'Leave'],
    mode='classification',
    random_state=0
)


y_test_array = np.array(y_test)
# (False Negatives)
fn_indices = np.where((y_test_array == 1) & (y_pred == 0))[0]
# (False Positives)
fp_indices = np.where((y_test_array == 0) & (y_pred == 1))[0]

if len(fn_indices) > 0:
    idx = fn_indices[0] 
    print(f"[LIME] Analyzing False Negative - Index: {idx}")
    
    exp_fn = explainer_lime.explain_instance(
        data_row=X_test_scaled.iloc[idx],
        predict_fn=xgb.predict_proba,
        num_features=10
    )
    
    fig_fn = exp_fn.as_pyplot_figure()
    plt.title(f"LIME: Why did the model MISSED this resignation? (False Negative)")
    plt.tight_layout()
    plt.savefig("lime_error_false_negative.png", dpi=300)
    plt.show()
    exp_fn.save_to_file('lime_error_fn.html')
else:
    print("No False Negatives found in this fold.")


if len(fp_indices) > 0:
    idx = fp_indices[0]
    print(f"[LIME] Analyzing False Positive - Index: {idx}")
    
    exp_fp = explainer_lime.explain_instance(
        data_row=X_test_scaled.iloc[idx],
        predict_fn=xgb.predict_proba,
        num_features=10
    )
    
    fig_fp = exp_fp.as_pyplot_figure()
    plt.title(f"LIME: Why did the model wrongly predict Attrition? (False Positive)")
    plt.tight_layout()
    plt.savefig("lime_error_false_positive.png", dpi=300)
    plt.show()
    exp_fp.save_to_file('lime_error_fp.html')
else:
    print("No False Positives found in this fold.")

print("Error analysis completed. Check the saved PNG and HTML files.")


#INTERACTION VALUES (OverTime)

import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

print("\nComputing SHAP INTERACTION values (this can take a bit of time)...")

X_final = X.copy()

numeric_cols_all = X_final.select_dtypes(include=["int64", "float64"]).columns.tolist()
binary_numeric_cols = [c for c in numeric_cols_all if X_final[c].nunique() == 2]
continuous_numeric_cols = [c for c in numeric_cols_all if c not in binary_numeric_cols]

scaler_final = StandardScaler()
X_final_scaled = X_final.copy()
X_final_scaled[continuous_numeric_cols] = scaler_final.fit_transform(X_final[continuous_numeric_cols])


final_model = XGBClassifier(
    booster='gbtree',
    gamma=3.847132042098851,
    learning_rate=0.32522493046958567,
    max_depth=4,
    min_child_weight=5,
    n_estimators=338,
    reg_alpha=0.05259006728568035,
    reg_lambda=0.6946398838466616,
    subsample=0.5499424465753451,
    objective='binary:logistic',
    random_state=0
)
final_model.fit(X_final_scaled, y)


N_SAMPLE = 800  # 300-2000 معمولاً کافی است؛ اگر کند بود کمترش کن
X_int = X_final_scaled.sample(n=min(N_SAMPLE, len(X_final_scaled)), random_state=0)


explainer_int = shap.TreeExplainer(final_model)
interaction_vals = explainer_int.shap_interaction_values(X_int)


if isinstance(interaction_vals, list):
    interaction_vals = interaction_vals[1]


p = interaction_vals.shape[1]
feature_names = list(X.columns)


strength_mat = np.mean(np.abs(interaction_vals), axis=0)  # (p, p)


pairs = []
for i in range(p):
    for j in range(i+1, p):
        pairs.append((feature_names[i], feature_names[j], strength_mat[i, j]))

pairs_df = pd.DataFrame(pairs, columns=["Feature_A", "Feature_B", "MeanAbsInteraction"])
pairs_df = pairs_df.sort_values("MeanAbsInteraction", ascending=False).reset_index(drop=True)

print("\nTop-10 feature interactions by mean(|SHAP interaction|):")
print(pairs_df.head(10))

pairs_df.head(30).to_csv("shap_top_interactions.csv", index=False)

#OverTime

FOCUS = "OverTime"
if FOCUS in feature_names:
    idx_focus = feature_names.index(FOCUS)

    focus_list = []
    for j in range(p):
        if j == idx_focus:
            continue
        a, b = (FOCUS, feature_names[j])
        val = strength_mat[idx_focus, j]  # symmetric
        focus_list.append((a, b, val))

    focus_df = pd.DataFrame(focus_list, columns=["Feature_A", "Feature_B", "MeanAbsInteraction"])
    focus_df = focus_df.sort_values("MeanAbsInteraction", ascending=False).reset_index(drop=True)

    print(f"\nTop interactions with {FOCUS}:")
    print(focus_df.head(10))

    focus_df.to_csv(f"shap_interactions_with_{FOCUS}.csv", index=False)

else:
    print(f"\n[Warning] {FOCUS} not found in columns!")

#OverTime - MonthlyIncome 

A = "OverTime"
B = "MonthlyIncome"

if (A in feature_names) and (B in feature_names):
    i = feature_names.index(A)
    j = feature_names.index(B)
    print(f"\nInteraction strength {A} x {B} (mean |phi_ij|): {strength_mat[i, j]:.6f}")
else:
    print(f"\n[Warning] Could not find both {A} and {B} in feature list!")


# Top-10 

topk = 10
top_df = pairs_df.head(topk).copy()
top_df["Pair"] = top_df["Feature_A"] + " × " + top_df["Feature_B"]

plt.figure(figsize=(10, 5))
plt.barh(top_df["Pair"][::-1], top_df["MeanAbsInteraction"][::-1])
plt.xlabel("Mean(|SHAP interaction value|)")
plt.title(f"Top-{topk} SHAP Feature Interactions (XGBoost)")
plt.tight_layout()
plt.savefig("shap_top_interactions_bar.png", dpi=300, bbox_inches="tight")
plt.show()

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


X_final = X.copy()

numeric_cols = X_final.select_dtypes(include=["int64", "float64"]).columns.tolist()
binary_cols = [c for c in numeric_cols if X_final[c].nunique() == 2]
cont_cols = [c for c in numeric_cols if c not in binary_cols]

scaler = StandardScaler()
X_final_scaled = X_final.copy()
X_final_scaled[cont_cols] = scaler.fit_transform(X_final[cont_cols])


final_model = XGBClassifier(
    booster='gbtree',
    gamma=3.847132042098851,
    learning_rate=0.32522493046958567,
    max_depth=4,
    min_child_weight=5,
    n_estimators=338,
    reg_alpha=0.05259006728568035,
    reg_lambda=0.6946398838466616,
    subsample=0.5499424465753451,
    objective='binary:logistic',
    random_state=0
)
final_model.fit(X_final_scaled, y)


explainer = shap.TreeExplainer(final_model)
shap_values = explainer.shap_values(X_final_scaled)


feat = "OverTime"
feat_idx = list(X_final_scaled.columns).index(feat)

x = X_final[feat].astype(float).values         
sv = shap_values[:, feat_idx]


xj = x + np.random.normal(0, 0.03, size=len(x))

plt.figure(figsize=(7, 5))
plt.scatter(xj, sv, s=16, alpha=0.7)
plt.axhline(0, color="gray", linewidth=1)

plt.xticks([0, 1], ["No", "Yes"])
plt.xlabel("OverTime (raw)")
plt.ylabel("SHAP value for OverTime")
plt.title("SHAP dependence for OverTime (raw, binary)")
plt.tight_layout()
plt.savefig("shap_dependence_OverTime_RAW_readable.png", dpi=300, bbox_inches="tight")
plt.show()



import os
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import shap
import lime
import lime.lime_tabular
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.inspection import PartialDependenceDisplay
from xgboost import XGBClassifier


output_dir = "figures"
os.makedirs(output_dir, exist_ok=True)

random.seed(0)
np.random.seed(0)


file_path = "IBM.csv" 
data = pd.read_csv(file_path)


data['Attrition'] = data['Attrition'].apply(lambda x: 1 if x == 'Yes' else 0).astype(int)
if 'EmployeeNumber' in data.columns:
    data = data.drop(columns=['EmployeeNumber'])

X = data.drop(columns=['Attrition'])
y = data['Attrition']


categorical_columns = X.select_dtypes(include=['object']).columns
for column in categorical_columns:
    le = LabelEncoder()
    X[column] = le.fit_transform(X[column])


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)

for train_index, test_index in skf.split(X, y):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]


    numerical_columns = X.select_dtypes(include=['int64', 'float64']).columns
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[numerical_columns] = scaler.fit_transform(X_train[numerical_columns])
    X_test_scaled[numerical_columns] = scaler.transform(X_test[numerical_columns])


    xgb = XGBClassifier(
        booster='gbtree',
        gamma=3.847132042098851,
        learning_rate=0.32522493046958567,
        max_depth=4,
        min_child_weight=5,
        n_estimators=338,
        reg_alpha=0.05259006728568035,
        reg_lambda=0.6946398838466616,
        subsample=0.5499424465753451,
        objective='binary:logistic',
        random_state=0
    )

    xgb.fit(X_train_scaled, y_train)
    y_prob = xgb.predict_proba(X_test_scaled)[:,1]
    y_pred = (y_prob >= 0.30).astype(int) # آستانه ۰.۳


print("\nSaving SHAP plots...")
explainer = shap.TreeExplainer(xgb)
shap_values = explainer.shap_values(X_test_scaled)

# Summary Plot (Beeswarm)
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_test_scaled, feature_names=X.columns, show=False)
plt.savefig(f"{output_dir}/shap_summary.jpeg", dpi=300, bbox_inches='tight')
plt.close()


plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_test_scaled, feature_names=X.columns, plot_type="bar", show=False)
plt.savefig(f"{output_dir}/shap_bar.jpeg", dpi=300, bbox_inches='tight')
plt.close()


explainer_lime = lime.lime_tabular.LimeTabularExplainer(
    training_data=np.array(X_train_scaled),
    feature_names=list(X.columns),
    class_names=['Stay', 'Leave'],
    mode='classification',
    random_state=0
)

y_test_array = np.array(y_test)
fn_indices = np.where((y_test_array == 1) & (y_pred == 0))[0]
fp_indices = np.where((y_test_array == 0) & (y_pred == 1))[0]

if len(fn_indices) > 0:
    exp_fn = explainer_lime.explain_instance(X_test_scaled.iloc[fn_indices[0]], xgb.predict_proba, num_features=10)
    exp_fn.as_pyplot_figure()
    plt.title("LIME: False Negative Analysis")
    plt.savefig(f"{output_dir}/lime_false_negative.jpeg", dpi=300, bbox_inches='tight')
    plt.close()

if len(fp_indices) > 0:
    exp_fp = explainer_lime.explain_instance(X_test_scaled.iloc[fp_indices[0]], xgb.predict_proba, num_features=10)
    exp_fp.as_pyplot_figure()
    plt.title("LIME: False Positive Analysis")
    plt.savefig(f"{output_dir}/lime_false_positive.jpeg", dpi=300, bbox_inches='tight')
    plt.close()



overtime_inter_data = {
    'Feature_B': [
        'JobLevel', 'MonthlyIncome', 'Age', 'JobRole', 
        'YearsWithCurrManager', 'MaritalStatus', 'DailyRate', 
        'JobSatisfaction', 'EnvironmentSatisfaction', 'TotalWorkingYears'
    ],
    'MeanAbsInteraction': [
        0.057485, 0.044805, 0.039759, 0.036935, 
        0.031092, 0.030088, 0.029982, 0.026257, 
        0.025212, 0.024970
    ]
}
df_overtime_inter = pd.DataFrame(overtime_inter_data)

plt.figure(figsize=(10, 6))
plt.barh(df_overtime_inter['Feature_B'][::-1], df_overtime_inter['MeanAbsInteraction'][::-1], color='skyblue')
plt.xlabel('Mean Absolute SHAP Interaction Value')
plt.title('Top Feature Interactions with OverTime')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(f"{output_dir}/overtime_interactions_top10.jpeg", dpi=300, bbox_inches='tight')
plt.close()


feat_idx = list(X.columns).index("OverTime")
x_vals = X_test["OverTime"].values
sv = shap_values[:, feat_idx]
xj = x_vals + np.random.normal(0, 0.03, size=len(x_vals))

plt.figure(figsize=(7, 5))
plt.scatter(xj, sv, s=16, alpha=0.7, color='dodgerblue')
plt.axhline(0, color="red", linestyle='--', linewidth=1)
plt.xticks([0, 1], ["No", "Yes"])
plt.ylabel("SHAP Value for OverTime")
plt.title("Impact of OverTime on Attrition")
plt.tight_layout()
plt.savefig(f"{output_dir}/shap_overtime_dependence.jpeg", dpi=300)
plt.close()

print(f"\n✅ حمید جان، تمام نمودارها با کیفیت بالا در پوشه '{output_dir}' ذخیره شدند.")


