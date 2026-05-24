# Databricks notebook source


# COMMAND ----------

# Install libraries
# Uncomment and run this cell first, then restart Python
#%pip install pandas numpy scikit-learn matplotlib seaborn openpyxl

# COMMAND ----------

# Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings, json, os, pickle, datetime

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing   import StandardScaler
from sklearn.linear_model    import LogisticRegression
from sklearn.pipeline        import Pipeline
from sklearn.impute           import SimpleImputer
from sklearn.metrics          import (
    accuracy_score, confusion_matrix, classification_report,
    roc_auc_score, roc_curve, precision_recall_curve, ConfusionMatrixDisplay
)
warnings.filterwarnings("ignore")
print("Libraries imported OK")

# COMMAND ----------

# AUTO FIND FILES AND LOAD
# Searches your entire Workspace folder automatically - no manual path needed

base = "/Workspace/Users/tejasree46yadav@gmail.com"

telecom_path = None
churn_path   = None

print("Searching for Excel files under:", base)
print("")

for root, dirs, files in os.walk(base):
    for fname in files:
        full = os.path.join(root, fname)
        print("Found file:", full)
        if fname == "telecom.xlsx":
            telecom_path = full
        if fname == "telcom_churn.xlsx":
            churn_path = full

print("")
print("telecom.xlsx      ->", telecom_path)
print("telcom_churn.xlsx ->", churn_path)

if telecom_path is None:
    raise FileNotFoundError("telecom.xlsx not found. Please upload it to your Workspace folder.")
if churn_path is None:
    raise FileNotFoundError("telcom_churn.xlsx not found. Please upload it to your Workspace folder.")

SAVE_DIR = os.path.dirname(telecom_path)
print("")
print("SAVE_DIR set to:", SAVE_DIR)

df_telecom = pd.read_excel(telecom_path)
df_calls   = pd.read_excel(churn_path)

print("telecom.xlsx loaded      :", df_telecom.shape[0], "rows x", df_telecom.shape[1], "cols")
print("telcom_churn.xlsx loaded :", df_calls.shape[0],   "rows x", df_calls.shape[1],   "cols")
print("CELL 3 COMPLETED SUCCESSFULLY")

# COMMAND ----------

# Fix all data type issues

# Fix 1: TotalCharges has spaces for new customers - convert to float
df_telecom['TotalCharges'] = pd.to_numeric(df_telecom['TotalCharges'], errors='coerce')
df_telecom['TotalCharges'].fillna(df_telecom['TotalCharges'].median(), inplace=True)

# Fix 2: Time and AvgTalkDuration are datetime.time objects
# Arrow used by display() cannot serialize datetime.time - convert to string
def time_to_str(val):
    if isinstance(val, datetime.time):
        return val.strftime('%H:%M:%S')
    return str(val) if pd.notna(val) else ''

df_calls['Time']            = df_calls['Time'].apply(time_to_str)
df_calls['AvgTalkDuration'] = df_calls['AvgTalkDuration'].apply(time_to_str)

# Fix 3: Convert AvgTalkDuration to total seconds for numeric analysis
def hms_to_sec(s):
    try:
        p = str(s).split(':')
        return int(p[0])*3600 + int(p[1])*60 + int(p[2])
    except:
        return np.nan

df_calls['TalkDuration_sec'] = df_calls['AvgTalkDuration'].apply(hms_to_sec)

# Fix 4: Fill NaN in call center numeric columns
df_calls['Satisfaction rating'].fillna(df_calls['Satisfaction rating'].median(), inplace=True)
df_calls['Speed of answer in seconds'].fillna(df_calls['Speed of answer in seconds'].median(), inplace=True)

print("Data fixes applied OK")
print("TotalCharges dtype    :", df_telecom['TotalCharges'].dtype)
print("Time dtype            :", df_calls['Time'].dtype)
print("AvgTalkDuration dtype :", df_calls['AvgTalkDuration'].dtype)

# COMMAND ----------

# Telecom dataset overview
print("TELECOM DATASET - OVERVIEW")
print("Shape:", df_telecom.shape)
print("\nData Types:")
print(df_telecom.dtypes.to_string())
print("\nNull Counts:")
print(df_telecom.isnull().sum().to_string())
print("\nDuplicates:", df_telecom.duplicated().sum())
display(df_telecom.head(5))

print("\nCALL CENTER DATASET - OVERVIEW")
print("Shape:", df_calls.shape)
print("\nData Types:")
print(df_calls.dtypes.to_string())
print("\nNull Counts:")
print(df_calls.isnull().sum().to_string())
display(df_calls.head(5))

# COMMAND ----------

# Statistical summary
print("NUMERICAL STATISTICS - TELECOM")
display(df_telecom.describe())

print("\nNUMERICAL STATISTICS - CALL CENTER")
display(df_calls.describe())

for col in ["gender","Partner","Dependents","PhoneService",
            "InternetService","Contract","PaymentMethod","Churn"]:
    print("\nValue counts -", col)
    print(df_telecom[col].value_counts().to_string())

# COMMAND ----------

# Churn distribution chart
churn_counts = df_telecom["Churn"].value_counts()
print("CHURN DISTRIBUTION")
print(churn_counts.to_string())
print("\nPercentage:")
print((churn_counts / churn_counts.sum() * 100).round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Churn Distribution", fontsize=16, fontweight="bold")

axes[0].pie(churn_counts, labels=churn_counts.index, autopct="%1.1f%%",
            colors=["#2196F3","#F44336"], startangle=140, explode=(0, 0.05))
axes[0].set_title("Churn Pie Chart", fontsize=13)

churn_counts.plot(kind="bar", ax=axes[1],
                  color=["#2196F3","#F44336"], edgecolor="black")
axes[1].set_title("Churn Bar Chart", fontsize=13)
axes[1].set_xlabel("Churn")
axes[1].set_ylabel("Count")
axes[1].tick_params(axis="x", rotation=0)
for p in axes[1].patches:
    axes[1].annotate(str(int(p.get_height())),
                     (p.get_x() + p.get_width()/2, p.get_height()),
                     ha="center", va="bottom", fontsize=12)

plt.tight_layout()
plt.savefig(SAVE_DIR + "/plot_churn_dist.png", dpi=120, bbox_inches="tight")
display(fig)
plt.close()

# COMMAND ----------

# Numerical feature distributions
num_cols = ["tenure","MonthlyCharges","TotalCharges","numAdminTickets","numTechTickets"]

print("Dtypes before plotting:")
for c in num_cols:
    print(" ", c, ":", df_telecom[c].dtype)

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Numerical Feature Distributions", fontsize=16, fontweight="bold")
axes = axes.flatten()

for i, col in enumerate(num_cols):
    data = pd.to_numeric(df_telecom[col], errors='coerce').dropna()
    axes[i].hist(data, bins=30, color="#42A5F5", edgecolor="black", alpha=0.85)
    axes[i].set_title("Distribution of " + col, fontsize=12)
    axes[i].set_xlabel(col)
    axes[i].set_ylabel("Frequency")
    mean_val = data.mean()
    axes[i].axvline(mean_val, color='red', linestyle='--', linewidth=1.5,
                    label="Mean: " + str(round(mean_val, 1)))
    axes[i].legend(fontsize=9)

axes[-1].axis("off")
plt.tight_layout()
plt.savefig(SAVE_DIR + "/plot_num_dist.png", dpi=120, bbox_inches="tight")
display(fig)
plt.close()

# COMMAND ----------

# Boxplots: numerical features vs churn
fig, axes = plt.subplots(1, 3, figsize=(16, 6))
fig.suptitle("Numerical Features vs Churn", fontsize=16, fontweight="bold")

for i, col in enumerate(["tenure","MonthlyCharges","TotalCharges"]):
    g0 = pd.to_numeric(
        df_telecom.loc[df_telecom["Churn"] == "No",  col], errors='coerce').dropna()
    g1 = pd.to_numeric(
        df_telecom.loc[df_telecom["Churn"] == "Yes", col], errors='coerce').dropna()
    bp = axes[i].boxplot([g0, g1], labels=["No Churn","Churn"], patch_artist=True)
    bp['boxes'][0].set_facecolor("#90CAF9")
    bp['boxes'][1].set_facecolor("#EF9A9A")
    bp['medians'][0].set_color('navy')
    bp['medians'][1].set_color('darkred')
    axes[i].set_title(col + " by Churn", fontsize=13)
    axes[i].set_ylabel(col)
    axes[i].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(SAVE_DIR + "/plot_boxplots.png", dpi=120, bbox_inches="tight")
display(fig)
plt.close()

# COMMAND ----------

# Categorical features vs churn - stacked bar charts
cat_list = ["gender","SeniorCitizen","Partner","Dependents",
            "PhoneService","InternetService","Contract",
            "PaymentMethod","PaperlessBilling"]

fig, axes = plt.subplots(3, 3, figsize=(18, 14))
fig.suptitle("Churn Rate Across Categorical Features", fontsize=16, fontweight="bold")
axes = axes.flatten()

for i, col in enumerate(cat_list):
    ct = pd.crosstab(df_telecom[col], df_telecom["Churn"], normalize="index") * 100
    ct.plot(kind="bar", stacked=True, ax=axes[i],
            color=["#42A5F5","#EF5350"], edgecolor="black")
    axes[i].set_title("Churn Rate by " + col, fontsize=11)
    axes[i].set_ylabel("% Customers")
    axes[i].set_xlabel("")
    axes[i].tick_params(axis="x", rotation=30)
    axes[i].legend(["No Churn","Churn"], fontsize=8)
    axes[i].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(SAVE_DIR + "/plot_cat_churn.png", dpi=120, bbox_inches="tight")
display(fig)
plt.close()

# COMMAND ----------

# Correlation heatmap
df_corr = df_telecom.copy()
df_corr["Churn_bin"]     = (df_corr["Churn"] == "Yes").astype(int)
df_corr["SeniorCitizen"] = pd.to_numeric(df_corr["SeniorCitizen"], errors='coerce')
df_corr["TotalCharges"]  = pd.to_numeric(df_corr["TotalCharges"],  errors='coerce')

corr_cols   = ["tenure","MonthlyCharges","TotalCharges",
               "numAdminTickets","numTechTickets","SeniorCitizen","Churn_bin"]
corr_matrix = df_corr[corr_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, ax=ax, square=True, linewidths=0.5,
            annot_kws={"size": 11})
ax.set_title("Correlation Matrix - Numerical Features", fontsize=14)
plt.tight_layout()
plt.savefig(SAVE_DIR + "/plot_correlation.png", dpi=120, bbox_inches="tight")
display(fig)
plt.close()

# COMMAND ----------

# Call center analysis charts
df_calls["Answered_bin"] = (df_calls["Answered (Y/N)"] == "Y").astype(int)
df_calls["Resolved_bin"] = (df_calls["Resolved"]       == "Y").astype(int)

print("Answer Rate    :", round(df_calls["Answered_bin"].mean()*100, 1), "%")
print("Resolution Rate:", round(df_calls["Resolved_bin"].mean()*100,  1), "%")

agent_perf = df_calls.groupby("Agent").agg({
    "Call Id"                    : "count",
    "Answered_bin"               : "mean",
    "Resolved_bin"               : "mean",
    "Satisfaction rating"        : "mean",
    "Speed of answer in seconds" : "mean"
}).round(3).reset_index()
agent_perf.columns = ["Agent","Total_Calls","Answered_Rate",
                      "Resolution_Rate","Avg_Satisfaction","Avg_Speed_Sec"]
agent_perf["Answered_Rate"]   = (agent_perf["Answered_Rate"]   * 100).round(1)
agent_perf["Resolution_Rate"] = (agent_perf["Resolution_Rate"] * 100).round(1)

print("\nAgent Performance Table:")
display(agent_perf)

# Chart 1: Call topics
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Call Center Analysis", fontsize=15, fontweight="bold")

df_calls["Topic"].value_counts().plot(
    kind="barh", ax=axes[0], color="#42A5F5", edgecolor="black")
axes[0].set_title("Call Topics Distribution", fontsize=13)
axes[0].set_xlabel("Number of Calls")
axes[0].grid(axis='x', alpha=0.3)

df_calls["Satisfaction rating"].value_counts().sort_index().plot(
    kind="bar", ax=axes[1], color="#AB47BC", edgecolor="black")
axes[1].set_title("Customer Satisfaction Ratings", fontsize=13)
axes[1].set_xlabel("Rating (1=Low  5=High)")
axes[1].set_ylabel("Count")
axes[1].tick_params(axis="x", rotation=0)
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(SAVE_DIR + "/plot_callcenter.png", dpi=120, bbox_inches="tight")
display(fig)
plt.close()

# Chart 2: Agent performance bar chart
fig, ax = plt.subplots(figsize=(12, 5))
x = range(len(agent_perf))
width = 0.25
ax.bar([i - width for i in x], agent_perf["Answered_Rate"],
       width=width, label="Answered Rate %", color="#42A5F5", edgecolor="black")
ax.bar([i         for i in x], agent_perf["Resolution_Rate"],
       width=width, label="Resolution Rate %", color="#66BB6A", edgecolor="black")
ax.bar([i + width for i in x], agent_perf["Avg_Satisfaction"] * 20,
       width=width, label="Satisfaction x20", color="#FFA726", edgecolor="black")
ax.set_xticks(list(x))
ax.set_xticklabels(agent_perf["Agent"].tolist(), rotation=30)
ax.set_title("Agent Performance Comparison", fontsize=14)
ax.set_ylabel("Percentage / Score")
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(SAVE_DIR + "/plot_agent_perf.png", dpi=120, bbox_inches="tight")
display(fig)
plt.close()

# COMMAND ----------

# Average talk duration by topic
fig, ax = plt.subplots(figsize=(12, 5))
topic_duration = df_calls.groupby("Topic")["TalkDuration_sec"].mean().sort_values(ascending=True)
topic_duration_min = topic_duration / 60
topic_duration_min.plot(kind="barh", ax=ax, color="#26A69A", edgecolor="black")
ax.set_title("Average Talk Duration by Topic (minutes)", fontsize=14)
ax.set_xlabel("Avg Duration (minutes)")
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(SAVE_DIR + "/plot_talk_duration.png", dpi=120, bbox_inches="tight")
display(fig)
plt.close()

# COMMAND ----------

# Preprocessing and encoding
df = df_telecom.copy()
df.drop(columns=["customerID"], inplace=True, errors="ignore")

map_dict = {"Yes":1,"No":0,"No phone service":0,"No internet service":0}
for col in ["Partner","Dependents","PhoneService","PaperlessBilling","Churn",
            "MultipleLines","OnlineSecurity","OnlineBackup","DeviceProtection",
            "TechSupport","StreamingTV","StreamingMovies"]:
    if col in df.columns:
        df[col] = df[col].map(map_dict).fillna(0).astype(int)

df["gender"] = df["gender"].map({"Male":1,"Female":0}).fillna(0).astype(int)
df = pd.get_dummies(df, columns=["InternetService","Contract","PaymentMethod"],
                    drop_first=True)

for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
for col in df.select_dtypes(include='bool').columns:
    df[col] = df[col].astype(int)

print("Preprocessing done")
print("Shape     :", df.shape)
print("All numeric:", all(df.dtypes != object))
print("Nulls     :", df.isnull().sum().sum())
display(df.astype("int64").head(3))

# COMMAND ----------

# Feature / target split and save feature names
FEATURES = [c for c in df.columns if c != "Churn"]
X = df[FEATURES]
y = df["Churn"]

print("X shape  :", X.shape)
print("y shape  :", y.shape)
print("Churn=0  :", int((y==0).sum()), "| Churn=1 :", int((y==1).sum()))

FEATURE_PATH = SAVE_DIR + "/feature_names.json"
with open(FEATURE_PATH, "w") as f:
    json.dump(FEATURES, f)
print("\nFeature names saved to:", FEATURE_PATH)
print("Features :", len(FEATURES))

# COMMAND ----------

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

print("Train set :", X_train.shape[0], "rows | Churn rate:", round(y_train.mean()*100, 2), "%")
print("Test  set :", X_test.shape[0],  "rows | Churn rate:", round(y_test.mean()*100,  2), "%")

# COMMAND ----------

# Train Logistic Regression pipeline
pipeline = Pipeline([
    ("imputer",    SimpleImputer(strategy="median")),
    ("scaler",     StandardScaler()),
    ("classifier", LogisticRegression(
        C=1.0, solver="lbfgs", max_iter=1000,
        class_weight="balanced", random_state=42))
])
pipeline.fit(X_train, y_train)
print("Model trained successfully")

# COMMAND ----------

# 5-Fold cross validation
cv_scores = cross_val_score(
    pipeline, X_train, y_train,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring="roc_auc")

print("5-FOLD CROSS VALIDATION (ROC-AUC)")
print("=" * 38)
for i, s in enumerate(cv_scores, 1):
    print("  Fold", i, ":", round(s, 4))
print("  Mean AUC :", round(cv_scores.mean(), 4))
print("  Std  AUC :", round(cv_scores.std(),  4))

# Cross validation score bar chart
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(["Fold 1","Fold 2","Fold 3","Fold 4","Fold 5"],
              cv_scores, color="#42A5F5", edgecolor="black", width=0.5)
ax.axhline(cv_scores.mean(), color="red", linestyle="--", linewidth=2,
           label="Mean AUC: " + str(round(cv_scores.mean(), 4)))
ax.set_ylim(0, 1.0)
ax.set_title("5-Fold Cross Validation ROC-AUC Scores", fontsize=14)
ax.set_ylabel("ROC-AUC Score")
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, cv_scores):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            str(round(val, 4)), ha='center', va='bottom', fontsize=10)
plt.tight_layout()
plt.savefig(SAVE_DIR + "/plot_cv_scores.png", dpi=120, bbox_inches="tight")
display(fig)
plt.close()

# COMMAND ----------

# Evaluate on test set
y_pred      = pipeline.predict(X_test)
y_pred_prob = pipeline.predict_proba(X_test)[:, 1]
acc     = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_prob)

print("MODEL PERFORMANCE - TEST SET")
print("=" * 38)
print("Accuracy :", round(acc, 4), "(", round(acc*100, 2), "%)")
print("ROC-AUC  :", round(roc_auc, 4))
print("")
print(classification_report(y_test, y_pred, target_names=["No Churn","Churn"]))

# COMMAND ----------

# Confusion matrix chart
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(
    confusion_matrix(y_test, y_pred),
    display_labels=["No Churn","Churn"]
).plot(ax=ax, cmap="Blues", colorbar=True)
ax.set_title("Confusion Matrix\nAccuracy: " + str(round(acc*100, 2)) + "%",
             fontsize=14)
plt.tight_layout()
plt.savefig(SAVE_DIR + "/plot_confusion.png", dpi=120, bbox_inches="tight")
display(fig)
plt.close()

# COMMAND ----------

# ROC Curve chart
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr, tpr, color="#1976D2", lw=2.5,
        label="Logistic Regression (AUC = " + str(round(roc_auc, 3)) + ")")
ax.plot([0,1],[0,1],"k--", lw=1.5, label="Random Classifier (AUC = 0.5)")
ax.fill_between(fpr, tpr, alpha=0.1, color="#1976D2")
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate",  fontsize=12)
ax.set_title("ROC Curve - Telecom Churn Prediction", fontsize=14)
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(SAVE_DIR + "/plot_roc.png", dpi=120, bbox_inches="tight")
display(fig)
plt.close()

# COMMAND ----------

# Precision-Recall curve chart
prec, rec, _ = precision_recall_curve(y_test, y_pred_prob)
baseline = y_test.mean()

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(rec, prec, color="#7B1FA2", lw=2.5, label="Logistic Regression")
ax.axhline(baseline, color="red", linestyle="--", lw=1.5,
           label="Baseline (random): " + str(round(baseline, 2)))
ax.set_xlabel("Recall",    fontsize=12)
ax.set_ylabel("Precision", fontsize=12)
ax.set_title("Precision-Recall Curve", fontsize=14)
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(SAVE_DIR + "/plot_pr_curve.png", dpi=120, bbox_inches="tight")
display(fig)
plt.close()

# COMMAND ----------

# Feature importance chart
coeff       = pipeline.named_steps["classifier"].coef_[0]
feat_import = pd.Series(coeff, index=FEATURES).sort_values(key=abs, ascending=False)

print("Top 15 Most Influential Features:")
print(feat_import.head(15).to_string())

top15  = feat_import.head(15).sort_values()
colors = ["#EF5350" if v > 0 else "#42A5F5" for v in top15]

fig, ax = plt.subplots(figsize=(11, 8))
bars = top15.plot(kind="barh", ax=ax, color=colors, edgecolor="black")
ax.set_title("Top 15 Feature Coefficients (Logistic Regression)\nRed = increases churn risk  |  Blue = decreases churn risk",
             fontsize=13)
ax.set_xlabel("Coefficient Value", fontsize=12)
ax.axvline(x=0, color="black", lw=1.2, linestyle="--")
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(SAVE_DIR + "/plot_feature_imp.png", dpi=120, bbox_inches="tight")
display(fig)
plt.close()

# COMMAND ----------

#  Save model to Workspace path using plain Python open()
# This is the correct method for Unity Catalog Databricks
# Do NOT use dbutils.fs.cp or file:/tmp - both are blocked on Unity Catalog
MODEL_PATH = SAVE_DIR + "/churn_model.pkl"

with open(MODEL_PATH, "wb") as f:
    pickle.dump(pipeline, f)

size_kb = os.path.getsize(MODEL_PATH) / 1024
print("Model saved :", MODEL_PATH)
print("Size        :", round(size_kb, 1), "KB")

with open(MODEL_PATH, "rb") as f:
    test_load = pickle.load(f)
print("Reload OK   :", test_load.predict(X_test.iloc[:3]).tolist())

# COMMAND ----------

# Final summary
print("=" * 55)
print("ALL CELLS COMPLETED SUCCESSFULLY")
print("=" * 55)
print("CV Mean AUC  :", round(cv_scores.mean(), 4))
print("Test Accuracy:", round(acc*100, 2), "%")
print("Test ROC-AUC :", round(roc_auc, 4))
print("")
print("All files saved in:", SAVE_DIR)
print("")
print("  churn_model.pkl        <- needed for web app")
print("  feature_names.json     <- needed for web app")
print("  plot_churn_dist.png")
print("  plot_num_dist.png")
print("  plot_boxplots.png")
print("  plot_cat_churn.png")
print("  plot_correlation.png")
print("  plot_callcenter.png")
print("  plot_agent_perf.png")
print("  plot_talk_duration.png")
print("  plot_cv_scores.png")
print("  plot_confusion.png")
print("  plot_roc.png")
print("  plot_pr_curve.png")
print("  plot_feature_imp.png")
print("")
print("TO DOWNLOAD MODEL FILES:")
print("  1. Databricks left sidebar -> Workspace")
print("  2. Navigate to folder:", SAVE_DIR)
print("  3. Right-click churn_model.pkl -> Download")
print("  4. Right-click feature_names.json -> Download")