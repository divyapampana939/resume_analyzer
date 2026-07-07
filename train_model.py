import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("data/AI_Resume_Screening.csv")  
df = pd.DataFrame(data)

print(df.head())
print(df.info())
print(df.isnull().sum())

# -----------------------------
# Handle Missing Values
# -----------------------------
df['Certifications'] = df['Certifications'].fillna('No_Certificates')

print(df.isnull().sum())

# -----------------------------
# Drop Unnecessary Columns
# -----------------------------
df.drop(
    columns=[
        'Resume_ID',
        'Name',
        'AI Score (0-100)'
    ],
    inplace=True
)

print(df.head())

# -----------------------------
# Data Visualization
# -----------------------------
df[
    [
        "Experience (Years)",
        "Salary Expectation ($)",
        "Projects Count"
    ]
].boxplot()
plt.tight_layout()
plt.show()

sns.countplot(
    x="Recruiter Decision",
    data=df
)
plt.tight_layout()
plt.show()

sns.countplot(
    x="Projects Count",
    data=df
)
plt.tight_layout()
plt.show()

sns.heatmap(
    df.select_dtypes(include="number").corr(),
    cmap="Blues",
    annot=True
)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)

plt.scatter(
    df["Experience (Years)"],
    df["Salary Expectation ($)"]
)

plt.title("Experience vs Salary Expected")
plt.xlabel("Experience")
plt.ylabel("Salary")

plt.subplot(1,2,2)

plt.scatter(
    df["Projects Count"],
    df["Salary Expectation ($)"],
    color="violet"
)

plt.title("Projects vs Salary Expected")
plt.xlabel("Projects")
plt.ylabel("Salary")

plt.tight_layout()
plt.show()

# -----------------------------
# Feature Engineering
# -----------------------------
df["Skill_Count"] = df["Skills"].str.split(", ").str.len()

df.drop(
    columns=["Skills"],
    inplace=True
)

# -----------------------------
# Scaling
# -----------------------------
s = StandardScaler()

df["Salary Expectation ($)"] = s.fit_transform(
    df[["Salary Expectation ($)"]]
)

# -----------------------------
# Encoding
# -----------------------------
le_job_role = LabelEncoder()
le_certifications = LabelEncoder()
le_education = LabelEncoder()
le_recruiter_decision = LabelEncoder()

df["Job Role"] = le_job_role.fit_transform(df["Job Role"])
df["Certifications"] = le_certifications.fit_transform(df["Certifications"])
df["Education"] = le_education.fit_transform(df["Education"])
df["Recruiter Decision"] = le_recruiter_decision.fit_transform(df["Recruiter Decision"])

print(df.head())

# -----------------------------
# Train Test Split
# -----------------------------
X = df.drop(columns=["Recruiter Decision"])
y = df["Recruiter Decision"]

x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)
# -----------------------------
# Logistic Regression
# -----------------------------
model1 = LogisticRegression(max_iter=1000)   

model1.fit(x_train, y_train)

pred1 = model1.predict(x_train)
print("Training Accuracy (Logistic Regression):")
print(accuracy_score(y_train, pred1) * 100)

pred1 = model1.predict(x_test)
print("Testing Accuracy (Logistic Regression):")
print(accuracy_score(y_test, pred1) * 100)

print(classification_report(y_test, pred1))

# -----------------------------
# Decision Tree
# -----------------------------
model2 = DecisionTreeClassifier()

model2.fit(x_train, y_train)

pred2 = model2.predict(x_test)    

print("Decision Tree Accuracy:")
print(accuracy_score(y_test, pred2) * 100)

print(classification_report(y_test, pred2))

# -----------------------------
# Random Forest
# -----------------------------
model3 = RandomForestClassifier(max_depth=4)

model3.fit(x_train, y_train)

pred3 = model3.predict(x_test)    

print("Random Forest Accuracy:")
print(accuracy_score(y_test, pred3) * 100)

print(classification_report(y_test, pred3))

print(accuracy_score(y_test, pred3) * 100)

print(classification_report(y_test, pred3))

# -----------------------------
# Save trained model and preprocessing artifacts for UI
# -----------------------------
model_dir = "models"
os.makedirs(model_dir, exist_ok=True)
joblib.dump(model1, os.path.join(model_dir, "logistic_model.joblib"))
joblib.dump(s, os.path.join(model_dir, "scaler.joblib"))
joblib.dump(
    {
        "job_role": le_job_role,
        "certifications": le_certifications,
        "education": le_education,
        "recruiter_decision": le_recruiter_decision,
    },
    os.path.join(model_dir, "encoders.joblib"),
)
print("Saved model artifacts to models/.")
