
import pandas as pd
import numpy as np

# XGBoost
from xgboost import XGBClassifier

# Train test split
from sklearn.model_selection import train_test_split

# Feature scaling
from sklearn.preprocessing import StandardScaler

# Handle class imbalance
from imblearn.over_sampling import SMOTE

# Evaluation
from sklearn.metrics import classification_report, accuracy_score

# Save model
import joblib

# ===============================
# Load Dataset
# ===============================

# path = r'D:\project_14-03-26\diabeticdistresslevel-main-14-03-26\diabeticdistresslevel-main\myapp\randomforest_dataset.csv'
path = r"C:\Users\pvjal\Downloads\diabetes_balanced_high_quality_dataset.csv"


df = pd.read_csv(path)

# ===============================
# Feature List
# ===============================

features = [
    'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke',
    'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
    'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
    'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income'
]

X = df[features]

# Target variable
y = df['Diabetes_012']   # 0=Low,1=Moderate,2=High

# ===============================
# Train Test Split
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
# stratify=y: Ensures the percentage of each class is the same in both train and test sets.
    stratify=y
)

# ===============================
# Feature Scaling
# ===============================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ===============================
# Handle Class Imbalance
# ===============================

smote = SMOTE(random_state=42)

X_train, y_train = smote.fit_resample(X_train, y_train)

# ===============================
# XGBoost Model (Tuned)
# ===============================



model = XGBClassifier(
    # the model will build 500 individual trees.
    n_estimators=500,
    # Each tree can grow 8 levels deep. Deeper trees catch more complex patterns but can "overfit"
    #  (memorize the data instead of learning it).
    max_depth=8,
    # This is quite high (usually 0.01 to 0.3 is standard). It determines how much weight each new
    # tree adds to the final prediction.
    learning_rate=1.0,
    # Every tree uses a random 90% of the data
    subsample=0.9,
    # This tells XGBoost to randomly select 90% of your features (columns) whenever it starts building a new tree.
    colsample_bytree=0.9,
    # This is a "complexity penalty." It specifies the minimum loss reduction required to make a further partition
    # (split) on a leaf node of the tree.
    gamma=0.1,
    # This defines the minimum "weight" (sum of instance weight) required in a child node.
    min_child_weight=3,
    # This tells the model it is a multiclass problem and to output the probability for each class.
    objective='multi:softprob',
    # This is a structural requirement. It tells XGBoost exactly how many distinct categories it needs to predict.
    num_class=3,
    # Uses "Log Loss" to measure how far off the predictions are from the actual values during training.
    eval_metric='mlogloss',
    random_state=42
)




# ===============================
# Train Model
# ===============================

model.fit(X_train, y_train)

# ===============================
# Prediction
# ===============================

y_pred = model.predict(X_test)

# ===============================
# Evaluation
# ===============================

accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("Model Evaluation")
print("==============================")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ===============================
# Save Model + Scaler
# ===============================

save_path = r'D:\pgs4projectseminar\project\diabeticdistresslevel-main\myapp\diabetes_xgb_model.pkl'

joblib.dump({
    "model": model,
    "scaler": scaler
}, save_path)

print(f"\nModel saved successfully to {save_path}")
