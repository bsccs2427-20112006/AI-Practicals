#T101 RAJDEEP M PARAB
# Practical 1: Support Vector Machine (SVM)
# Problem: Classify football players as Goalkeeper or Outfield
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# 1. Load dataset
df = pd.read_csv("fifa18_clean.csv")

# 2. Select features
features = [
    "Age", "Overall", "Sprint speed",
    "GK diving", "GK handling", "GK kicking",
    "GK positioning", "GK reflexes"
]

# 3. Create target
df["PlayerType"] = df["Preferred Positions"].fillna("").apply(
    lambda x: "Goalkeeper" if str(x).strip().startswith("GK") else "Outfield"
)
data = df[features + ["PlayerType"]].dropna()
X = data[features]
y = data["PlayerType"]

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Train SVM model
model = SVC(kernel="rbf", C=1.0, gamma="scale")
model.fit(X_train_scaled, y_train)

# 7. Prediction
y_pred = model.predict(X_test_scaled)

# 8. Evaluation
accuracy = accuracy_score(y_test, y_pred)
print("SUPPORT VECTOR MACHINE")
print("Problem: Goalkeeper vs Outfield Classification")
print("Dataset:", len(data), "records")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Accuracy: {:.2f}%".format(accuracy * 100))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 9. Confusion matrix graph
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred,
    cmap="Blues",
    values_format="d"
)
plt.title("SVM Confusion Matrix")
plt.tight_layout()
plt.savefig("svm_confusion_matrix.png")
plt.show()

# 10. Decision boundary using two features
# Use Overall and GK reflexes for visualization
plot_features = ["Overall", "GK reflexes"]
X_plot = data[plot_features]
y_plot = y.map({"Outfield": 0, "Goalkeeper": 1})
X_plot_scaled = StandardScaler().fit_transform(X_plot)
plot_model = SVC(kernel="linear", C=1.0)
plot_model.fit(X_plot_scaled, y_plot)
x_min, x_max = X_plot_scaled[:, 0].min() - 1, X_plot_scaled[:, 0].max() + 1
y_min, y_max = X_plot_scaled[:, 1].min() - 1, X_plot_scaled[:, 1].max() + 1
xx, yy = __import__("numpy").meshgrid(
    __import__("numpy").arange(x_min, x_max, 0.02),
    __import__("numpy").arange(y_min, y_max, 0.02)
)
Z = plot_model.predict(
    __import__("numpy").c_[xx.ravel(), yy.ravel()]
)
Z = Z.reshape(xx.shape)
plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
plt.scatter(
    X_plot_scaled[:, 0],
    X_plot_scaled[:, 1],
    c=y_plot,
    cmap="coolwarm",
    edgecolors="k",
    s=20
)
plt.xlabel("Overall (Standardized)")
plt.ylabel("GK Reflexes (Standardized)")
plt.title("SVM Decision Boundary")
plt.tight_layout()
plt.savefig("svm_decision_boundary.png")
plt.show()
