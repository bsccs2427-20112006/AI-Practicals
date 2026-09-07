# T101 RAJDEEP M PARAB
# Practical 2: K-Nearest Neighbors (K-NN)
# Problem: Classify NFL players into position groups
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# 1. Load dataset
df = pd.read_excel(
    "NFL Offensive Player stats, 1999-2013.xlsx",
    sheet_name="1999-2013 data"
)

# 2. Select features
features = [
    "Age", "Height (inches)", "Weight",
    "Yds", "Yds.1", "Yds.2", "FantPt"
]

# 3. Select four position groups
positions = ["QB", "RB", "WR", "TE"]
data = df[features + ["FantPos"]].copy()
data = data[data["FantPos"].isin(positions)]
data = data.dropna()
X = data[features]
y = data["FantPos"]

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Train K-NN
k = 5
model = KNeighborsClassifier(n_neighbors=k)
model.fit(X_train_scaled, y_train)

# 7. Prediction
y_pred = model.predict(X_test_scaled)

# 8. Evaluation
accuracy = accuracy_score(y_test, y_pred)
print(" K-NEAREST NEIGHBORS ")
print("Problem: NFL Position Classification")
print("Dataset:", len(data), "records")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("K value:", k)
print("Accuracy: {:.2f}%".format(accuracy * 100))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 9. Confusion matrix graph
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred,
    cmap="Greens",
    values_format="d"
)
plt.title("K-NN Confusion Matrix")
plt.tight_layout()
plt.savefig("knn_confusion_matrix.png")
plt.show()

# 10. Compare different K values
k_values = range(1, 16)
accuracies = []
for k_value in k_values:
    knn = KNeighborsClassifier(n_neighbors=k_value)
    knn.fit(X_train_scaled, y_train)
    pred = knn.predict(X_test_scaled)
    accuracies.append(accuracy_score(y_test, pred))
best_k = list(k_values)[accuracies.index(max(accuracies))]

print("\nAccuracy for different K values:")
for k_value, acc in zip(k_values, accuracies):
    print("K =", k_value, "Accuracy = {:.2f}%".format(acc * 100))
print("\nBest K:", best_k)

# 11. Accuracy graph
plt.figure(figsize=(8, 5))
plt.plot(k_values, accuracies, marker="o")
plt.xlabel("K Value")
plt.ylabel("Accuracy")
plt.title("K-NN Accuracy for Different K Values")
plt.xticks(list(k_values))
plt.grid(True)
plt.tight_layout()
plt.savefig("knn_accuracy_vs_k.png")
plt.show()
