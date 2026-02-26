import numpy as np
import joblib

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


print("Laddar MNIST")
mnist = fetch_openml("mnist_784", version=1, cache=True, as_frame=False)

X = mnist["data"]
y = mnist["target"].astype(int)

print("Delar upp data")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


print("Tränar Random Forest")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)

print(f"Random Forest Accuracy: {rf_accuracy:.4f}")



print("Tränar SVC")
svc_model = SVC(kernel="rbf", probability=True, random_state=42)
svc_model.fit(X_train, y_train)

svc_pred = svc_model.predict(X_test)
svc_accuracy = accuracy_score(y_test, svc_pred)

print(f"SVC Accuracy: {svc_accuracy:.4f}")



if rf_accuracy > svc_accuracy:
    best_model = rf_model
    print("Random Forest valdes som bästa modell.")
else:
    best_model = svc_model
    print("SVC valdes som bästa modell.")

joblib.dump(best_model, "mnist_model.pkl")
print("Bästa modellen sparad som mnist_model.pkl")