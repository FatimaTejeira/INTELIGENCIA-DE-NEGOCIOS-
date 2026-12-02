import os
import json
import cv2
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

WIN_SIZE = (64, 64)
hog = cv2.HOGDescriptor(WIN_SIZE, (16, 16), (8, 8), (8, 8), 9)
CLASES = [
    "10_centimos",
    "50_centimos",
    "1_sol",
    "2_soles",
    "empty"
]

def cargar_recortes(particion):
    X, y = [], []
    base = f"dataset/{particion}/crops"
    for idx, clase in enumerate(CLASES):
        carpeta = os.path.join(base, clase)
        if not os.path.isdir(carpeta):
            continue
        for fn in sorted(os.listdir(carpeta)):
            img = cv2.imread(os.path.join(carpeta, fn))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, WIN_SIZE, interpolation=cv2.INTER_AREA)
            X.append(hog.compute(resized).flatten())
            y.append(idx)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

def main():
    os.makedirs("salida_ml", exist_ok=True)
    X_train, y_train = cargar_recortes("train")
    X_test, y_test = cargar_recortes("test")

    print(f"Total recortes -> Train: {len(y_train)} | Test: {len(y_test)}")

    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setC(1.0)
    svm.train(X_train, cv2.ml.ROW_SAMPLE, y_train)

    svm.save("salida_ml/modelo_monedas.yml")
    with open("salida_ml/modelo_monedas.json", "w", encoding="utf-8") as f:
        json.dump({"classes": CLASES, "filas": 3, "columnas": 4}, f, indent=2)

    _, pred_raw = svm.predict(X_test)
    y_pred = pred_raw.flatten().astype(int)

    print(f"\nAccuracy en Test: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=CLASES, zero_division=0))
    print("Matriz de confusión:\n", confusion_matrix(y_test, y_pred))

if __name__ == "__main__":
    main()