
import sys
import os
import json
import cv2
import numpy as np

VALORES_SOLES = {
    "10_centimos": 0.10,
    "50_centimos": 0.50,
    "1_sol": 1.00,
    "2_soles": 2.00,
    "empty": 0.00
}

puntos_clic = []


def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(puntos_clic) < 4:
        puntos_clic.append([x, y])
        img_copia = param.copy()

        for i, pt in enumerate(puntos_clic):
            cv2.circle(img_copia, tuple(pt), 8, (0, 255, 0), -1)
            cv2.putText(
                img_copia, str(i + 1),
                (pt[0] + 10, pt[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

        cv2.imshow(
            "Selecciona 4 esquinas (Enter para predecir)",
            img_copia
        )


def main():

    if len(sys.argv) < 2:
        print("Uso: python predecir_monedas.py <ruta_imagen>")
        sys.exit(1)

    ruta_img = sys.argv[1]
    img = cv2.imread(ruta_img)

    if img is None:
        print(f"Error: No se pudo abrir la imagen {ruta_img}")
        sys.exit(1)

    with open("salida_ml/modelo_monedas.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    clases = meta["classes"]
    filas = meta["filas"]
    columnas = meta["columnas"]

    svm = cv2.ml.SVM_load("salida_ml/modelo_monedas.yml")

    hog = cv2.HOGDescriptor(
        (64, 64), (16, 16), (8, 8), (8, 8), 9
    )

    escala = 1000 / max(img.shape[:2])
    img_vis = cv2.resize(img, (0, 0), fx=escala, fy=escala)

    global puntos_clic

    while True:
        puntos_clic = []

        cv2.imshow(
            "Selecciona 4 esquinas (Enter para predecir)",
            img_vis
        )

        cv2.setMouseCallback(
            "Selecciona 4 esquinas (Enter para predecir)",
            click_event,
            img_vis
        )

        tecla = cv2.waitKey(0) & 0xFF

        if tecla in (13, 32) and len(puntos_clic) == 4:
            break

        elif tecla == 27:
            cv2.destroyAllWindows()
            return

    cv2.destroyAllWindows()

    ancho_rect, alto_rect = 600, 450

    pts_orig = np.array(
        puntos_clic, dtype=np.float32
    ) / escala

    pts_dest = np.array([
        [0, 0],
        [ancho_rect, 0],
        [ancho_rect, alto_rect],
        [0, alto_rect]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(pts_orig, pts_dest)

    rectificada = cv2.warpPerspective(
        img, M, (ancho_rect, alto_rect)
    )

    anotada = rectificada.copy()

    alto_celda = alto_rect // filas
    ancho_celda = ancho_rect // columnas

    total_soles = 0.0
    conteo = {c: 0 for c in clases}

    print("\n=== Predicciones por posición ===")

    idx = 1

    for r in range(filas):
        for c in range(columnas):

            y1, y2 = r * alto_celda, (r + 1) * alto_celda
            x1, x2 = c * ancho_celda, (c + 1) * ancho_celda

            recorte = rectificada[y1:y2, x1:x2]

            gray = cv2.cvtColor(
                recorte, cv2.COLOR_BGR2GRAY
            )

            resized = cv2.resize(
                gray, (64, 64),
                interpolation=cv2.INTER_AREA
            )

            desc = hog.compute(resized).reshape(
                1, -1
            ).astype(np.float32)

            _, pred = svm.predict(desc)

            clase_pred = clases[int(pred[0, 0])]

            valor = VALORES_SOLES.get(clase_pred, 0.0)

            total_soles += valor
            conteo[clase_pred] += 1

            print(
                f"Posición {idx:02d}: "
                f"{clase_pred:12s} (S/ {valor:.2f})"
            )

            cv2.rectangle(
                anotada,
                (x1, y1),
                (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                anotada,
                clase_pred,
                (x1 + 8, y1 + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 0, 255), 2
            )

            idx += 1

    os.makedirs("salida_ml", exist_ok=True)

    cv2.imwrite(
        "salida_ml/prediccion_monedas.png",
        anotada
    )

    print("\n=== Resumen de Conteo ===")

    for k, v in conteo.items():

        if k == "empty":
            print(f"  - Espacios vacíos: {v}")

        else:
            print(
                f"  - {k:12s}: {v} monedas "
                f"(S/ {v * VALORES_SOLES[k]:.2f})"
            )

    print(f"\nTOTAL EN EFECTIVO: S/ {total_soles:.2f}")

    print(
        "\nImagen guardada en: "
        "salida_ml/prediccion_monedas.png"
    )


if __name__ == "__main__":
    main()
