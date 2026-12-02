import os
import json
import cv2
import numpy as np

FILAS = 3
COLUMNAS = 4
ANCHO_RECT = 600
ALTO_RECT = 450

puntos_clic = []

def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(puntos_clic) < 4:
        puntos_clic.append([x, y])
        img_copia = param.copy()
        for i, pt in enumerate(puntos_clic):
            cv2.circle(img_copia, tuple(pt), 8, (0, 255, 0), -1)
            cv2.putText(img_copia, str(i + 1), (pt[0] + 10, pt[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Selecciona 4 esquinas (Enter para confirmar, R para repetir)", img_copia)

def procesar_particion(particion):
    ruta_imgs = f"dataset/{particion}/images"
    ruta_lbls = f"dataset/{particion}/labels"
    salida_crops = f"dataset/{particion}/crops"
    os.makedirs(salida_crops, exist_ok=True)

    archivos = sorted([f for f in os.listdir(ruta_imgs) if f.lower().endswith((".jpg", ".jpeg", ".png"))])

    for archivo in archivos:
        base = os.path.splitext(archivo)[0]
        ruta_json = os.path.join(ruta_lbls, f"{base}.json")
        if not os.path.exists(ruta_json):
            print(f"[SALTAR] Falta {ruta_json}")
            continue

        with open(ruta_json, "r", encoding="utf-8") as f:
            etiquetas = json.load(f)["slots"]

        img = cv2.imread(os.path.join(ruta_imgs, archivo))
        # Redimensionar solo para visualizar cómodo en pantalla
        escala = 1000 / max(img.shape[:2])
        img_vis = cv2.resize(img, (0, 0), fx=escala, fy=escala)

        global puntos_clic
        while True:
            puntos_clic = []
            cv2.imshow("Selecciona 4 esquinas (Enter para confirmar, R para repetir)", img_vis)
            cv2.setMouseCallback("Selecciona 4 esquinas (Enter para confirmar, R para repetir)", click_event, img_vis)
            tecla = cv2.waitKey(0) & 0xFF
            if tecla in (13, 32) and len(puntos_clic) == 4:  # Enter o Espacio
                break
            elif tecla == 27:  # ESC
                cv2.destroyAllWindows()
                return

        cv2.destroyAllWindows()

        # Escalar puntos a resolución original y aplicar homografía
        pts_orig = np.array(puntos_clic, dtype=np.float32) / escala
        pts_dest = np.array([[0, 0], [ANCHO_RECT, 0], [ANCHO_RECT, ALTO_RECT], [0, ALTO_RECT]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(pts_orig, pts_dest)
        rectificada = cv2.warpPerspective(img, M, (ANCHO_RECT, ALTO_RECT))

        alto_celda = ALTO_RECT // FILAS
        ancho_celda = ANCHO_RECT // COLUMNAS

        idx = 0
        for r in range(FILAS):
            for c in range(COLUMNAS):
                clase = etiquetas[idx]
                carpeta_clase = os.path.join(salida_crops, clase)
                os.makedirs(carpeta_clase, exist_ok=True)
                recorte = rectificada[r*alto_celda:(r+1)*alto_celda, c*ancho_celda:(c+1)*ancho_celda]
                cv2.imwrite(os.path.join(carpeta_clase, f"{base}_pos{idx+1:02d}.jpg"), recorte)
                idx += 1

        print(f"[OK] {particion}/{archivo} -> {FILAS * COLUMNAS} recortes generados.")

if __name__ == "__main__":
    print("=== Procesando TRAIN ===")
    procesar_particion("train")
    print("=== Procesando TEST ===")
    procesar_particion("test")