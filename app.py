"""
Aide au diagnostic de pneumonie sur radiographie thoracique.
Projet de Machine Learning (Bachelor 3) : Samna Na-Allah Abdoul-Kader.
Modèle : SVM (PCA à 100 composantes) sur des features HOG + LBP + histogramme d'intensité.
Outil pédagogique : il ne remplace pas l'avis d'un médecin.
"""
import os
import numpy as np
import cv2
import joblib
import gradio as gr
from skimage.feature import hog, local_binary_pattern
from sklearn.neighbors import NearestNeighbors

# ---------- Paramètres : STRICTEMENT identiques au notebook ----------
IMG_SIZE = 64
CLASSES = ["normal", "bacterial", "viral"]
NOMS_FR = {"normal": "Normale",
           "bacterial": "Pneumonie bactérienne",
           "viral": "Pneumonie virale"}
LBP_P, LBP_R, LBP_BINS, GRID = 8, 1, 10, 4
HIST_BINS = 32


# ---------- Extraction des features : mêmes fonctions que dans le notebook ----------
def extract_hog(img_float):
    return hog(img_float, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)


def extract_lbp(img_uint8):
    lbp = local_binary_pattern(img_uint8, P=LBP_P, R=LBP_R, method="uniform")
    h, w = lbp.shape
    feats = []
    for i in range(GRID):
        for j in range(GRID):
            zone = lbp[i*h//GRID:(i+1)*h//GRID, j*w//GRID:(j+1)*w//GRID]
            hist, _ = np.histogram(zone, bins=LBP_BINS, range=(0, LBP_BINS))
            feats.append(hist / hist.sum())
    return np.concatenate(feats)


def extract_hist(img_uint8):
    hist, _ = np.histogram(img_uint8, bins=HIST_BINS, range=(0, 256))
    return hist / hist.sum()


def extract_features(img_uint8):
    img_float = img_uint8.astype(np.float32) / 255.0
    return np.concatenate([extract_hog(img_float),
                           extract_lbp(img_uint8),
                           extract_hist(img_uint8)]).astype(np.float32)


# ---------- Chargement du modèle et des radios d'entraînement (une seule fois, au démarrage) ----------
model = joblib.load("best_model.joblib")
data = np.load("app_data.npz")
emb_train, thumbs, labels_train = data["emb"], data["thumbs"], data["labels"]
knn = NearestNeighbors(n_neighbors=6).fit(emb_train)


def preprocess(image):
    """Image reçue (couleur ou gris, n'importe quelle taille) -> gris 64x64 en entiers 0-255."""
    if image.ndim == 3:
        image = image[:, :, :3]                          # enlève la transparence éventuelle
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    image = image.astype(np.uint8)
    return cv2.resize(image, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def predict(image):
    if image is None:
        return None, []
    img = preprocess(image)
    x = extract_features(img).reshape(1, -1)

    # 1) Classe prédite et probabilités
    proba = model.predict_proba(x)[0]
    result = {NOMS_FR[c]: float(p) for c, p in zip(CLASSES, proba)}

    # 2) Les 6 radios d'entraînement les plus proches (dans l'espace scaler + PCA du modèle)
    emb = model[:-1].transform(x)
    dist, idx = knn.kneighbors(emb)
    gallery = []
    for d, i in zip(dist[0], idx[0]):
        thumb = cv2.resize(thumbs[i], (128, 128), interpolation=cv2.INTER_NEAREST)
        thumb = cv2.cvtColor(thumb, cv2.COLOR_GRAY2RGB)
        gallery.append((thumb, f"{NOMS_FR[CLASSES[labels_train[i]]]} (distance {d:.1f})"))
    return result, gallery


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Radiographie thoracique (vue de face)"),
    outputs=[
        gr.Label(num_top_classes=3, label="Prédiction du modèle"),
        gr.Gallery(label="Les 6 radios d'entraînement les plus proches", columns=3),
    ],
    title="🩻 Aide au diagnostic de pneumonie",
    description=(
        "Déposez une radiographie thoracique. Le modèle (SVM sur des features HOG, LBP et "
        "histogramme) indique s'il voit une radio **normale**, une **pneumonie bactérienne** "
        "ou une **pneumonie virale**, avec la probabilité de chaque classe, et affiche les radios "
        "d'entraînement les plus ressemblantes.\n\n"
        "⚠️ **Outil pédagogique d'aide à la décision : il ne remplace pas l'avis d'un médecin.** "
        "Il détecte bien la présence d'une pneumonie, mais confond souvent bactérienne et virale."
         "Le 4ᵉ exemple est un **cas difficile** : une pneumonie virale que le modèle prend pour "
        "une pneumonie bactérienne."
    ),
        examples=[["exemple_normale.png"], ["exemple_bacterienne.png"],
              ["exemple_virale.png"], ["exemple_cas_difficile.png"]],
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
