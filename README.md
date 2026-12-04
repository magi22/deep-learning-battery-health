# Prédiction de l'état de santé d'une batterie (SoH) par réseau LSTM

Un réseau de neurones récurrent (LSTM) qui estime le **SoH (State of Health, état de santé)** d'une batterie lithium-ion à partir de mesures prises pendant sa décharge, avec une application Streamlit pour tout piloter depuis le navigateur.

![Aperçu de l'application : chargement et vérification de la base](docs/application-apercu.png)

## Ce que fait le projet

- Charge une base de mesures de batteries (le fichier fourni, ou un CSV importé) et en vérifie la structure : colonnes, valeurs manquantes, nombre de mesures par cycle.
- Explore les données : évolution du SoH au fil des cycles et allure d'un cycle de décharge.
- Découpe les mesures en **fenêtres glissantes** (une séquence de mesures consécutives par cycle) pour alimenter le réseau.
- Sépare les données **par batterie** en entraînement, validation et test, afin d'éviter toute fuite de données entre les ensembles.
- Entraîne un modèle **LSTM** de régression avec arrêt anticipé, réglable depuis la barre latérale (fenêtre, époques, taille de lot, taux d'apprentissage, patience).
- Évalue le modèle (MAE, RMSE, R²), le compare à une base de référence (la moyenne du SoH d'entraînement) et permet de télécharger les prédictions en CSV.

## Données et modèle

**Données** : `battery_health_dataset.csv`, 29 180 mesures, 24 batteries (identifiants `B00xx`), 1 459 cycles, 20 mesures par cycle. Colonnes : `Voltage_measured` (tension), `Current_measured` (courant), `Temperature_measured` (température), `SoC` (niveau de charge), `cycle_number` (numéro du cycle), `battery_id` et `SoH` (la cible, constante sur un cycle).

**Découpage** : par batterie, 16 pour l'entraînement, 4 pour la validation, 4 pour le test. Les variables et la cible sont normalisées (`StandardScaler`) en ajustant uniquement sur l'entraînement.

**Modèle** (Keras) :

| Couche | Détail |
|---|---|
| Entrée | fenêtre de 10 mesures (réglable) × 5 variables |
| LSTM | 32 unités, séquence complète renvoyée |
| LSTM | 16 unités |
| Dropout | 0,2 |
| Dense | 1 sortie : le SoH prédit |

Perte : erreur quadratique moyenne ; optimiseur : Adam.

Le dépôt ne contient pas de résultats chiffrés publiés : les métriques s'affichent à chaque entraînement, dans l'application ou dans le notebook.

![Séparation entraînement / validation / test par batterie](docs/application-separation.png)

## Outils

Python 3.11 · TensorFlow / Keras · scikit-learn · pandas · NumPy · Matplotlib · Streamlit

## Lancer le projet

```bash
pip install -r requirements.txt
streamlit run app.py
```

Le notebook `Projet_Batteries.ipynb` (et son export `projet_batteries.py`) reprend la même démarche, étape par étape. Le dossier `.devcontainer/` permet aussi de l'ouvrir dans un environnement GitHub Codespaces.

## Structure

```
app.py                       application Streamlit
Projet_Batteries.ipynb       notebook de travail
projet_batteries.py          export du notebook en script
battery_health_dataset.csv   base de mesures
requirements.txt             dépendances
docs/                        captures de l'application
Guide_pratique_deep_learning.docx, Projet_deeplearning.docx   documents du cours
.devcontainer/               configuration Codespaces
```

---

Projet de Mario-Giovani ADUAYI-AKUE (Phlorisse) — [GitHub](https://github.com/magi22) · [LinkedIn](https://www.linkedin.com/in/phlorisse)

<details>
<summary>English</summary>

**Battery state-of-health (SoH) prediction with an LSTM.** The project predicts a lithium-ion battery's SoH from discharge measurements (voltage, current, temperature, state of charge, cycle number). A Streamlit app loads and checks the dataset (29,180 rows, 24 batteries), builds sliding windows, splits train/validation/test by battery to avoid data leakage, trains a two-layer LSTM (32 then 16 units, dropout 0.2, Dense output) with early stopping, reports MAE, RMSE and R² against a mean-value baseline, and exports predictions as CSV. Stack: Python 3.11, TensorFlow/Keras, scikit-learn, pandas, Streamlit. Run with `pip install -r requirements.txt` then `streamlit run app.py`.

</details>
