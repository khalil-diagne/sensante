
import joblib  # pour sauvegarder et charger les modèles
import os # pour manipuler les fichiers et dossiers
from sklearn.metrics import confusion_matrix, classification_report # pour la matrice de confusion
import matplotlib.pyplot as plt # pour les graphiques
import seaborn as sns # pour les graphiques
from sklearn.metrics import accuracy_score # pour calculer la précision du modèle
from sklearn.ensemble import RandomForestClassifier # notre modèle de prédiction
from sklearn.model_selection import train_test_split # pour séparer les données en entraînement et test
from sklearn.preprocessing import LabelEncoder # pour encoder les variables catégoriques

import pandas as pd # pour manipuler les données
import numpy as np # pour les calculs numériques

# Charger le dataset
#
df = pd.read_csv("../data/patients_dakar.csv")

# Vérifier les dimensions
print(f"Dataset : {df.shape[0]} patients, {df.shape[1]} colonnes")

# Afficher les colonnes
print(f"\nColonnes : {list(df.columns)}")

# Compter les diagnostics
print(f"\nDiagnostics :\n{df['diagnostic'].value_counts()}")

# Encoder les variables catégoriques en nombres pour que le modèle puisse les comprendre.
# Le modèle ne comprend que des nombres !
le_sexe = LabelEncoder()
le_region = LabelEncoder()

df['sexe_encoded'] = le_sexe.fit_transform(df['sexe'])
df['region_encoded'] = le_region.fit_transform(df['region'])

# Définir les features (X) et la cible (y)
feature_cols = [
    'age', 'sexe_encoded', 'temperature', 'tension_sys',
    'toux', 'fatigue', 'maux_tete', 'region_encoded'
]
X = df[feature_cols]
y = df['diagnostic']

print(f"Features : {X.shape}")   # ex: (500, 8)
print(f"Cible : {y.shape}")      # ex: (500,)



# Séparer le dataset en deux parties : entraînement (80%) et test (20%) pour évaluer les performances du modèle sur des données qu'il n'a jamais vues.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,       # 20% des données pour le test
    random_state=42,     # graine aléatoire pour reproduire les mêmes résultats
    stratify=y           # garder les mêmes proportions de diagnostics dans train et test
)

# Afficher le nombre de patients dans chaque sous-ensemble
print(f"Entrainement : {X_train.shape[0]} patients")
print(f"Test : {X_test.shape[0]} patients")




# Créer le modèle Random Forest qui va être notre "cerveau" pour faire les prédictions. le Random Forest permet de combiner plusieurs arbres de décision pour améliorer la précision et éviter le surapprentissage.
model = RandomForestClassifier(
    n_estimators=100,   # 100 arbres de décision
    random_state=42     # reproductibilité des résultats
)

# Entraîner le modèle sur les données d'entraînement
# Le modèle va apprendre à associer les features (X_train) avec les diagnostics (y_train)
model.fit(X_train, y_train)

print("Modèle entraîné !")
print(f"Nombre d'arbres : {model.n_estimators}")
print(f"Nombre de features : {model.n_features_in_}")
print(f"Classes : {list(model.classes_)}")



 #Predire sur les donnees de test
 # Le modèle va utiliser ce qu'il a appris pour deviner les diagnostics des patients du test
y_pred = model.predict(X_test)
# Comparer les 10 premieres predictions avec la realite
comparison = pd.DataFrame({
'Vrai diagnostic': y_test.values[:10],
'Prediction': y_pred[:10]
})
print(comparison)

# Calculer la précision du modèle : le pourcentage de diagnostics correctement prédits
accuracy = accuracy_score(y_test, y_pred)
print(f"Précision du modèle : {accuracy:.2%}")





# Matrice de confusion
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
print("Matrice de confusion :")
print(cm)

# Rapport de classification
print("\nRapport de classification :")
print(classification_report(y_test, y_pred))


# Visualiser avec seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
xticklabels=model.classes_,
yticklabels=model.classes_)
plt.xlabel('Prediction du modele')
plt.ylabel('Vrai diagnostic')
plt.title('Matrice de confusion- SenSante')
plt.tight_layout()
plt.savefig('../figures/confusion_matrix.png', dpi=150)
plt.show()
print("Figure sauvegardee dans figures/confusion_matrix.png")


# Creer le dossier models/ s'il n'existe pas
os.makedirs("../models", exist_ok=True)
# Serialiser le modele
joblib.dump(model, "../models/model.pkl")
# Verifier la taille du fichier
size = os.path.getsize("../models/model.pkl")
print(f"Modele sauvegarde : ../models/model.pkl")
print(f"Taille : {size / 1024:.1f} Ko")


# Sauvegarder les encodeurs (indispensables pour les nouvelles donnees)
joblib.dump(le_sexe, "../models/encoder_sexe.pkl")
joblib.dump(le_region, "../models/encoder_region.pkl")
# Sauvegarder la liste des features (pour reference)
joblib.dump(feature_cols, "../models/feature_cols.pkl")
print("Encodeurs et metadata sauvegardes.")


# Simuler ce que fera l'API en Lab 3 :
# Charger le modele DEPUIS LE FICHIER (pas depuis la memoire)
# Charger le modèle et les encodeurs
model_loaded = joblib.load("../models/model.pkl")
le_sexe_loaded = joblib.load("../models/encoder_sexe.pkl")
le_region_loaded = joblib.load("../models/encoder_region.pkl")

# Vérifier le type du modèle et ses classes
print(f"Modèle rechargé : {type(model_loaded).__name__}")
print(f"Classes : {list(model_loaded.classes_)}")




# --- Charger le modèle et les encodeurs ---
model_loaded = joblib.load("../models/model.pkl")
le_sexe_loaded = joblib.load("../models/encoder_sexe.pkl")
le_region_loaded = joblib.load("../models/encoder_region.pkl")

# --- Nouveau patient ---
nouveau_patient = {
    'age': 28,
    'sexe': 'F',
    'temperature': 39.5,
    'tension_sys': 110,
    'toux': True,
    'fatigue': True,
    'maux_tete': True,
    'region': 'Dakar'
}

# --- Encoder les variables catégoriques ---
sexe_enc = le_sexe_loaded.transform([nouveau_patient['sexe']])[0]
region_enc = le_region_loaded.transform([nouveau_patient['region']])[0]

# --- Préparer le vecteur de features ---
features = [
    nouveau_patient['age'],
    sexe_enc,
    nouveau_patient['temperature'],
    nouveau_patient['tension_sys'],
    int(nouveau_patient['toux']),
    int(nouveau_patient['fatigue']),
    int(nouveau_patient['maux_tete']),
    region_enc
]

# --- Prédire avec le modèle ---
diagnostic = model_loaded.predict([features])[0]
probas = model_loaded.predict_proba([features])[0]
proba_max = probas.max()

# --- Afficher les résultats ---
print("\n--- Résultat du pré-diagnostic ---")
print(f"Patient : {nouveau_patient['sexe']}, {nouveau_patient['age']} ans")
print(f"Diagnostic : {diagnostic}")
print(f"Probabilité : {proba_max:.1%}")

print("\nProbabilités par classe :")
for classe, proba in zip(model_loaded.classes_, probas):
    bar = '#' * int(proba * 30)  # barre proportionnelle à la probabilité
    print(f" {classe:8s} : {proba:.1%} {bar}")
