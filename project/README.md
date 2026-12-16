# Propagation des fake news et des rumeurs sur Twitter

Projet CRISP-DM sur le jeu de données PHEME (6 425 fils, 9 événements, 4 classes), avec une analyse séparée du jeu Higgs Twitter (555 481 interactions).

**Auteurs :** Mohamed Majdi Soufargi, Rayen Bayouli.  
**Encadrante :** Mme Mariem Gzara (ISIMM).

## En bref

Nous avons voulu savoir ce qu'on peut vraiment apprendre de la propagation d'une rumeur, et surtout ne pas nous raconter d'histoires. Chaque modèle est donc testé sur un événement qu'il n'a jamais vu. Le même modèle affiche 0,82 de macro-F1 sur la véracité avec un découpage aléatoire, puis 0,32 sur un nouvel événement, soit le niveau du hasard (0,333). Ce constat, mesuré et chiffré, est le résultat central du projet.

## Ce qui marche

- **Repérer un style de rumeur** sur des événements jamais vus : AUC de 0,77 (de 0,67 à 0,86 selon l'événement).
- **Des réponses chiffrées aux trois questions de recherche**, avec l'événement contrôlé (tests par événement, correction de Benjamini-Hochberg).
- **Une vue d'ensemble de la diffusion** : cascades, utilisateurs influents, détection d'anomalies, et plus de 550 000 interactions Higgs.
- **Un pipeline propre** : scripts numérotés de 01 à 15, contrôles de validation à chaque étape, aucune information du futur dans les variables, graine fixée.
- **Une application** qui signale et ne juge jamais : la décision reste humaine.

## Résultats principaux (leave-one-event-out)

| Tâche | Résultat |
|---|---|
| Rumeur contre non-rumeur (tweet source) | AUC 0,77 |
| Véracité (True / False / Unverified) | macro-F1 0,32, au niveau du hasard (0,333) |
| Véracité avec un découpage aléatoire | macro-F1 0,82, résultat surestimé |

Le modèle détecte un style de rumeur, pas la fausseté. **Signal, pas verdict : une vérification humaine reste nécessaire.**

## Ce que nous avons essayé pour aller plus loin

Nous ne nous sommes pas arrêtés au premier modèle. Chaque piste a été lancée une fois, dans le même protocole, et rapportée telle quelle, échecs compris.

| Piste | Ce que nous avons fait | Ce que ça donne |
|---|---|---|
| Le modèle apprend-il assez ? | Scores d'entraînement, de découpage aléatoire et hors événement ; courbe d'apprentissage. | 0,971 / 0,925 / 0,767 (rumeur) et 0,947 / 0,817 / 0,318 (véracité) : le modèle apprend très bien les événements vus et généralise mal à un nouvel événement. La courbe se stabilise vers 6 événements d'entraînement. |
| Classes déséquilibrées | Poids de classes, sur-échantillonnage, SMOTE, sous-échantillonnage (dans les plis). | L'AUC ne bouge pas (0,754 à 0,758) ; sans aucune correction, la macro-F1 de la véracité tombe de 0,318 à 0,275. |
| Variables | Chi-deux, L1, numérique seul, texte seul, importance par permutation. | Garder tous les termes est le meilleur choix ; la variable qui compte le plus est la présence de mots de confirmation ou d'actualité. |
| Modèles | Vote, empilement, bagging, forêt, boosting, XGBoost, SVM, réglage imbriqué par événement. | Aucun gain fiable ; pour la véracité, les meilleurs scores (0,331 à 0,345) ne se distinguent pas du hasard. |
| Représentation du texte | Embeddings multilingues figés. | Rumeur : 0,765 contre 0,758 par événement (AUC poolée 0,795 contre 0,767), gain sous le seuil retenu ; véracité : 0,250, sous le hasard (0,333). |

Les scores de véracité restent faibles parce que seulement 9 événements permettent d'apprendre, et que ce qui sépare le vrai du faux ne se généralise pas d'un événement à l'autre. Nous avons préféré le dire avec les chiffres plutôt que de choisir la meilleure configuration après coup. La prochaine piste serait un vrai détecteur de position (stance) sur les réponses.

## Livrables

- **Rapport** : PDF fourni avec le dépôt.
- **Code** : ce dépôt.
- **Guide d'utilisation** : ce fichier.
- **Présentation et démonstration** : dossier `presentations/` (diapositives de 10 à 15 minutes et script de démonstration). La démonstration utilise l'application ci-dessous.

## Installation (Windows, Python 3.14)

Depuis PowerShell, dans le dossier du projet :

```powershell
cd projet_ml\project
pip install -r requirements.txt
pip install imbalanced-learn xgboost torch sentence-transformers
```

## Données (dans `data/raw`)

- **PHEME** : 9 événements, 6 425 threads et 4 classes (True, False, Unverified, Non-rumour). Chaque thread contient un tweet source, ses réponses et l'arbre des réponses.
- **Higgs** : activité horodatée sans étiquette de véracité, avec 555 481 interactions ; pipeline séparé.
- **Variables** : 98 variables calculées sans information du futur. Leur description et les choix de sélection sont présentés dans les sections 6 et 11 du rapport.

## Exécution (depuis le dossier `project`)

```powershell
python notebooks\02_data_collection.py   # une seule fois
python run_all.py --skip 2 14 15         # pipeline principal (01 à 13), environ 30 minutes
python run_all.py --only 14              # expériences complémentaires, environ 1 heure
python run_all.py --only 15              # embeddings (télécharge un modèle d'environ 470 Mo)
streamlit run app\app.py                 # application
```

Pour une seule phase :

```powershell
python run_all.py --only 10
```

La première lecture des JSON est longue (environ 20 minutes, puis 33 pour les métadonnées d'utilisateurs), puis mise en cache dans `data/interim`.

## Structure

| Élément | Contenu |
|---|---|
| `config.py` | Chemins, graine 42, fenêtres, noms des classes |
| `run_all.py` | Lance les scripts numérotés dans l'ordre |
| `src/` | Code du projet |
| `notebooks/` | 01 à 13 : pipeline ; 14 : expériences complémentaires ; 15 : embeddings |
| `app/app.py` | Application Streamlit |
| `models/` | Modèle final |
| `reports/` | Résultats CSV et figures |
| `presentations/` | Diapositives et script de démonstration |

## Application

Trois onglets : tester un tweet, parcourir les threads PHEME, et les limites. Le score indique un style de rumeur et ne dit rien de la véracité.

## Limites

Seulement 9 événements (5 permettent de comparer True et False), des cascades parfois partielles, et des heuristiques simples pour le doute et la confirmation dans les réponses. Le détail est dans le rapport.

## Dépannage

- `ModuleNotFoundError: config` : lancer les scripts de `notebooks/` depuis `project`, pas les modules de `src` directement.
- Pour forcer une relecture des données, supprimer les fichiers de `data/interim`.
- Si `python` n'a pas les bibliothèques, utiliser le chemin complet du bon interpréteur.