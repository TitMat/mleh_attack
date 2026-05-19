# Récapitulatif : Comprendre les Exemples Adversaires (Session du 16 Mai 2026)

Ce document résume les concepts clés abordés pour comprendre l'article d'Ian Goodfellow sur les attaques adverses.

## 1. Le Concept de Base : Panda vs Gibbon
Une IA ne voit pas une image, elle voit un **tableau de chiffres** (pixels). En faisant des calculs sur ces chiffres, elle attribue un score à chaque catégorie.
*   **Attaque adverse :** Modifier l'image de façon invisible pour l'œil humain, mais de manière à ce que les calculs de l'IA donnent un score énorme à une mauvaise catégorie (ex: transformer un Panda en Gibbon).

## 2. L'Analogie du Panneau de Contrôle
Pour imager le calcul :
*   Chaque pixel est un **curseur** sur un tableau de bord géant (784 curseurs pour une petite image).
*   Il y a un écran qui affiche le **Score d'Erreur**.
*   Le but de l'attaquant est de faire monter ce score d'erreur le plus vite possible sans que les changements sur les curseurs ne se voient.

## 3. Le Gradient : La Boussole du Pirate
Le **Gradient** est l'outil mathématique qui répond à la question : *"Pour chaque curseur, si je le monte ou le baisse, de combien l'erreur va-t-elle changer ?"*
*   C'est une **pente** calculée pour **chaque pixel individuellement**.
*   On utilise le code de l'IA "à l'envers" (Rétropropagation) pour que l'IA nous donne elle-même la liste des pixels à modifier.

## 4. La Méthode FGSM (Fast Gradient Sign Method)
C'est la méthode rapide inventée par Goodfellow :
1.  On demande à l'IA la direction de l'erreur pour chaque pixel (le Gradient).
2.  On ne garde que le **Signe** (+ ou -) pour savoir s'il faut monter ou baisser le pixel.
3.  On applique un tout petit changement (**Epsilon $\epsilon$**) dans cette direction sur **TOUS** les pixels en même temps.
4.  **Résultat :** Les millions de micro-changements s'additionnent. Pour l'humain, l'image est identique. Pour l'IA, le score de l'erreur explose.

## 5. Pourquoi ça marche ? (La Linéarité)
L'IA n'est pas "cassée", elle est **trop scolaire**. Elle additionne bêtement les signaux des pixels. En coordonnant des milliers de pixels pour tricher ensemble, on sature ses calculs et on la force à prendre une décision absurde avec une certitude totale.

---
*Ce document sert de base pour l'implémentation pratique de l'attaque FGSM.*

## 6. Résultats de l'Implémentation (Session du 19 Mai 2026)
Nous avons implémenté l'attaque FGSM sur le jeu de données MNIST en utilisant TensorFlow.

**Configuration :**
- **Modèle :** CNN simple (2 couches de convolution, 1 couche dense).
- **Précision initiale :** ~99% sur l'ensemble de test.
- **Attaque :** Fast Gradient Sign Method (FGSM).

**Impact de l'Epsilon ($\epsilon$) sur la Précision :**
| Epsilon ($\epsilon$) | Précision (sur 100 échantillons) |
| :--- | :--- |
| 0 (Propre) | 98% |
| 0.01 | 98% |
| 0.10 | 83% |
| 0.15 | 70% |
| 0.20 | 50% |
| 0.25 | 23% |
| 0.30 | 15% |

**Observations :**
- À $\epsilon = 0.1$, la précision commence à chuter significativement (83%) alors que la perturbation est presque invisible.
- À $\epsilon = 0.25$, le modèle est totalement désorienté (23% de précision), alors que l'œil humain reconnaît encore très facilement les chiffres.
- Les fichiers `fgsm_results.png` et `accuracy_curve.png` illustrent visuellement cette dégradation.

## Pistes pour la prochaine fois
1. **Stratégies de Défense :** Étudier l'entraînement adverse (Adversarial Training) : comment inclure des exemples piégés dans l'apprentissage pour rendre l'IA plus robuste.
2. **Exploration des Attaques Itératives :** Voir comment des attaques plus lentes mais plus précises (comme PGD) fonctionnent par rapport au FGSM.
3. **Robustesse Certifiée :** Introduction aux méthodes qui garantissent qu'aucune petite perturbation ne peut changer la prédiction.
