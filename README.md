# MNIST FGSM Adversarial Attack

Projet de démonstration de l'attaque **FGSM** (*Fast Gradient Sign Method*) sur le dataset **MNIST**.

Le but est de montrer qu'un réseau de neurones peut reconnaître correctement des chiffres manuscrits, puis être trompé par de petites perturbations calculées à partir du gradient de l'erreur.

## Ce Que Le Projet Montre

Un modèle CNN est entraîné sur MNIST pour classer des chiffres de `0` à `9`.
Ensuite, on crée des images adversariales avec la formule :

```text
x_adv = x + epsilon * sign(gradient)
```

Plus `epsilon` augmente, plus la perturbation est forte. L'image reste souvent reconnaissable par un humain, mais le modèle se trompe de plus en plus.

## Structure Du Projet

```text
work_mleh/
├── README.md
├── requirements.txt
├── data/
│   └── mnist.npz
├── models/
│   └── mnist_model.h5
├── results/
│   ├── accuracy_curve.png
│   └── fgsm_results.png
├── scripts/
│   ├── attack.py
│   └── train.py
├── src/
│   └── mleh_fgsm/
│       ├── attack.py
│       ├── config.py
│       ├── data.py
│       ├── model.py
│       └── train.py
└── docs/
    ├── recap_comprendre_mleh.md
    ├── sujetmleh_fr.md
    └── assets/
```

## Installation

Prérequis :

- Python `3.10` recommandé
- `pip`

Depuis la racine du projet :

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Sur Windows PowerShell :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Lancer Directement L'attaque

Le dépôt contient déjà :

- le dataset MNIST dans `data/mnist.npz`
- un modèle entraîné dans `models/mnist_model.h5`

Donc il est possible de lancer directement :

```bash
python scripts/attack.py
```

Les résultats seront écrits dans :

```text
results/fgsm_results.png
results/accuracy_curve.png
```

Pour tester rapidement sur moins d'images :

```bash
python scripts/attack.py --num-samples 20
```

## Réentraîner Le Modèle

Si vous voulez régénérer le modèle depuis zéro :

```bash
python scripts/train.py
```

Le fichier suivant sera remplacé :

```text
models/mnist_model.h5
```

Par défaut, l'entraînement dure `3` epochs. Pour changer :

```bash
python scripts/train.py --epochs 5
```

## Options Utiles

Changer le nombre d'images utilisées pour l'évaluation :

```bash
python scripts/attack.py --num-samples 100
```

Changer les valeurs de `epsilon` :

```bash
python scripts/attack.py --epsilons 0 0.05 0.1 0.2 0.3
```

Choisir une autre image à afficher :

```bash
python scripts/attack.py --sample-index 12
```

## Résultats Attendus

Sur une exécution avec `100` images, on obtient typiquement :

```text
epsilon=0.00 accuracy=1.0000
epsilon=0.01 accuracy=0.9900
epsilon=0.10 accuracy=0.9300
epsilon=0.15 accuracy=0.7900
epsilon=0.20 accuracy=0.5500
epsilon=0.25 accuracy=0.2800
epsilon=0.30 accuracy=0.1200
```

Ces valeurs peuvent changer légèrement selon le modèle entraîné et les images choisies.

## Comment Lire Les Résultats

`results/fgsm_results.png` montre une même image modifiée avec plusieurs valeurs de `epsilon`.

`results/accuracy_curve.png` montre la chute de précision du modèle quand `epsilon` augmente.

Interprétation :

- `epsilon = 0` : image normale, sans attaque.
- `epsilon` petit : perturbation faible, souvent presque invisible.
- `epsilon` grand : le modèle est beaucoup plus trompé.

## Explication Courte De FGSM

Le réseau calcule une erreur appelée `loss`.
Avec TensorFlow, on calcule ensuite le gradient de cette erreur par rapport aux pixels de l'image.

Le gradient répond à la question :

```text
Dans quel sens faut-il modifier chaque pixel pour augmenter l'erreur ?
```

FGSM garde seulement le signe du gradient :

- `+1` : augmenter ce pixel
- `-1` : diminuer ce pixel

Puis on applique une petite modification contrôlée par `epsilon`.

## Partager Sur GitHub

Créer un nouveau dépôt vide sur GitHub, puis depuis ce dossier :

```bash
git remote add origin https://github.com/VOTRE_USER/NOM_DU_REPO.git
git push -u origin main
```

Pour récupérer le projet sur une autre machine :

```bash
git clone https://github.com/VOTRE_USER/NOM_DU_REPO.git
cd NOM_DU_REPO
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/attack.py
```

## Problèmes Fréquents

Si TensorFlow affiche un message sur CUDA ou le GPU :

```text
Could not find cuda drivers on your machine, GPU will not be used.
```

Ce n'est pas bloquant. Le code tourne sur CPU.

Si `python3.10` n'existe pas :

```bash
python --version
```

Puis utilisez la commande Python disponible sur votre machine.

Si `matplotlib` pose problème sur un serveur sans interface graphique :

```bash
MPLBACKEND=Agg python scripts/attack.py
```

