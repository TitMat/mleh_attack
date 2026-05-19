# MNIST FGSM Adversarial Attack

Projet de démonstration de l'attaque **FGSM** (*Fast Gradient Sign Method*) sur MNIST.

L'objectif est de montrer qu'un réseau de neurones peut bien reconnaître des chiffres manuscrits, puis être trompé par de petites perturbations calculées avec le gradient de l'erreur par rapport aux pixels.

## Structure

```text
work_mleh/
├── README.md
├── requirements.txt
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
├── models/
│   └── mnist_model.h5
├── data/
│   └── mnist.npz
├── results/
│   ├── accuracy_curve.png
│   └── fgsm_results.png
└── docs/
    ├── recap_comprendre_mleh.md
    ├── sujetmleh_fr.md
    └── assets/
```

## Installation

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Entraîner le modèle

```bash
python scripts/train.py
```

Le modèle est sauvegardé dans `models/mnist_model.h5`.
Le dataset MNIST est inclus dans `data/mnist.npz`, donc le script peut tourner sans retélécharger les données.

## Lancer l'attaque FGSM

```bash
python scripts/attack.py
```

Les résultats sont générés dans `results/`.

Pour une exécution rapide :

```bash
python scripts/attack.py --num-samples 20
```

## Principe mathématique

FGSM fabrique une image adversariale avec :

```text
x_adv = x + epsilon * sign(gradient)
```

- `x` : image originale.
- `gradient` : dérivée de l'erreur par rapport à chaque pixel.
- `sign(gradient)` : direction à appliquer à chaque pixel.
- `epsilon` : force de la perturbation.

Plus `epsilon` augmente, plus la perturbation est forte, et plus la précision du modèle baisse.

## Résultats observés

Lors du dernier lancement, la précision chutait fortement quand `epsilon` augmentait :

```text
epsilon=0.00 accuracy=1.0000
epsilon=0.01 accuracy=0.9900
epsilon=0.10 accuracy=0.9300
epsilon=0.15 accuracy=0.7900
epsilon=0.20 accuracy=0.5500
epsilon=0.25 accuracy=0.2800
epsilon=0.30 accuracy=0.1200
```

Voir :

- `results/fgsm_results.png`
- `results/accuracy_curve.png`
