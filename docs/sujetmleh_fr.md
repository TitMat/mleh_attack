arXiv:1412.6572v3 [stat.ML] 20 Mar 2015

Publié en tant qu'article de conférence à l'ICLR 2015

EXPLIQUER ET EXPLOITER
LES EXEMPLES ADVERSES

Ian J. Goodfellow, Jonathon Shlens & Christian Szegedy
Google Inc., Mountain View, CA
{goodfellow,shlens,szegedy}@google.com

RÉSUMÉ

Plusieurs modèles d'apprentissage automatique, y compris les réseaux de neurones, classent systématiquement de manière erronée les exemples adverses — des entrées formées en appliquant de petites perturbations, intentionnellement choisies comme étant les plus défavorables, à des exemples du jeu de données, de telle sorte que l'entrée perturbée amène le modèle à produire une réponse incorrecte avec une grande confiance. Les premières tentatives d'explication de ce phénomène se sont concentrées sur la non-linéarité et le surapprentissage. Nous soutenons au contraire que la cause principale de la vulnérabilité des réseaux de neurones aux perturbations adverses est leur nature linéaire. Cette explication est étayée par de nouveaux résultats quantitatifs tout en fournissant la première explication du fait le plus intrigant à leur sujet : leur généralisation à travers différentes architectures et ensembles d'entraînement. De plus, ce point de vue permet d'obtenir une méthode simple et rapide de génération d'exemples adverses. En utilisant cette approche pour fournir des exemples pour l'entraînement adverse, nous réduisons l'erreur sur l'ensemble de test d'un réseau maxout sur le jeu de données MNIST.

1 INTRODUCTION

Szegedy et al. (2014b) ont fait une découverte intrigante : plusieurs modèles d'apprentissage automatique, y compris des réseaux de neurones de pointe, sont vulnérables aux exemples adverses. C'est-à-dire que ces modèles d'apprentissage automatique classent mal des exemples qui ne sont que légèrement différents d'exemples correctement classés provenant de la distribution des données. Dans de nombreux cas, une grande variété de modèles avec des architectures différentes, entraînés sur différents sous-ensembles des données d'entraînement, classent mal le même exemple adverse. Cela suggère que les exemples adverses exposent des angles morts fondamentaux dans nos algorithmes d'entraînement.

La cause de ces exemples adverses était un mystère, et des explications spéculatives ont suggéré qu'elle était due à l'extrême non-linéarité des réseaux de neurones profonds, peut-être combinée à un moyennage de modèles insuffisant et à une régularisation insuffisante du problème d'apprentissage purement supervisé. Nous montrons que ces hypothèses spéculatives sont inutiles. Un comportement linéaire dans des espaces de grande dimension est suffisant pour causer des exemples adverses. Ce point de vue nous permet de concevoir une méthode rapide de génération d'exemples adverses qui rend l'entraînement adverse pratique. Nous montrons que l'entraînement adverse peut fournir un avantage de régularisation supplémentaire au-delà de celui fourni par l'utilisation du dropout seul (Srivastava et al., 2014). Les stratégies de régularisation génériques telles que le dropout, le pré-entraînement et le moyennage de modèles ne confèrent pas de réduction significative de la vulnérabilité d'un modèle aux exemples adverses, mais le passage à des familles de modèles non linéaires tels que les réseaux RBF peut le faire.

Notre explication suggère une tension fondamentale entre la conception de modèles faciles à entraîner en raison de leur linéarité et la conception de modèles qui utilisent des effets non linéaires pour résister aux perturbations adverses. À long terme, il pourrait être possible d'échapper à ce compromis en concevant des méthodes d'optimisation plus puissantes capables d'entraîner avec succès des modèles plus non linéaires.

2 TRAVAUX CONNEXES

Szegedy et al. (2014b) ont démontré une variété de propriétés intrigantes des réseaux de neurones et des modèles apparentés. Celles qui sont les plus pertinentes pour cet article incluent :

• L'algorithme L-BFGS avec contraintes de boîte peut trouver de manière fiable des exemples adverses.

• Sur certains jeux de données, tels qu'ImageNet (Deng et al., 2009), les exemples adverses étaient si proches des exemples originaux que les différences étaient indiscernables à l'œil humain.

• Le même exemple adverse est souvent mal classé par une variété de classificateurs ayant des architectures différentes ou entraînés sur des sous-ensembles différents des données d'entraînement.

1

Publié en tant qu'article de conférence à l'ICLR 2015

• Les modèles de régression softmax peu profonds sont également vulnérables aux exemples adverses.

• L'entraînement sur des exemples adverses peut régulariser le modèle — cependant, ce n'était pas pratique à l'époque en raison de la nécessité d'une optimisation sous contraintes coûteuse dans la boucle interne.

Ces résultats suggèrent que les classificateurs basés sur les techniques modernes d'apprentissage automatique, même ceux qui obtiennent d'excellentes performances sur l'ensemble de test, n'apprennent pas les vrais concepts sous-jacents qui déterminent l'étiquette de sortie correcte. Au lieu de cela, ces algorithmes ont construit un village de Potemkine qui fonctionne bien sur les données naturelles, mais qui est démasqué comme factice lorsqu'on visite des points de l'espace qui n'ont pas une probabilité élevée dans la distribution des données. C'est particulièrement décevant car une approche populaire en vision par ordinateur consiste à utiliser les caractéristiques des réseaux convolutifs comme un espace où la distance euclidienne approxime la distance perceptuelle. Cette ressemblance est clairement imparfaite si des images ayant une distance perceptuelle incommensurablement petite correspondent à des classes complètement différentes dans la représentation du réseau.

Ces résultats ont souvent été interprétés comme étant un défaut spécifique aux réseaux profonds, même si les classificateurs linéaires ont le même problème. Nous considérons la connaissance de ce défaut comme une opportunité de le corriger. En effet, Gu & Rigazio (2014) et Chalupka et al. (2014) ont déjà entamé les premières étapes vers la conception de modèles résistant aux perturbations adverses, bien qu'aucun modèle n'y soit encore parvenu avec succès tout en maintenant une précision de pointe sur des entrées propres.

3 L'EXPLICATION LINÉAIRE DES EXEMPLES ADVERSES

Nous commençons par expliquer l'existence d'exemples adverses pour les modèles linéaires.

Dans de nombreux problèmes, la précision d'une caractéristique d'entrée individuelle est limitée. Par exemple, les images numériques n'utilisent souvent que 8 bits par pixel, de sorte qu'elles rejettent toute information inférieure à 1/255 de la plage dynamique. Étant donné que la précision des caractéristiques est limitée, il n'est pas rationnel pour le classificateur de répondre différemment à une entrée x qu'à une entrée adverse ˜x = x + η si chaque élément de la perturbation η est plus petit que la précision des caractéristiques. Formellement, pour des problèmes avec des classes bien séparées, nous nous attendons à ce que le classificateur assigne la même classe à x et ˜x tant que ||η||∞ < (cid:15), où (cid:15) est assez petit pour être ignoré par le capteur ou l'appareil de stockage de données associé à notre problème.

Considérons le produit scalaire entre un vecteur de poids w et un exemple adverse ˜x :

w(cid:62) ˜x = w(cid:62)x + w(cid:62)η.

La perturbation adverse provoque une augmentation de l'activation de w(cid:62)η. Nous pouvons maximiser cette augmentation sous la contrainte de norme max sur η en assignant η = sign(w). Si w a n dimensions et que l'amplitude moyenne d'un élément du vecteur de poids est m, alors l'activation augmentera de (cid:15)mn. Puisque ||η||∞ ne croît pas avec la dimensionnalité du problème mais que le changement d'activation causé par la perturbation par η peut croître linéairement avec n, alors pour des problèmes de haute dimension, nous pouvons effectuer de nombreux changements infinitésimaux à l'entrée qui s'additionnent pour former un grand changement à la sortie. Nous pouvons voir cela comme une sorte de « stéganographie accidentelle », où un modèle linéaire est forcé de prêter attention exclusivement au signal qui s'aligne le plus étroitement avec ses poids, même si plusieurs signaux sont présents et que d'autres signaux ont une amplitude beaucoup plus grande.

Cette explication montre qu'un modèle linéaire simple peut avoir des exemples adverses si son entrée a une dimensionnalité suffisante. Les explications précédentes pour les exemples adverses invoquaient des propriétés hypothétiques des réseaux de neurones, telles que leur supposée nature hautement non linéaire. Notre hypothèse basée sur la linéarité est plus simple et peut également expliquer pourquoi la régression softmax est vulnérable aux exemples adverses.

4 PERTURBATION LINÉAIRE DES MODÈLES NON LINÉAIRES

La vision linéaire des exemples adverses suggère une manière rapide de les générer. Nous émettons l'hypothèse que les réseaux de neurones sont trop linéaires pour résister à une perturbation adverse linéaire. Les LSTMs (Hochreiter & Schmidhuber, 1997), les ReLUs (Jarrett et al., 2009 ; Glorot et al., 2011) et les réseaux maxout (Goodfellow et al., 2013c) sont tous intentionnellement conçus pour se comporter de manière très linéaire, afin qu'ils soient plus faciles à optimiser. Des modèles plus non linéaires tels que les réseaux sigmoïdes sont soigneusement réglés pour passer la majeure partie de leur temps dans le régime non saturé, plus linéaire, pour la même raison. Ce comportement linéaire suggère que des perturbations analytiques peu coûteuses d'un modèle linéaire devraient également endommager les réseaux de neurones.

2

Publié en tant qu'article de conférence à l'ICLR 2015

+ .007 ×

=

x

« panda »
57,7% de confiance

sign(∇xJ(θ, x, y))

« nématode »
8,2% de confiance

x +
(cid:15)sign(∇xJ(θ, x, y))
« gibbon »
99,3% de confiance

Figure 1 : Une démonstration de la génération rapide d'exemples adverses appliquée à GoogLeNet (Szegedy et al., 2014a) sur ImageNet. En ajoutant un vecteur imperceptiblement petit dont les éléments sont égaux au signe des éléments du gradient de la fonction de coût par rapport à l'entrée, nous pouvons changer la classification de l'image par GoogLeNet. Ici, notre (cid:15) de 0,007 correspond à l'amplitude du bit le plus petit d'un encodage d'image sur 8 bits après la conversion de GoogLeNet en nombres réels.

Soit θ les paramètres d'un modèle, x l'entrée du modèle, y les cibles associées à x (pour les tâches d'apprentissage automatique qui ont des cibles) et J(θ, x, y) le coût utilisé pour entraîner le réseau de neurones. Nous pouvons linéariser la fonction de coût autour de la valeur actuelle de θ, obtenant une perturbation optimale contrainte par la norme max de

η = (cid:15)sign (∇xJ(θ, x, y)) .

Nous appelons cela la « méthode du signe du gradient rapide » (fast gradient sign method) pour générer des exemples adverses. Notez que le gradient requis peut être calculé efficacement par rétropropagation.

Nous constatons que cette méthode amène de manière fiable une grande variété de modèles à mal classer leur entrée. Voir la Fig. 1 pour une démonstration sur ImageNet. Nous constatons qu'en utilisant (cid:15) = 0,25, nous amenons un classificateur softmax peu profond à avoir un taux d'erreur de 99,9% avec une confiance moyenne de 79,3% sur l'ensemble de test MNIST. Dans le même contexte, un réseau maxout classe mal 89,4% de nos exemples adverses avec une confiance moyenne de 97,6%. De même, en utilisant (cid:15) = 0,1, nous obtenons un taux d'erreur de 87,15% et une probabilité moyenne de 96,6% assignée aux mauvaises étiquettes lors de l'utilisation d'un réseau maxout convolutif sur une version prétraitée de l'ensemble de test CIFAR-10 (Krizhevsky & Hinton, 2009). D'autres méthodes simples de génération d'exemples adverses sont possibles. Par exemple, nous avons également constaté que la rotation de x d'un petit angle dans la direction du gradient produit de manière fiable des exemples adverses.

Le fait que ces algorithmes simples et peu coûteux soient capables de générer des exemples mal classés sert de preuve en faveur de notre interprétation des exemples adverses comme résultat de la linéarité. Les algorithmes sont également utiles comme moyen d'accélérer l'entraînement adverse ou même simplement l'analyse des réseaux entraînés.

5 ENTRAÎNEMENT ADVERSE DES MODÈLES LINÉAIRES VERSUS DÉCOMPOSITION DES POIDS (WEIGHT DECAY)

Le modèle le plus simple possible que nous puissions considérer est peut-être la régression logistique. Dans ce cas, la méthode du signe du gradient rapide est exacte. Nous pouvons utiliser ce cas pour acquérir une certaine intuition sur la façon dont les exemples adverses sont générés dans un cadre simple. Voir la Fig. 2 pour des images instructives.
Si nous entraînons un modèle unique pour reconnaître les étiquettes y ∈ {−1, 1} avec P (y = 1) = σ (cid:0)w(cid:62)x + b(cid:1) où σ(z) est la fonction sigmoïde logistique, alors l'entraînement consiste en une descente de gradient sur

Ex,y∼pdata ζ(−y(w(cid:62)x + b))

où ζ(z) = log (1 + exp(z)) est la fonction softplus. Nous pouvons dériver une forme analytique simple pour l'entraînement sur la perturbation adverse la plus défavorable de x plutôt que sur x lui-même, basée sur la perturbation du signe du gradient. Notez que le signe du gradient est simplement −sign(w), et que w(cid:62)sign(w) = ||w||1. La version adverse de la régression logistique consiste donc à minimiser
Ex,y∼pdataζ(y((cid:15)||w||1 − w(cid:62)x − b)).
C'est assez similaire à la régularisation L1. Cependant, il existe quelques différences importantes. Plus significativement, la pénalité L1 est soustraite de l'activation du modèle pendant l'entraînement, plutôt qu'ajoutée au coût d'entraînement. Cela signifie que la pénalité peut éventuellement commencer à disparaître si le modèle apprend à faire des prédictions suffisamment confiantes pour que ζ sature. Il n'est pas garanti que cela se produise — dans le régime de sous-apprentissage, l'entraînement adverse aggravera simplement le sous-apprentissage. Nous pouvons donc considérer la décomposition des poids L1 (L1 weight decay) comme étant plus « défavorable » que l'entraînement adverse, car elle ne parvient pas à se désactiver dans le cas d'une bonne marge.
Si nous allons au-delà de la régression logistique pour la régression softmax multiclasse, la décomposition des poids L1 devient encore plus pessimiste, car elle traite chacune des sorties du softmax comme étant perturbable indépendamment, alors qu'en fait il n'est généralement pas possible de trouver un seul η qui s'aligne avec tous les vecteurs de poids de la classe. La décomposition des poids surestime encore plus les dommages réalisables avec une perturbation dans le cas d'un réseau profond avec plusieurs unités cachées. Parce que la décomposition des poids L1 surestime la quantité de dommages qu'un adversaire peut causer, il est nécessaire d'utiliser un coefficient de décomposition des poids L1 plus petit que le (cid:15) associé à la précision de nos caractéristiques. Lors de l'entraînement de réseaux maxout sur MNIST, nous avons obtenu de bons résultats en utilisant l'entraînement adverse avec (cid:15) = 0,25. En appliquant la décomposition des poids L1 à la première couche, nous avons constaté que même un coefficient de 0,0025 était trop grand et bloquait le modèle avec plus de 5% d'erreur sur l'ensemble d'entraînement. Des coefficients de décomposition des poids plus petits ont permis un entraînement réussi mais n'ont conféré aucun avantage de régularisation.

6 ENTRAÎNEMENT ADVERSE DES RÉSEAUX PROFONDS

La critique des réseaux profonds comme étant vulnérables aux exemples adverses est quelque peu malavisée, car contrairement aux modèles linéaires peu profonds, les réseaux profonds sont au moins capables de représenter des fonctions qui résistent aux perturbations adverses. Le théorème de l'approximateur universel (Hornik et al., 1989) garantit qu'un réseau de neurones avec au moins une couche cachée peut représenter n'importe quelle fonction à un degré de précision arbitraire tant que sa couche cachée est autorisée à avoir suffisamment d'unités. Les modèles linéaires peu profonds ne sont pas capables de devenir constants près des points d'entraînement tout en assignant des sorties différentes à différents points d'entraînement.

Bien sûr, le théorème de l'approximateur universel ne dit rien sur la capacité d'un algorithme d'entraînement à découvrir une fonction possédant toutes les propriétés souhaitées. Évidemment, l'entraînement supervisé standard ne spécifie pas que la fonction choisie doive être résistante aux exemples adverses. Cela doit être encodé dans la procédure d'entraînement d'une manière ou d'une autre.

4

Publié en tant qu'article de conférence à l'ICLR 2015

(a)

(b)

(c)

(d)

Figure 2 : La méthode du signe du gradient rapide appliquée à la régression logistique (où ce n'est pas une approximation, mais véritablement l'exemple adverse le plus dommageable dans la boîte de norme max). a) Les poids d'un modèle de régression logistique entraîné sur MNIST. b) Le signe des poids d'un modèle de régression logistique entraîné sur MNIST. C'est la perturbation optimale. Même si le modèle a une faible capacité et est bien ajusté, cette perturbation n'est pas facilement reconnaissable par un observateur humain comme ayant un rapport quelconque avec la relation entre les 3 et les 7. c) Les 3 et les 7 de MNIST. Le modèle de régression logistique a un taux d'erreur de 1,6% sur la tâche de discrimination entre 3 et 7 sur ces exemples. d) Exemples adverses par signe du gradient rapide pour le modèle de régression logistique avec (cid:15) = 0,25. Le modèle de régression logistique a un taux d'erreur de 99% sur ces exemples.

Szegedy et al. (2014b) ont montré qu'en s'entraînant sur un mélange d'exemples adverses et propres, un réseau de neurones pouvait être quelque peu régularisé. L'entraînement sur des exemples adverses est quelque peu différent des autres schémas d'augmentation de données ; habituellement, on augmente les données avec des transformations telles que des translations qui sont censées réellement se produire dans l'ensemble de test. Cette forme d'augmentation de données utilise plutôt des entrées qui sont peu susceptibles de se produire naturellement mais qui exposent des failles dans la manière dont le modèle conceptualise sa fonction de décision. À l'époque, il n'avait jamais été démontré que cette procédure apportait une amélioration par rapport au dropout sur un banc d'essai de pointe. Cependant, c'était en partie parce qu'il était difficile d'expérimenter de manière extensive avec des exemples adverses coûteux basés sur L-BFGS.

Nous avons constaté que l'entraînement avec une fonction objectif adverse basée sur la méthode du signe du gradient rapide était un régulariseur efficace :

˜J(θ, x, y) = αJ(θ, x, y) + (1 − α)J(θ, x + (cid:15)sign (∇xJ(θ, x, y)) .

Dans toutes nos expériences, nous avons utilisé α = 0,5. D'autres valeurs pourraient mieux fonctionner ; notre estimation initiale de ce hyperparamètre a suffisamment bien fonctionné pour que nous ne ressentions pas le besoin d'en explorer davantage. Cette approche signifie que nous mettons continuellement à jour notre réserve d'exemples adverses, pour les faire résister à la version actuelle du modèle. En utilisant cette approche pour entraîner un réseau maxout qui était également régularisé avec du dropout, nous avons pu réduire le taux d'erreur de 0,94% sans entraînement adverse à 0,84% avec entraînement adverse.

Nous avons observé que nous n'atteignions pas un taux d'erreur nul sur les exemples adverses de l'ensemble d'entraînement. Nous avons corrigé ce problème en effectuant deux changements. Premièrement, nous avons agrandi le modèle, en utilisant 1600 unités par couche plutôt que les 240 utilisées par le réseau maxout original pour ce problème. Sans entraînement adverse, cela amène le modèle à surapprendre légèrement et à obtenir un taux d'erreur de 1,14% sur l'ensemble de test. Avec l'entraînement adverse, nous avons constaté que l'erreur sur l'ensemble de validation se stabilisait avec le temps et progressait très lentement. Le résultat maxout original utilise l'arrêt précoce (early stopping) et termine l'apprentissage après que le taux d'erreur sur l'ensemble de validation n'a pas diminué pendant 100 époques. Nous avons constaté que si l'erreur sur l'ensemble de validation était très stable, l'erreur adverse sur l'ensemble de validation ne l'était pas. Nous avons donc utilisé l'arrêt précoce sur l'erreur adverse de l'ensemble de validation. En utilisant ce critère pour choisir le nombre d'époques d'entraînement, nous avons ensuite ré-entraîné sur l'ensemble des 60 000 exemples. Cinq cycles d'entraînement différents utilisant des graines différentes pour les générateurs de nombres aléatoires utilisés pour sélectionner les minibatches d'exemples d'entraînement, initialiser les poids du modèle et générer les masques de dropout ont abouti à quatre essais ayant chacun un taux d'erreur de 0,77% sur l'ensemble de test et un essai ayant un taux d'erreur de 0,83%. La moyenne de 0,782% est le meilleur résultat rapporté sur la version invariante par permutation de MNIST, bien que statistiquement indiscernable du résultat obtenu en affinant des DBMs avec dropout (Srivastava et al., 2014) à 0,79%.

Le modèle est également devenu quelque peu résistant aux exemples adverses. Rappelons que sans entraînement adverse, ce même type de modèle avait un taux d'erreur de 89,4% sur les exemples adverses basés sur la méthode du signe du gradient rapide. Avec l'entraînement adverse, le taux d'erreur est tombé à 17,9%. Les exemples adverses sont transférables entre les deux modèles, mais avec le modèle entraîné de manière adverse montrant une plus grande robustesse. Les exemples adverses générés via le modèle original donnent un taux d'erreur de 19,6% sur le modèle entraîné de manière adverse, tandis que les exemples adverses générés via le nouveau modèle donnent un taux d'erreur de 40,9% sur le modèle original. Lorsque le modèle entraîné de manière adverse classe mal un exemple adverse, ses prédictions sont malheureusement toujours très confiantes. La confiance moyenne sur un exemple mal classé était de 81,4%. Nous avons également constaté que les poids du modèle appris changeaient considérablement, les poids du modèle entraîné de manière adverse étant nettement plus localisés et interprétables (voir Fig. 3).

La procédure d'entraînement adverse peut être vue comme la minimisation de l'erreur dans le pire des cas lorsque les données sont perturbées par un adversaire. Cela peut être interprété comme apprendre à jouer à un jeu adverse, ou comme la minimisation d'une borne supérieure sur le coût attendu sur des échantillons bruités avec un bruit issu de U (−(cid:15), (cid:15)) ajouté aux entrées. L'entraînement adverse peut également être vu comme une forme d'apprentissage actif, où le modèle est capable de demander des étiquettes sur de nouveaux points. Dans ce cas, l'étiqueteur humain est remplacé par un étiqueteur heuristique qui copie les étiquettes des points proches.

Nous pourrions également régulariser le modèle pour qu'il soit insensible aux changements de ses caractéristiques inférieurs à la précision (cid:15) simplement en l'entraînant sur tous les points à l'intérieur de la boîte de norme max (cid:15), ou en échantillonnant de nombreux points à l'intérieur de cette boîte. Cela correspond à ajouter un bruit de norme max (cid:15) pendant l'entraînement. Cependant, un bruit de moyenne nulle et de covariance nulle est très inefficace pour prévenir les exemples adverses. Le produit scalaire attendu entre n'importe quel vecteur de référence et un tel vecteur de bruit est nul. Cela signifie que dans de nombreux cas, le bruit n'aura pratiquement aucun effet plutôt que de produire une entrée plus difficile.

5

Publié en tant qu'article de conférence à l'ICLR 2015

Figure 3 : Visualisations des poids des réseaux maxout entraînés sur MNIST. Chaque ligne montre les filtres pour une seule unité maxout. À gauche) Modèle entraîné naïvement. À droite) Modèle avec entraînement adverse.

En fait, dans de nombreux cas, le bruit entraînera réellement une valeur de fonction objectif plus basse. Nous pouvons considérer l'entraînement adverse comme effectuant du minage d'exemples difficiles (hard example mining) parmi l'ensemble des entrées bruitées, afin de s'entraîner plus efficacement en ne considérant que les points bruités qui résistent fortement à la classification. En tant qu'expériences de contrôle, nous avons entraîné un réseau maxout avec du bruit basé sur l'ajout aléatoire de ±(cid:15) à chaque pixel, ou l'ajout de bruit dans U (−(cid:15), (cid:15)) à chaque pixel. Ceux-ci ont obtenu un taux d'erreur de 86,2% avec une confiance de 97,3% et un taux d'erreur de 90,4% avec une confiance de 97,8% respectivement sur les exemples adverses par signe du gradient rapide.

Parce que la dérivée de la fonction signe est nulle ou indéfinie partout, la descente de gradient sur la fonction objectif adverse basée sur la méthode du signe du gradient rapide ne permet pas au modèle d'anticiper la réaction de l'adversaire aux changements de paramètres. Si nous utilisons à la place des exemples adverses basés sur de petites rotations ou l'ajout du gradient mis à l'échelle, alors le processus de perturbation est lui-même différentiable et l'apprentissage peut prendre en compte la réaction de l'adversaire. Cependant, nous n'avons pas trouvé de résultat de régularisation presque aussi puissant par ce processus, peut-être parce que ces types d'exemples adverses ne sont pas aussi difficiles à résoudre.

Une question naturelle est de savoir s'il est préférable de perturber l'entrée ou les couches cachées, ou les deux. Ici, les résultats sont incohérents. Szegedy et al. (2014b) ont rapporté que les perturbations adverses donnent la meilleure régularisation lorsqu'elles sont appliquées aux couches cachées. Ce résultat a été obtenu sur un réseau sigmoïde. Dans nos expériences avec la méthode du signe du gradient rapide, nous constatons que les réseaux avec des unités cachées dont les activations ne sont pas bornées répondent simplement en rendant leurs activations d'unités cachées très grandes, il est donc généralement préférable de simplement perturber l'entrée originale. Sur des modèles saturants tels que le modèle Rust, nous avons constaté que la perturbation de l'entrée était comparable à la perturbation des couches cachées. Les perturbations basées sur la rotation des couches cachées résolvent le problème des activations non bornées qui croissent pour rendre les perturbations additives plus petites par comparaison. Nous avons pu entraîner avec succès des réseaux maxout avec des perturbations rotationnelles des couches cachées. Cependant, cela n'a pas produit d'effet de régularisation presque aussi fort que la perturbation additive de la couche d'entrée. Notre point de vue sur l'entraînement adverse est qu'il n'est clairement utile que lorsque le modèle a la capacité d'apprendre à résister aux exemples adverses. C'est seulement clairement le cas lorsqu'un théorème d'approximateur universel s'applique. Parce que la dernière couche d'un réseau de neurones, la couche linéaire-sigmoïde ou linéaire-softmax, n'est pas un approximateur universel de fonctions de la couche cachée finale, cela suggère que l'on est susceptible de rencontrer des problèmes de sous-apprentissage lors de l'application de perturbations adverses à la couche cachée finale. Nous avons effectivement constaté cet effet. Nos meilleurs résultats avec l'entraînement utilisant des perturbations des couches cachées n'ont jamais impliqué de perturbations de la couche cachée finale.

7 DIFFÉRENTS TYPES DE CAPACITÉ DE MODÈLE

Une raison pour laquelle l'existence d'exemples adverses peut sembler contre-intuitive est que la plupart d'entre nous ont de mauvaises intuitions pour les espaces de grande dimension. Nous vivons en trois dimensions, nous ne sommes donc pas habitués à ce que de petits effets dans des centaines de dimensions s'additionnent pour créer un effet important. Il y a une autre façon dont nos intuitions nous servent mal. Beaucoup de gens pensent que les modèles à faible capacité sont incapables de faire de nombreuses prédictions confiantes différentes. Ce n'est pas correct. Certains modèles à faible capacité présentent effectivement ce comportement. Par exemple, les réseaux RBF peu profonds avec

p(y = 1 | x) = exp (cid:0)(x − µ)(cid:62)β(x − µ)(cid:1)
ne sont capables de prédire avec confiance que la classe positive est présente qu'au voisinage de µ. Ailleurs, ils prédisent par défaut que la classe est absente, ou font des prédictions de faible confiance.

6

Publié en tant qu'article de conférence à l'ICLR 2015

Les réseaux RBF sont naturellement immunisés contre les exemples adverses, dans le sens où ils ont une faible confiance lorsqu'ils sont trompés. Un réseau RBF peu profond sans couches cachées obtient un taux d'erreur de 55,4% sur MNIST en utilisant des exemples adverses générés avec la méthode du signe du gradient rapide et (cid:15) = 0,25. Cependant, sa confiance sur les exemples erronés n'est que de 1,2%. Sa confiance moyenne sur les exemples de test propres est de 60,6%. On ne peut pas s'attendre à ce qu'un modèle avec une capacité aussi faible obtienne la bonne réponse en tous points de l'espace, mais il répond correctement en réduisant considérablement sa confiance sur les points qu'il ne « comprend » pas.

Les unités RBF ne sont malheureusement invariantes à aucune transformation significative, elles ne peuvent donc pas très bien généraliser. Nous pouvons considérer les unités linéaires et les unités RBF comme différents points sur une courbe de compromis précision-rappel. Les unités linéaires atteignent un rappel élevé en répondant à chaque entrée dans une certaine direction, mais peuvent avoir une faible précision en raison d'une réponse trop forte dans des situations inconnues. Les unités RBF atteignent une précision élevée en ne répondant qu'à un point spécifique de l'espace, mais ce faisant, elles sacrifient le rappel. Motivés par cette idée, nous avons décidé d'explorer une variété de modèles impliquant des unités quadratiques, y compris des réseaux RBF profonds. Nous avons trouvé que c'était une tâche difficile — chaque modèle avec une inhibition quadratique suffisante pour résister à la perturbation adverse obtenait une erreur élevée sur l'ensemble d'entraînement lorsqu'il était entraîné avec SGD.

8 POURQUOI LES EXEMPLES ADVERSES GÉNÉRALISENT-ILS ?

Un aspect intrigant des exemples adverses est qu'un exemple généré pour un modèle est souvent mal classé par d'autres modèles, même lorsqu'ils ont des architectures différentes ou ont été entraînés sur des ensembles d'entraînement disjoints. De plus, lorsque ces différents modèles classent mal un exemple adverse, ils sont souvent d'accord entre eux sur sa classe. Les explications basées sur l'extrême non-linéarité et le surapprentissage ne peuvent pas facilement rendre compte de ce comportement — pourquoi plusieurs modèles extrêmement non linéaires avec une capacité excédentaire étiquetteraient-ils systématiquement les points hors distribution de la même manière ? Ce comportement est particulièrement surprenant du point de vue de l'hypothèse selon laquelle les exemples adverses pavent finement l'espace comme les nombres rationnels parmi les réels, car dans cette vision, les exemples adverses sont courants mais ne se produisent qu'à des emplacements très précis.

Selon la vision linéaire, les exemples adverses se produisent dans de larges sous-espaces. La direction η n'a besoin que d'avoir un produit scalaire positif avec le gradient de la fonction de coût, et (cid:15) n'a besoin que d'être suffisamment grand. La Fig. 4 démontre ce phénomène. En traçant différentes valeurs de (cid:15), nous voyons que les exemples adverses se produisent dans des régions contiguës du sous-espace unidimensionnel défini par la méthode du signe du gradient rapide, et non dans de petites poches. Cela explique pourquoi les exemples adverses sont abondants et pourquoi un exemple mal classé par un classificateur a une probabilité a priori assez élevée d'être mal classé par un autre classificateur.

Pour expliquer pourquoi plusieurs classificateurs assignent la même classe aux exemples adverses, nous émettons l'hypothèse que les réseaux de neurones entraînés avec les méthodologies actuelles ressemblent tous au classificateur linéaire appris sur le même ensemble d'entraînement. Ce classificateur de référence est capable d'apprendre approximativement les mêmes poids de classification lorsqu'il est entraîné sur différents sous-ensembles de l'ensemble d'entraînement, simplement parce que les algorithmes d'apprentissage automatique sont capables de généraliser. La stabilité des poids de classification sous-jacents entraîne à son tour la stabilité des exemples adverses.

Pour tester cette hypothèse, nous avons généré des exemples adverses sur un réseau maxout profond et classé ces exemples à l'aide d'un réseau softmax peu profond et d'un réseau RBF peu profond. Sur les exemples qui ont été mal classés par le réseau maxout, le réseau RBF a prédit l'assignation de classe du réseau maxout seulement 16,0% du temps, tandis que le classificateur softmax a prédit correctement la classe du réseau maxout 54,6% du temps. Ces chiffres sont toutefois largement dictés par le taux d'erreur différent des différents modèles. Si nous limitons notre attention aux cas où les deux modèles comparés font une erreur, alors la régression softmax prédit la classe de maxout 84,6% du temps, tandis que le réseau RBF n'est capable de prédire la classe de maxout que 54,3% du temps. À titre de comparaison, le réseau RBF peut prédire la classe de la régression softmax 53,6% du temps, il a donc une forte composante linéaire dans son propre comportement. Notre hypothèse n'explique pas toutes les erreurs du réseau maxout ou toutes les erreurs qui généralisent entre les modèles, mais il est clair qu'une proportion significative d'entre elles est cohérente avec le fait que le comportement linéaire soit une cause majeure de la généralisation inter-modèles.

9 HYPOTHÈSES ALTERNATIVES

Nous considérons et réfutons maintenant certaines hypothèses alternatives sur l'existence des exemples adverses.
Premièrement, une hypothèse est que l'entraînement génératif pourrait fournir plus de contraintes sur le processus d'entraînement, ou amener le modèle à apprendre à distinguer les données « réelles » des données « factices » et à n'être confiant que sur les données « réelles ». Le MP-DBM (Goodfellow et al., 2013a) fournit un bon modèle pour tester cette hypothèse. Sa procédure d'inférence obtient une bonne précision de classification (un taux d'erreur de 0,88%) sur MNIST. Cette procédure d'inférence est différentiable. D'autres modèles génératifs ont soit des procédures d'inférence non différentiables, ce qui rend plus difficile le calcul des exemples adverses, soit nécessitent un modèle discriminateur non génératif supplémentaire pour obtenir une bonne précision de classification sur MNIST. Dans le cas du MP-DBM, nous pouvons être sûrs que le modèle génératif lui-même répond aux exemples adverses, plutôt que le modèle de classificateur non génératif au-dessus. Nous constatons que le modèle est vulnérable aux exemples adverses. Avec un (cid:15) de 0,25, nous trouvons un taux d'erreur de 97,5% sur les exemples adverses générés à partir de l'ensemble de test MNIST. Il reste possible qu'une autre forme d'entraînement génératif puisse conférer une résistance, mais il est clair que le simple fait d'être génératif n'est pas suffisant en soi.

Une autre hypothèse sur la raison pour laquelle les exemples adverses existent est que les modèles individuels ont des bizarreries étranges mais que la moyenne sur de nombreux modèles peut faire disparaître les exemples adverses. Pour tester cette hypothèse, nous avons entraîné un ensemble de douze réseaux maxout sur MNIST. Chaque réseau a été entraîné à l'aide d'une graine différente pour le générateur de nombres aléatoires utilisé pour initialiser les poids, générer les masques de dropout et sélectionner les minibatches de données pour la descente de gradient stochastique. L'ensemble obtient un taux d'erreur de 91,1% sur les exemples adverses conçus pour perturber l'ensemble entier avec (cid:15) = 0,25. Si nous utilisons à la place des exemples adverses conçus pour ne perturber qu'un seul membre de l'ensemble, le taux d'erreur tombe à 87,9%. Le moyennage de modèles (ensembling) ne fournit qu'une résistance limitée à la perturbation adverse.

10 RÉSUMÉ ET DISCUSSION

En résumé, cet article a fait les observations suivantes :

• Les exemples adverses peuvent être expliqués comme une propriété des produits scalaires en haute dimension. Ils résultent de modèles trop linéaires, plutôt que trop non linéaires.
• La généralisation des exemples adverses entre différents modèles peut être expliquée par le fait que les perturbations adverses sont fortement alignées avec les vecteurs de poids d'un modèle, et que différents modèles apprennent des fonctions similaires lorsqu'ils sont entraînés pour effectuer la même tâche.
• C'est la direction de la perturbation, plutôt que le point spécifique dans l'espace, qui importe le plus. L'espace n'est pas rempli de poches d'exemples adverses qui pavent finement les réels comme les nombres rationnels.
• Parce que c'est la direction qui importe le plus, les perturbations adverses se généralisent entre différents exemples propres.

8

15105051015†20001500100050005001000argument au softmax0123456789Publié en tant qu'article de conférence à l'ICLR 2015

Figure 4 : En traçant différentes valeurs de (cid:15), nous pouvons voir que les exemples adverses se produisent de manière fiable pour presque n'importe quelle valeur de (cid:15) suffisamment grande, à condition que nous nous déplacions dans la bonne direction. Les classifications correctes ne se produisent que sur une fine variété (manifold) où x apparaît dans les données. La majeure partie de Rn est constituée d'exemples adverses et d'exemples de classes « déchets » (rubbish class) (voir l'annexe). Ce graphique a été réalisé à partir d'un réseau maxout entraîné naïvement. À gauche) Un graphique montrant l'argument de la couche softmax pour chacune des 10 classes MNIST à mesure que nous faisons varier (cid:15) sur un seul exemple d'entrée. La classe correcte est 4. Nous voyons que les log-probabilités non normalisées pour chaque classe sont manifestement linéaires par morceaux avec (cid:15) et que les mauvaises classifications sont stables sur une large région de valeurs de (cid:15). De plus, les prédictions deviennent très extrêmes à mesure que nous augmentons suffisamment (cid:15) pour passer dans le régime des entrées « déchets ». À droite) Les entrées utilisées pour générer la courbe (en haut à gauche = (cid:15) négatif, en bas à droite = (cid:15) positif, les cases jaunes indiquent les entrées correctement classées).

• Nous avons introduit une famille de méthodes rapides pour générer des exemples adverses.
• Nous avons démontré que l'entraînement adverse peut entraîner une régularisation ; une régularisation encore plus importante que le dropout.
• Nous avons effectué des expériences de contrôle qui n'ont pas réussi à reproduire cet effet avec des régulariseurs plus simples mais moins efficaces, notamment la décomposition des poids L1 et l'ajout de bruit.
• Les modèles faciles à optimiser sont faciles à perturber.
• Les modèles linéaires manquent de capacité pour résister à la perturbation adverse ; seules les structures avec une couche cachée (où le théorème de l'approximateur universel s'applique) devraient être entraînées pour résister à la perturbation adverse.
• Les réseaux RBF sont résistants aux exemples adverses.
• Les modèles entraînés pour modéliser la distribution d'entrée ne sont pas résistants aux exemples adverses.
• Les ensembles de modèles ne sont pas résistants aux exemples adverses.

D'autres observations concernant les exemples de classes « déchets » sont présentées en annexe :

• Les exemples de classes « déchets » sont omniprésents et faciles à générer.
• Les modèles linéaires peu profonds ne sont pas résistants aux exemples de classes « déchets ».
• Les réseaux RBF sont résistants aux exemples de classes « déchets ».

L'optimisation basée sur le gradient est le moteur de l'IA moderne. En utilisant un réseau qui a été conçu pour être suffisamment linéaire — qu'il s'agisse d'un réseau ReLU ou maxout, d'un LSTM ou d'un réseau sigmoïde soigneusement configuré pour ne pas trop saturer — nous sommes capables de nous adapter à la plupart des problèmes qui nous intéressent, du moins sur l'ensemble d'entraînement. L'existence d'exemples adverses suggère que le fait de pouvoir expliquer les données d'entraînement ou même de pouvoir étiqueter correctement les données de test n'implique pas que nos modèles comprennent véritablement les tâches que nous leur avons demandé d'accomplir. Au lieu de cela, leurs réponses linéaires sont trop confiantes en des points qui ne se produisent pas dans la distribution des données, et ces prédictions confiantes sont souvent hautement incorrectes. Ce travail a montré que nous pouvons corriger partiellement ce problème en identifiant explicitement les points problématiques et en corrigeant le modèle en chacun de ces points. Cependant, on peut également conclure que les familles de modèles que nous utilisons sont intrinsèquement défectueuses. La facilité d'optimisation s'est faite au détriment de modèles qui sont facilement induits en erreur. Cela motive le développement de procédures d'optimisation capables d'entraîner des modèles dont le comportement est plus localement stable.

REMERCIEMENTS

Nous tenons à remercier Geoffrey Hinton et Ilya Sutskever pour les discussions utiles. Nous aimerions également remercier Jeff Dean, Greg Corrado et Oriol Vinyals pour leurs commentaires sur les ébauches de cet article. Nous tenons à remercier les développeurs de Theano (Bergstra et al., 2010 ; Bastien et al., 2012), Pylearn2 (Goodfellow et al., 2013b) et DistBelief (Dean et al., 2012).

RÉFÉRENCES

[... Les références sont conservées en anglais car elles pointent vers des publications originales ...]

A EXEMPLES DE CLASSES « DÉCHETS » (RUBBISH CLASS EXAMPLES)

Un concept lié aux exemples adverses est celui des exemples tirés d'une « classe déchets » (rubbish class). Ces exemples sont des entrées dégénérées qu'un humain classerait comme n'appartenant à aucune des catégories de l'ensemble d'entraînement. Si nous appelons ces classes de l'ensemble d'entraînement « les classes positives », nous voulons alors faire attention à éviter les faux positifs sur les entrées « déchets » — c'est-à-dire que nous ne voulons pas classer une entrée dégénérée comme étant quelque chose de réel. Dans le cas de classificateurs binaires séparés pour chaque classe, nous voulons que toutes les classes produisent une probabilité proche de zéro de présence de la classe, et dans le cas d'une distribution multinouilli sur les seules classes positives, nous préférerions que le classificateur produise une distribution à haute entropie (presque uniforme) sur les classes. L'approche traditionnelle pour réduire la vulnérabilité aux entrées « déchets » consiste à introduire une sortie supplémentaire et constante au modèle représentant la classe « déchets ». Nguyen et al. (2014) ont récemment repopularisé le concept de classe « déchets » dans le contexte de la vision par ordinateur sous le nom d'« images trompeuses » (fooling images). Comme pour les exemples adverses, il y a eu une idée fausse selon laquelle les faux positifs de classe « déchets » sont difficiles à trouver, et qu'ils sont principalement un problème rencontré par les réseaux profonds.

Notre explication des exemples adverses comme résultat de la linéarité et des espaces de grande dimension s'applique également à l'analyse du comportement du modèle sur les exemples de classe « déchets ». Les modèles linéaires produisent des prédictions plus extrêmes en des points éloignés des données d'entraînement qu'en des points proches des données d'entraînement. Afin de trouver des faux positifs « déchets » de haute confiance pour un tel modèle, il suffit de générer un point éloigné des données, des normes plus grandes produisant plus de confiance. Les réseaux RBF, qui ne sont pas capables de prédire avec confiance la présence d'une classe loin des données d'entraînement, ne sont pas trompés par ce phénomène.

Nous avons généré 10 000 échantillons à partir de N (0, I784) et les avons injectés dans divers classificateurs sur le jeu de données MNIST. Dans ce contexte, nous considérons l'assignation d'une probabilité supérieure à 0,5 à n'importe quelle classe comme une erreur. Un réseau maxout entraîné naïvement avec une couche softmax au-dessus avait un taux d'erreur de 98,35% sur les exemples « déchets » gaussiens avec une confiance moyenne de 92,8% sur les erreurs. Le passage de la couche supérieure à des sigmoïdes indépendantes a fait chuter le taux d'erreur à 68% avec une confiance moyenne sur les erreurs de 87,9%. Sur CIFAR-10, en utilisant 1 000 échantillons de N (0, I3072), un réseau maxout convolutif obtient un taux d'erreur de 93,4%, avec une confiance moyenne de 84,4%.

10

Publié en tant qu'article de conférence à l'ICLR 2015

Figure 5 : Images trompeuses générées aléatoirement pour un réseau convolutif entraîné sur CIFAR-10. Ces exemples ont été générés en tirant un échantillon d'une gaussienne isotrope, puis en effectuant une étape de signe du gradient dans la direction qui augmente la probabilité de la classe « avion ». Les cases jaunes indiquent les échantillons qui réussissent à tromper le modèle en lui faisant croire qu'un avion est présent avec une confiance d'au moins 50%. « Avion » est la classe la plus difficile pour laquelle construire des images trompeuses sur CIFAR-10, cette figure représente donc le pire des cas en termes de taux de réussite.
Ces expériences suggèrent que les algorithmes d'optimisation employés par Nguyen et al. (2014) sont excessifs (ou peut-être seulement nécessaires sur ImageNet), et que la structure géométrique riche de leurs images trompeuses est due aux a priori (priors) encodés dans leurs procédures de recherche, plutôt qu'au fait que ces structures soient les seules capables de causer des faux positifs.

Bien que Nguyen et al. (2014) aient concentré leur attention sur les réseaux profonds, les modèles linéaires peu profonds ont le même problème. Un modèle de régression softmax a un taux d'erreur de 59,8% sur les exemples « déchets », avec une confiance moyenne sur les erreurs de 70,8%. Si nous utilisons à la place un réseau RBF, qui ne se comporte pas comme une fonction linéaire, nous trouvons un taux d'erreur de 0%. Notez que lorsque le taux d'erreur est nul, la confiance moyenne sur une erreur est indéfinie.

Nguyen et al. (2014) se sont concentrés sur le problème de la génération d'images trompeuses pour une classe spécifique, ce qui est un problème plus difficile que de simplement trouver des points que le réseau classe avec confiance comme appartenant à n'importe quelle classe malgré leur caractère défectueux. Les méthodes ci-dessus sur MNIST et CIFAR-10 ont tendance à avoir une distribution très asymétrique sur les classes. Sur MNIST, 45,3% des faux positifs d'un réseau maxout entraîné naïvement étaient classés comme des 5, et aucun n'était classé comme un 8. De même, sur CIFAR-10, 49,7% des faux positifs du réseau convolutif étaient classés comme des grenouilles, et aucun n'était classé comme des avions, des automobiles, des chevaux, des navires ou des camions.

Pour résoudre le problème introduit par Nguyen et al. (2014) de génération d'une image trompeuse pour une classe particulière, nous proposons d'ajouter (cid:15)∇xp(y = i | x) à un échantillon gaussien x comme méthode rapide de génération d'une image trompeuse classée comme classe i. Si nous répétons ce processus d'échantillonnage jusqu'à ce qu'il réussisse, nous obtenons un algorithme randomisé à temps d'exécution variable. Sur CIFAR-10, nous avons constaté qu'une étape d'échantillonnage avait un taux de réussite de 100% pour les grenouilles et les camions, et la classe la plus difficile était les avions, avec un taux de réussite de 24,7% par étape d'échantillonnage. En moyenne sur les dix classes, la méthode a un taux de réussite moyen par étape de 75,3%. Nous pouvons ainsi générer n'importe quelle classe souhaitée avec une poignée d'échantillons et sans a priori particuliers, plutôt que des dizaines de milliers de générations d'évolution. Pour confirmer que les exemples résultants sont bien des images trompeuses, et non des images de classes réelles rendues par la méthode du signe du gradient, voir Fig. 5. Le taux de réussite de cette méthode en termes de génération de membres de la classe i peut se dégrader pour des jeux de données avec plus de classes, car le risque d'augmenter par inadvertance l'activation d'une classe différente j augmente dans ce cas. Nous avons constaté que nous étions capables d'entraîner un réseau maxout pour avoir un taux d'erreur de zéro pour cent sur les exemples « déchets » gaussiens (il était toujours vulnérable aux exemples « déchets » générés en appliquant une étape de signe du gradient rapide à un échantillon gaussien) sans impact négatif sur sa capacité à classer les exemples propres. Malheureusement, contrairement à l'entraînement sur des exemples adverses, cela n'a entraîné aucune réduction significative du taux d'erreur du modèle sur l'ensemble de test.

En conclusion, il apparaît qu'une entrée choisie au hasard pour des modèles profonds ou peu profonds construits à partir de parties linéaires a une probabilité écrasante d'être traitée de manière incorrecte, et que ces modèles ne se comportent raisonnablement que sur une variété très fine englobant les données d'entraînement.

11
