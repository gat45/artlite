# PTG (Géométrie tensorielle prédictive) — à quoi ça servirait pour notre moteur ?

## Ce que dit le mot
Predictive Tensor Geometry n'est pas un champ reconnu sous ce nom exact. C'est un angle
d'intersection : tenseurs + géométrie différentielle + modélisation prédictive. La définition
conceptuelle est : un tenseur T(x,t) décrit un champ, une métrique g_μν décrit l'espace de
relation entre les composantes, et une loi de type ∂t T = F(T, ∇T, g) décrit l'évolution.

## Les 3 ressources prioritaires (les vôtres)
1. **SageManifolds** (sagemanifolds.obspm.fr) : calcul tensoriel / géométrie différentielle,
   implémenté dans SageMath. Utile pour les opérations de base (champs, métriques, dérivées).
2. **TensorNetwork / TF Probability** (tensornetwork.org, tensorflow.org/probability) :
   représentation contractée des relations multidimensionnelles, et inférence probabiliste
   avec des réseaux de tenseurs. Utile pour l'inférence, pas uniquement pour la théorie.
3. **Information géométrique (Frank Nielsen)** (franknielsen.github.io/IG) : géométrie des
   probabilités, métrique de Fisher-Rao, espaces de modèles statistiques. C'est la plus proche
   de "connaissances + relations + coût" pour un moteur d'inférence.

## Lien concret avec notre objet
Le moteur est matériel : NPU XDNA2 + iGPU 880M + RTX 5070, plan de résidence d'experts
Qwen4 et inférence MoE. Ce qui compte n'est pas de formaliser une théorie générale, mais de
voir si PTG donne un opérateur utile au chemin réel.

Faisables maintenant avec nos données :
- La métrique de l'espace est déjà implicite : la topologie du graphe MoE, les coûts de
  réside/navigation, les scores du routeur. On peut mesurer une vraie distance (cost-wise)
  entre les états d'expert.
- Si on veut un opérateur "prédictif" G(I,K,C) au sens de l'énoncé, le plus économique est de
  le borner à la prédiction d'expert suivant + coût résidence, déjà développés dans
  npu-rtx (UnifiedGraph, ExpertResidencyManager, hint linear/geometric). Ça relève déjà
  d'une géométrie du coût, sans réécrire les maths.

## Ce qu'il faut éviter
- Formaliser une théorie générale avant d'avoir un cas mesuré.
- Ajouter des tenseurs pour "faire joli" sans un gain sur le chemin matériel.
- Ignorer le fait que le goulot est la mémoire et la résidence, pas la représentation.

## Recommandation courte
Conserve les 3 ressources comme bibliothèque de référence, surtout SageManifolds
(opérations tensorielles) et Information Geometry (métricité des connaissances). Teste les
idées PTG sur un seul problème mesuré d'abord : l'espace des états de résidence expert et la
prédiction de coût, avant de générer une nouvelle couche abstraite.

## Pages conservées
- sagemanifolds.obspm.fr
- tensornetwork.org/ml
- tensorflow.org/probability
- pure.tue.nl ws ... PhysRevResearch.6.033261
- franknielsen.github.io/IG/index.html
- neurips.cc ... cef8f771... (NeurIPS 2025)
- iolojones.co.uk ... manifold-diffusion-geometry
- discover.ucl.ac.uk/10171838
- publish.obsidian.md/active-inference/.../differential_geometry
