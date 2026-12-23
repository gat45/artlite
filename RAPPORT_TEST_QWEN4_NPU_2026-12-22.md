# Test Qwen4-35B-A3B sur NPU — 22 décembre 2026

## Résumé
- `strata-poly` arrêté (PID 33404), mémoire libre ~16 Go.
- Deux tests Artlite sur le NPU, avec le noyau NPU sur Qwen4 complet :
  - `--moe-slots 32` : OK, texte correct.
  - `--moe-slots 128` : OK, texte correct, plus rapide.
- Corrigé au passage dans le fork : erreur WinError 5 sur le dossier
  `C:\Users\videl\Application Data` (jonction Windows) dans
  `src/artlite/model_config.py` (`_drafter_of`, `qwen_mtp_of`).

## Commande
```powershell
$env:PATH = "C:\Users\videl\Desktop\artlite-fork\.venv\Scripts;$env:PATH"
python -c "... main()"  # artlite-cli avec -m Qwen4...gguf
```
Model : `C:/Users/videl/Desktop/PolyStrata-gguf/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf`
Prompt : « What is the capital of France? Answer in one sentence. »
`-n 32 -c 4096 --greedy`.

## Résultats
### 32 slots (`qwen4_npu_slots32.log`)
- 4,96 Go de poids (32 experts sur 256 par couche), 9,0 Go de RAM (9,2 max).
- Chargement : 159,6 s (compilation des designs au premier run).
- Réponse : `The capital of France is Paris.`
- Prompt : 35 tokens en 4,70 s (7,5 tok/s).
- Génération : 8 tokens en 1,76 s (4,54 tok/s) ; 3 dispatches de 487,7 ms.
- Brouillons : 5 tokens, 4 acceptés.
- Experts : décodage 64,8 % résidents (1914 usages), 674 packés en 1,12 s ;
  prefill 1653 étagés + 1921 en slots en 4,36 s (attente 4,24 s).
- Bloc MTP : décodage 24,4 % résidents (78 usages).

### 128 slots (`qwen4_npu_slots128.log`)
- 11,46 Go de poids (128 experts sur 256), 15,5 Go de RAM (15,9 max).
- Chargement : 47,0 s (designs déjà en cache).
- Réponse : `The capital of France is Paris.`
- Prompt : 35 tokens en 4,50 s (7,8 tok/s).
- Génération : 8 tokens en 1,06 s (7,53 tok/s) ; 3 dispatches de 259,9 ms.
- Brouillons : 5 tokens, 4 acceptés.
- Experts : décodage 86,2 % résidents (1914 usages), 264 packés en 0,45 s ;
  prefill 0 étagé + 2933 en slots en 4,09 s (attente 4,02 s).
- Bloc MTP : décodage 25,6 % résidents (78 usages).

## Lecture
- Qwen4-35B-A3B fonctionne réellement sur le NPU, sans repli CPU.
- Les slots d'experts font leur travail : 32 → 64,8 % de résidence en décodage,
  128 → 86,2 % ; le temps par dispatch divise par ~1,9 (487,7 → 259,9 ms).
- Le prefill reste limité par le chargement des experts (lectures disque/RAM).
- Chiffres faibles : contexte 4096, prompt court, 8 tokens générés, premier
  chargement. À mesurer plus longuement pour un vrai débit.

## Test long (128 slots, autre prompt)
- `qwen4_npu_long128.log` : prompt « List the planets of the solar system from the Sun,
  separated by commas. », `-n 48 -c 4096 --greedy`.
- Réponse exacte : `Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune`.
- Prompt 38 tokens en 5,20 s (7,3 tok/s) ; génération 18 tokens en 2,26 s (7,95 tok/s) ;
  7 dispatches de 262,6 ms, 16 brouillons (10 acceptés) ; décodage 87,3 % résidents.
- Détail exactitude MoE et bande passante iGPU : `RAPPORT_PHASE_B_D_2026-12-22.md`.

## Test long 64 slots (même prompt que la trace 32 slots)
- `qwen4_npu_slots64_long.log` : « Count from 1 to 50, separated by commas. », `-n 48`.
- 7,13 Go de poids, 11,0 Go de RAM ; génération 48 tokens en 4,53 s (**10,60 tok/s**)
  contre 6,80 tok/s à 32 slots ; décodage 87,8 % résidents (1391 miss) contre 74,8 % (2879).
- Détail RTX/iGPU/exactitude/résidence : `RAPPORT_PHASE_B_D_2026-12-22.md`.

## À propos de ToRc
- ToRc (Rendeverance) est un moteur d'inférence écrit en Rust, CPU d'abord.
- Son étage NPU n'est que pour le NPU Snapdragon (Hexagon) aujourd'hui ;
  pas de support AMD XDNA2 annoncé. Sur Windows x64 il utilise le CPU, avec
  option Vulkan pour l'attention des longs prompts.
- Il supporte Qwen4-35B-A3B et IQ4_XS, mais pas sur notre NPU.
  => pas une meilleure alternative pour nous ; il donne des idées
  (préchargement des experts, contrôle d'exactitude) qu'on peut reprendre
  sans copier son code.
