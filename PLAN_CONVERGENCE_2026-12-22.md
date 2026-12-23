# Plan de convergence — NPU XDNA2 + iGPU Radeon 880M + RTX 5070

Date : 2026-12-22. Dossiers : `artlite-fork/` (projet), `polystrata-src/`, `npu-rtx-src/`.
But : croiser nos résultats, le dépôt `gat45/npu-rtx` et l'état de l'art, puis choisir les
prochaines étapes.

## 1. Faits acquis sur cette machine (mesurés, pas supposés)

| Sujet | Résultat | Source |
|---|---|---|
| NPU XDNA2 | Ryzen AI 9 365 (Strix Point), 8 colonnes, 1404 MHz, dispatch 124 µs, DDR lue 40,7 Go/s | RAPPORT_TESTS_NPU_2026-12-21.md |
| iGPU | Radeon 880M, gfx1150, 6 CU, OpenCL 2.0 + Vulkan ; SiLU f32 1M : erreur 1,4e-6, 0,20 ms | test_opencl_npu_share.py |
| Partage mémoire | `xrt::ext::bo` + `wrap_host_buffer` : le NPU lit le même pointeur que l'iGPU (paddr 0x15000), sortie bit-identique, 0 copie | test_opencl_npu_share.py |
| Noyau dual SwiGLU | exact 12148/12288, 0 NaN, maxULP 2, 4,72 ms contre 15,33 ms (×3,25) | swiglu_dual_accurate9.log |
| Corrections noyau | pack banded, sigmoïde précise `exp2`, pile AIE 8192 | adaptive-xdna-runtime + design.py |
| Artlite sur NPU | Qwen3.5-0.8B : 66-78 tok/s décodage, pp512 5976 tok/s | RAPPORT_TESTS_NPU |
| Qwen4-35B-A3B | architecture qwen4exp, 40 couches, 256 experts, top-8+1 partagé, Engram ; expert 1,78 Mo | test_qwen4_pack.py |
| Pack Qwen4 | octets GGUF = octets du pool (bit-identique) ; 128 slots ≈ 11,46 Go, 32 slots ≈ 4,96 Go | test_qwen4_pack.py |
| npu-rtx runtime | `UnifiedGraph` + `ExpertResidencyManager` : 19 tests OK (5 sautés), nitro_graph OK, xdna2 14 tests OK | ce jour, Python 3.13 |
| Oracle statique | backbone dense 4,375 GiB/token = 85,2 % du trafic ; MoE actif 0,762 GiB ; cache 90 % → 0,053 GiB | npu-rtx README/manquant |

## 2. Ce que `gat45/npu-rtx` apporte (et ce qui manque)

Copie locale : `npu-rtx-src/` (clone git, 5,2 Mo).

Ce qui est utile tout de suite :
- `runtime/residency_manager.py` : registre VRAM/RAM avec générations, lease, pin, éviction.
- `runtime/unified_graph.py` : graphe MoE par séquence, moteurs parallèles, prédiction du
  prochain expert (linear/geometric/persistence), réduction FP32 sur hôte.
- `runtime/moe_engines.py` : adaptateurs Host, RTX (CuPy), Radeon880M (OpenCL SVM), XDNA2
  (ONNX VitisAI), BorrowedGGML (pointeurs GGML natifs, `ggml_borrow.cpp`).
- `static/*.py` : oracle statique (mapping expert→tuiles, bytes/token, faisabilité).
- `oracle/d2_planner.py`, `xdna2/planner_core.py` : score de plan + provenance ASSUMED/MEASURED.

Ce qui manque (leur `MANQUANT.md`, confirmé par la lecture) :
- aucune mesure sur la machine cible (PCIe, HBM/DDR, NPU) ;
- `place_expert.py` non branché, cost model non injecté ;
- pas de benchmark réel A/B/C, pas de build xdna2-forensics ;
- l'hypothèse « le NPU n'est que contrôleur/prédicteur » n'est pas mesurée ici.

## 3. Croisement avec l'état de l'art (internet)

- **1bit moe-streaming (Strix Halo)** : le NPU lit les experts 39-45 Go/s contre 135-171 Go/s
  pour Vulkan0 ; un split dense/experts entre deux moteurs perd contre un seul GPU. Sur notre
  machine le NPU lit 40,7 Go/s : cohérent. ⇒ le NPU seul n'est pas un moteur d'experts rapide.
- **onwx (Qwen3.6-35B-A3B tout sur NPU, Strix Halo)** : ~20 tok/s, int4, 32 moteurs AIE,
  le CPU ne fait que re-classer 16 candidats → montre que le tout-NPU est possible mais lent.
- **gufo-laguna** : partage GPU+NPU en prefill (jusqu'à +9,5 %), décodage spéculatif (MTP/DFlash).
- **TileFuse (arXiv 2606.11357)** : bibliothèque de noyaux quantifiés (W4A16/W8A16) sur XDNA2.
- **vLLM RFC 63666** : cache d'experts tiers ; 60 % résidents → 97,5 % de hit avec LRU/LFRU ;
  80 % → 99,35 %. Confirme que le cache par expert est le levier.
- **DynaExq / HOBBIT** : précision dynamique par expert sous budget ; miss → basse précision.
- **npu-rtx** (leur résumé) : la RTX 5070 Laptop = 8 Go, 384 Go/s, pas 672 ; VRAM utile ~6,5 Go.

Ce que ça change pour nous :
1. Le backbone dense est la majorité du trafic (4,375 GiB/token contre 0,76 GiB MoE). Un cache
   d'experts seul ne règle que ~15 %. Il faut aussi soigner le dense (poids + KV).
2. Le bon découpage sur cette machine : **RTX 5070 = calcul principal** (8 Go, 384 Go/s),
   **NPU + iGPU = aides** (prédiction/préchargement, calculs ciblés, SiLU/SwiGLU, experts
   manquants) — pas le moteur principal des experts.
3. Notre preuve de partage RAM (xrt::ext::bo) est le bon socle pour éviter les recopies : le
   NPU et l'iGPU lisent les mêmes octets du GGUF / du pool.
4. Le noyau dual SwiGLU corrigé donne un chemin NPU exact pour gate/up → SiLU·mul : à porter
   dans le pipeline MoE réel.

## 4. Plan proposé

### Phase A — Stabiliser les outils (fait ce jour)
- REA mis à jour 6.8.0 → 7.2.0 (Node portable 24.22.3 dans `AppData/Roaming/npm/node.exe`),
  skill v64 installée, setup clients claude_code/codex/opencode appliqué.
- Ghidra 12.2 en cours de téléchargement vers `C:/tools/` (12.1.4 est trop ancien pour REA 7.2).
- Copie locale `npu-rtx-src/` et tests : 19 + 14 OK.

### Phase B — Mesurer la machine cible (avant tout réglage)
1. `xrt-smi examine/validate`, mode performance ; profil `xpu-observer` pendant un run Artlite.
2. Microbench : H2D/D2H RTX 5070 (torch), Bandwidth DDR du NPU (déjà : 40,7 Go/s) et de
   l'iGPU (OpenCL copie), latence de dispatch NPU↔iGPU.
3. Remplir les UNKNOWN du `HardwareProfile` npu-rtx avec des traces horodatées.

### Phase C — Qwen4 complet sur NPU (Artlite)
1. Stoppé `strata-poly` ; lancer Qwen4 avec `--moe-slots 32` puis `128` (RAM libre).
2. Mesurer tok/s, RAM, et vérifier le texte. Gate : exactitude avant perf.
3. Comparer au chemin RTX/PolyStrata.

### Phase D — Brancher le partage sans copie dans le vrai graphe
1. Utiliser `BorrowedGGML`/`wrap_host_buffer` pour que le NPU lise un expert GGUF/IQ4_XS
   directement dans le pool partagé (déjà prouvé en mémoire).
2. Porter le noyau dual SwiGLU corrigé (pack banded + sigmoïde exp2 + pile 8192) sur les
   formats Qwen4 (IQ4_XS / Q8PLE) ; valider cos > 0,9999 et 0 NaN.
3. Ajouter un adaptateur `Radeon880M` (OpenCL) pour un calcul ciblé (SiLU/SwiGLU) et vérifier
   la synchro `clFinish` avant lecture NPU (déjà testé).

### Phase E — Résidence d'experts et prédiction (npu-rtx)
1. Brancher `ExpertResidencyManager` sur les slots d'experts Qwen4 d'Artlite (VRAM 5070,
   RAM, pool partagé).
2. Utiliser `UnifiedGraph` (hint linear/geometric) pour pré-charger l'expert suivant.
3. Comparer LRU/LFRU + prédiction sur traces réelles (hit rate, Go lus/token, tok/s).
   Gates : exactitude (tokens identiques), mémoire < budget, hit rate, recouvrement DMA.

### Phase F — Décision de partition (quand les mesures existent)
- Garder RTX = principal. NPU/iGPU seulement si un gain est mesuré sur ce PC (pas sur les
  chiffres Strix Halo).
- Priorité aux leviers mesurables : cache experts (déjà jusqu'à +84 % selon llama.cpp),
  backbone dense + KV, puis précision dynamique (DynaExq/HOBBIT).

## 5. Ordre recommandé (prochaine séance)
1. Qwen4 sur NPU (Phase C) — c'est le test que l'on doit depuis le début.
2. Microbench RTX + iGPU (Phase B) pour fixer les gardes-fous.
3. Port du noyau dual sur IQ4_XS/Q8PLE (Phase D) — le vrai verrou qualité du NPU.
4. Résidence partagée + prédiction (Phase E).

## 5 bis. Mise à jour 22/12 (soir) — fait et mesuré

- Phase C : tests longs 128 slots (`qwen4_npu_long128.log`) et 64 slots (`qwen4_npu_slots64_long.log`) OK ;
  64 slots : 10,60 tok/s contre 6,80 tok/s à 32 slots (+56 %), 87,8 % de résidence, 11,0 Go de RAM.
- Phase B : iGPU lit la DDR à ~64 Go/s (vs 40,7 Go/s NPU) ; RTX 5070 H2D 14,1 / D2H 13,9 Go/s
  (128 MiB), D2D 164 Go/s, VRAM libre 6,85 GiB (`rtx_bw.log`).
- Phase D : `qwen4_moe_acc.py` valide le chemin MoE/SwiGLU réel couches 0 et 39 :
  IQ4_XS gate/up cos 0,99986–0,99987, Q4_K down 0,99995, Q8_0 shared 0,99986–0,99988,
  0 NaN partout, `rel_max < 3,5e-2` (seuil calibré du dépôt) PASS. Le seuil `cos > 0,9999`
  n'est pas atteint (plancher bf16/bfp16). Le noyau dual IQ4_XS dédié n'est pas nécessaire :
  Artlite fusionne déjà gate/up + SiLU exp2 sur IQ4_XS ; 5 tests kmath SiLU NPU passent.
- Phase E : trace réelle de décodage (40 couches, 16 pas, 2 879 miss) ; simulation LRU exacte
  (0/640 écart). C=32 : LRU 74,8 %, LFU 75,9 %, LFRU-décroissance 76,1 %, oracle 82,4 %.
  Prédiction historique faible sur les miss (≤4,5 % de couverture) ; `UnifiedGraph` sur
  activations non testé. `ExpertResidencyManager` piloté sur la couche 0 (promote/evict/lease) OK.
- Outils : torch 2.16.0+cpu et pytest 9.2.0 installés dans `.venv` ; `test_kmath` SiLU 5/5,
  `test_pool` 7 passés / 5 sautés.
- RTX 5070 branchée : `RTXDriver` (cuBLAS via ctypes, sans CuPy) dans `npu-rtx-src/runtime/moe_engines.py`,
  compatible `UnifiedGraph`/`ExpertResidencyManager`. `qwen4_rtx_moe.py` (couches 0 et 39, vrais poids
  Qwen4 déquantifiés F32, trace réelle) : rel_max 3,3e-7 / 4,7e-7 vs NumPy, 1,47 / 1,49 ms par pas de
  8 experts, 166–181 GB/s effectifs, 0,6–1,0 GB de VRAM. Test `tests/test_rtx_driver.py` ajouté
  (suite npu-rtx : 20 OK, 5 sautés). Limite : F32 = 12,58 MB/expert contre 1,78 MB en IQ4_XS ; le
  chemin RTX de production reste `strata-poly.exe` (~75–93 tok/s dans ses logs).
- Suite possible : prédiction par score de routeur sur l'état caché réel (ce que fait
  `UnifiedGraph`) ; LFRU en C++ (gain +1,3 pt à 32 slots) ; experts quantifiés pour un moteur RTX
  (sinon passer par PolyStrata) ; 128 slots conseillé si la RAM le permet (13,31 tok/s, 15,9 Go),
  64 slots sinon (10,60 tok/s, 11,4 Go).

## 6. Limites et honnêteté
- `npu-rtx` n'a aucune mesure sur la cible : ses chiffres (Gio/token, lambdas) sont des
  hypothèses ou des mesures faites ailleurs (GTX 1080).
- Nos chiffres NPU proviennent de cette machine (Strix Point, DDR 40,7 Go/s) et ne se
  transposent pas directement à Strix Halo (226 Go/s unifiés).
- Le partage RAM est prouvé pour la mémoire ; le calcul d'un expert GGUF brut par NPU
  n'est pas encore fait.
- Rien n'est commité. PolyStrata d'origine non modifié.
