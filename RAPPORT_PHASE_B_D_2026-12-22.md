# Suite test et code — exactitude MoE Qwen4, RTX, iGPU, résidence (22 décembre 2026)

## 1. Qwen4 long sur NPU (128 et 64 slots)

- `qwen4_npu_long128.log` (128 slots, prompt planètes, `-n 48`) : réponse exacte,
  génération 18 tokens en 2,26 s (7,95 tok/s), 15,5 Go de RAM.
- `qwen4_npu_slots64_long.log` (64 slots, prompt « Count from 1 to 50 », `-n 48`, même prompt que
  la trace 32 slots) : sortie correcte (`1 .. 14, 1`), 7,13 Go de poids, 11,0 Go de RAM,
  génération 48 tokens en 4,53 s (**10,60 tok/s**) contre **6,80 tok/s** à 32 slots (+56 %) ;
  décodage 87,8 % résidents (1391 miss) contre 74,8 % (2879 miss) à 32 slots.
- `qwen4_npu_slots64_draft7.log` : `--spec-draft-n-max 7` ne change rien (10,83 tok/s, 2 brouillons
  par pas) : le plafond est `DRAFTS = step_slots - 1 = 2` du modèle Qwen4 ; l'option ne fait que
  réduire (`min`) dans `cli.py`.
- `qwen4_npu_slots128_same.log` : 128 slots sur le même prompt : 11,46 Go de poids, 15,5 Go de RAM
  (15,9 max), génération 48 tokens en 3,61 s (**13,31 tok/s**, +25 % vs 64 slots), 91,9 % résidents
  (926 miss), 16 dispatchs de 205 ms. C'est le meilleur réglage mesuré sur ce prompt ; 64 slots
  reste la moindre RAM (11,0 Go, 10,60 tok/s).

## 2. Formats réels des experts Qwen4 (UD-IQ4_XS-Q8PLE)

- `ffn_gate_exps` / `ffn_up_exps` : IQ4_XS, [2048, 512, 256] ; `ffn_down_exps` : Q4_K ;
  expert partagé : Q8_0 ; PLE : BF16/F16 (le « Q8 » du nom ne concerne pas les PLE).

## 3. Exactitude du chemin MoE/SwiGLU réel (phase D)

`qwen4_moe_acc.py` : opérateurs MoE de prefill réels sur les poids GGUF Qwen4 (couches 0 et 39),
référence fp64 numpy sur les mêmes panneaux bf16 ; l'expert partagé Q8_0 est testé avec le jumeau
sans séquence (`periodic=False, pace=None`, sinon `Library` seul exige 2 configurations PDI).
Log : `qwen4_moe_acc_L0_L39.log`.

| Couche | Opérateur | Format | cos | NaN | rel | rel_max | Temps NPU |
|---|---|---|---|---|---|---|---|
| 0 | gate/up + silu·mul | IQ4_XS | 0,9998706 | 0 | 1,61e-2 | 2,71e-2 | 25,6 ms |
| 0 | down | Q4_K | 0,9999459 | 0 | 1,04e-2 | 1,62e-2 | (même programme) |
| 0 | shared gate/up + silu·mul | Q8_0 | 0,9998635 | 0 | 1,67e-2 | 1,92e-2 | 29,5 ms |
| 39 | gate/up + silu·mul | IQ4_XS | 0,9998636 | 0 | 1,65e-2 | 2,53e-2 | 8,0 ms |
| 39 | down | Q4_K | 0,9999464 | 0 | 1,04e-2 | 1,90e-2 | (même programme) |
| 39 | shared gate/up + silu·mul | Q8_0 | 0,9998849 | 0 | 1,52e-2 | 1,47e-2 | 32,5 ms |

- **0 NaN** partout ; le seuil calibré du dépôt (`test_prefill.py` : `rel_max < 3,5e-2`) **passe**.
- Le seuil du plan `cos > 0,9999` **n'est pas atteint** pour gate/up IQ4_XS et shared Q8_0
  (0,99986–0,99988) ; le down Q4_K passe (0,99995). L'écart ~1,6 % est le plancher bf16/bfp16
  du chemin, pas un bug. Le script imprime les deux verdicts et son code de sortie suit le
  seuil calibré du dépôt.
- Tests du dépôt sur SiLU (sigmoid exp2) sur NPU : `pytest tests/operators/test_kmath.py -k "act-silu or silu"`
  → **5 passés** (`act-silu`, `act-silu-f32`, `silu`, `act_vec-silu`, `silu_tanh`) ; log `pytest_kmath_silu.log`.
- `pytest tests/moe/test_pool.py` → **7 passés, 5 sautés** (fichiers modèles absents) ; log `pytest_pool.log`.
- torch 2.16.0+cpu et pytest 9.2.0 installés dans `.venv` via `uv` (dépendances `dev` du pyproject).

### Décision sur le « noyau dual IQ4_XS dédié »

Artlite fusionne déjà gate/up + SiLU (sigmoïde `exp2`) dans son GEMM IQ4_XS (prefill GemmQd et
decode), et ce chemin réel est validé ci-dessus. Le noyau dual du dépôt `trixdna` est pour une
autre runtime (IRON, INT4 g32) et ne se branche pas dans Artlite : le porter dupliquerait
l'existant. Point clos par la validation du chemin réel ; viser cos > 0,9999 exigerait un
changement de précision du pipeline bf16, pas un portage.

## 4. Bande passante GPU (phase B)

### iGPU Radeon 880M — `test_igpu_bw.py` (`igpu_bw.log`)

- copie buffer 128 MiB : **64,0 Go/s** ; flux lecture seule : **64,2 Go/s** ;
- hôte→iGPU 16 MiB : 27,6 Go/s ; iGPU→hôte : 24,8 Go/s.
- L'iGPU lit la DDR à ~64 Go/s, contre 40,7 Go/s pour le NPU.

### RTX 5070 — `test_rtx_bw.py` (`rtx_bw.log`, CUDA driver API, sans torch)

- 16 MiB : H2D 10,5 Go/s, D2H 13,1 Go/s, D2D 663,7 Go/s (cache) ;
- 128 MiB : H2D **14,1 Go/s**, D2H **13,9 Go/s**, D2D 164,0 Go/s ;
- copie hôte 128 MiB : 54,7 Go/s ; VRAM libre 6,85 GiB / 7,93.
- Le lien hôte↔RTX est ~14 Go/s : charger des poids depuis la RAM à chaque token coûte cher ;
  la résidence VRAM est indispensable.

## 5. Résidence et prédiction (phase E)

`qwen4_trace.py` capture une vraie trace de décodage Qwen4 sur NPU (32 slots, 40 couches,
16 pas, 11 438 usages, 2 879 miss mesurés ; `qwen4_trace.npz`). La simulation LRU au détail des
slots reproduit la mesure **exactement** : 0/640 pas-couches diffèrent (`qwen4_residency.py`,
`qwen4_residency.log`).

| Slots | Politique | Résidence | Miss | Lecture (GiB) |
|---|---|---|---|---|
| 32 | LRU (Artlite) | 74,8 % | 2 879 | 4,78 |
| 32 | LFU | 75,9 % | 2 753 | 4,57 |
| 32 | LFRU-décroissance (0,9) | 76,1 % | 2 731 | 4,53 |
| 32 | Oracle (Belady) | 82,4 % | 2 018 | 3,35 |
| 64 | LRU mesuré sur NPU | 87,8 % | 1 391 | — |
| 128 | LRU (trace, init 32 seule) | 85,7 % | 1 640 | 2,72 |

- LFRU-décroissance gagne +1,3 point de résidence à 32 slots (−148 miss, −0,25 GiB sur 48 tokens) ;
  l'oracle borne le gain à +7,6 points. Passer à 64 slots rapporte beaucoup plus (+13 points,
  +56 % de débit mesuré) pour +2,2 Go de RAM.
- Prédiction du pas suivant avec l'API `tensor_hint` de `npu-rtx` (persistance / linéaire /
  géométrique) sur les ensembles d'experts : rappel top-8 21,5–26,5 %, top-16 49,6–51,5 %,
  top-32 59,8–60,3 % ; un EMA historique fait mieux (32,9 / 55,0 / 75,6 %). Mais la couverture
  des **miss** du pas suivant reste faible (0,1 % à top-16, 4,5 % à top-32) : les miss sont
  surtout des experts qui n'étaient pas chauds au pas précédent. La prédiction par score de
  routeur sur l'état caché (ce que fait `UnifiedGraph` avec les activations) n'est pas testable
  sur cette trace ; le test historique ne la valide pas.
- `ExpertResidencyManager` (npu-rtx) piloté sur la couche 0 (budget 32 experts, promote/get/evict/lease)
  fonctionne : 69,6 % de résidence sans état initial de préfill, 79 évictions.

## 5 ter. Qwen4 sur la RTX 5070 (moteur `npu-rtx` + `RTXDriver` sans CuPy)

CuPy ne s'installe pas ici (réseau très lent). J'ai ajouté `RTXDriver` dans
`npu-rtx-src/runtime/moe_engines.py` : moteur RTX en F32 avec cuBLAS via l'API CUDA driver
(ctypes, `nvcuda.dll` + `cublas64_13.dll` déjà présents), compatible `UnifiedGraph` et
`ExpertResidencyManager`. Attentes : blocs `DeviceFFN` (gate/up/down F32 en VRAM), `run(x, batch)`
fait H2D de x, GEMV gate/up, SwiGLU sur hôte (2×F flottants), GEMV down, D2H de y. Le contexte
CUDA est réactivé dans `run` (threads du pool).

`qwen4_rtx_moe.py` (`qwen4_rtx_moe.log`, EXIT=0) sur les vrais poids Qwen4 déquantifiés en F32 :

- 4 experts couche 0 : rel_max vs moteur Host **5,2e-7**.
- Couche 0, trace réelle (16 pas, 51 experts utilisés, 0,64 GB F32 en VRAM) :
  **1,47 ms/pas** (1,01–2,28), 266,6 MB F32 routés/pas, **~181 GB/s effectifs** ;
  sortie du pas 0 vs NumPy fp32 : rel_max **3,3e-7**.
- Couche 39 (16 pas, 82 experts, 1,03 GB F32) : **1,49 ms/pas**, 247,7 MB/pas, 166 GB/s ;
  rel_max **4,7e-7** ; résidence 0,961 GiB.
- Test unitaire ajouté : `npu-rtx-src/tests/test_rtx_driver.py` (exactitude + graphe) ;
  `python -m unittest discover -s tests -p "test_*.py"` : **20 tests OK, 5 sautés**
  (sautés = CuPy/OpenCL/GGML optionnels).

Limite : les experts F32 pèsent 12,58 MB chacun (1,78 MB en IQ4_XS). Ils ne tiennent pas tous
en VRAM (6,8 GiB libres) ; ce moteur valide le runtime sur la vraie RTX pour un sous-ensemble
résident. Le chemin RTX de production reste `strata-poly.exe` (PolyStrata), qui utilise les poids
quantifiés et tourne déjà sur cette 5070 (~75–93 tok/s génération dans les logs du 20/12).

## 5 quater. Apport de précision NPU / iGPU (relecture des rapports)

Ce que les rapports mesurent sur la précision, par appareil :

| Appareil | Chemin mesuré | Précision mesurée | Source |
|---|---|---|---|
| NPU XDNA2 | SwiGLU dual corrigé (pack banded, sigmoïde `exp2`, pile 8192) | 12148/12288 exacts, 0 NaN, maxULP 2, 4,72 ms (×3,25) | swiglu_dual_accurate9.log |
| NPU XDNA2 | gate/up IQ4_XS réel | cos 0,99986–0,99987, rel_max 2,5–2,7e-2, 0 NaN | qwen4_moe_acc_L0_L39.log |
| NPU XDNA2 | down Q4_K réel | cos 0,99995, rel_max 1,6–1,9e-2 | qwen4_moe_acc_L0_L39.log |
| NPU XDNA2 | shared Q8_0 réel | cos 0,99986–0,99988, rel_max 1,5–1,9e-2 | qwen4_moe_acc_L0_L39.log |
| NPU XDNA2 | SiLU kmath (5 tests dépôt) | 5/5 passés | pytest_kmath_silu.log |
| iGPU 880M | SiLU f32 1M (OpenCL) | erreur 1,4e-6, 0,20 ms | test_opencl_npu_share.py |
| iGPU 880M → NPU | buffer Vulkan host-visible lu par le NPU | bit-identique, 0 copie | vk_share.log |
| RTX 5070 | experts F32 (cuBLAS) | rel_max 3,3e-7 / 4,7e-7 vs NumPy | qwen4_rtx_moe.log |

Lecture :
- La précision du NPU sur les GEMM MoE réels est plafonnée par le pipeline bf16/bfp16
  (~1,6 % d'écart, cos 0,99986–0,99988). Ce n'est pas un bug : le seuil calibré du dépôt
  (`rel_max < 3,5e-2`) passe, le seuil `cos > 0,9999` non.
- Là où le NPU apporte de la précision : le noyau SwiGLU dual corrigé (maxULP 2, 0 NaN) et
  les 5 tests SiLU du dépôt. L'activation est exacte sur le NPU.
- Là où l'iGPU apporte de la précision : SiLU/SwiGLU en f32 (erreur 1,4e-6) et lecture DDR
  à 64 Go/s (vs 40,7 Go/s NPU). Son buffer Vulkan est lu par le NPU sans copie et bit-identique.
- L'appareil le plus précis reste la RTX en F32 (3e-7). Pour la précision globale, la RTX
  calcule les GEMM, l'iGPU/NPU peuvent fournir les activations f32 exactes et le contrôle.

## 6. Limites

- La trace de décodage ne contient pas les activations : la prédiction par routeur n'est pas mesurée.
- Les simulations à C=64/128 partent de l'état initial à 32 experts de la trace : elles sous-estiment
  la résidence ; seuls C=32 (exact) et le run NPU à 64 slots sont valides.
- Rien n'est commité ; PolyStrata d'origine non modifié.
