# Rapport de tests NPU / iGPU — 21 décembre 2026

## 1. Où on en est (résumé)

Le NPU XDNA2 de ce PC **fonctionne réellement** avec Artlite.
Le bug qui bloquait Artlite est trouvé et corrigé.
Tests réussis : probe matériel, génération Qwen3.5-0.8B sur NPU, chargement des experts Qwen4 depuis le GGUF vers le format NPU, observation xpu-observer, ouverture XRT + Vulkan Radeon 880M dans le même processus.

Reste à faire : **lancer Qwen4-35B-A3B en entier sur le NPU**. C'est bloqué par la RAM : `strata-poly` tourne et tient 11,8 Go. Il faut ton accord pour l'arrêter le temps du test.

---

## 2. Bug Artlite : cause et correction

- `artlite._native.pyd` était compilé en **Debug** (`/MDd /Od /RTC1`, CRT debug).
- `xrt_coreutil.dll` dans `C:\Windows\System32` est en **Release**.
- Le mélange des deux CRT provoquait le crash à `xrt::xclbin x(xb)` / `register_xclbin`.
- Preuve : le même `dbg.xclbin` passe dans `test_xrt.exe` (compilé `/MD`) et dans `test_pdi.exe` (refait `pdi_xclbin()` + XRT en C++).
- Correctif : build Release.
  - `cmake -B build -DCMAKE_BUILD_TYPE=Release`
  - `cmake --build build --parallel`
  - copie de `build/_native.pyd` vers `.venv/Lib/site-packages/artlite/_native.pyd`
- `csrc/shim_xrt/hwctx.cpp` remis à l'original (`hwctx.cpp.orig`).
- `devtest.py` passe : `device ok`, `exe ok`, `ctx ok`.

---

## 3. `artlite-probe` — vrais noyaux NPU sur ce PC

NPU Strix Point : 8 colonnes.
- Horloge array mesurée : **1404 MHz** (1397 MHz en charge MMUL).
- Aller-retour dispatch : **124 µs**.
- DDR lue par le NPU : **40,7 Go/s** sur 16 canaux.
  - 1 canal : 9,7 Go/s.
  - 1 shim (2 canaux) : 17,3 Go/s.
  - 8 shims (1 canal chacun) : 35,8 Go/s.
- Écriture DDR : **27,8 Go/s**.
- Lecture 8 + écriture 8 canaux : 40,2 Go/s.
- Gather 1 Ko (64 Ko d'écart) : 36,6 Go/s ; gather 256 B : 11,4 Go/s.
- Écriture 128 B en lignes : 4,6 Go/s.
- Référence du probe : Strix Halo 56,8 Go/s, Krackan 97,8 Go/s. Ce laptop Strix Point est donc limité par sa DDR.

---

## 4. Inférence complète sur NPU : Qwen3.5-0.8B IQ4_NL

Modèle téléchargé : `C:\Users\videl\.artlite\models\unsloth\Qwen3.5-0.8B-GGUF\Qwen3.5-0.8B-IQ4_NL.gguf` (0,51 Go de poids).
- Premier chargement : 141,3 s (compilation des designs AIE, mise en cache).
- Chargement suivant : 18,1 s puis 9,5 s.
- RAM du process : ~1,2–1,4 Go.
- Prompt de 25 tokens : **340,7 tok/s** (0,07 s).
- Génération : 76 tokens en 1,15 s = **66,3 tok/s**.
- Premier essai : 14 tokens en 0,19 s = **75,1 tok/s**.
- 70 dispatches de 15,1 ms, 0,5 ms d'entrées hôte par dispatch.
- `artlite-bench` : **pp128 = 3529,6 tok/s**, **pp512 = 5976,0 tok/s**, **tg8 = 77,85 tok/s**.
- Sortie texte cohérente en greedy.
- Backend : `NPU` (aucun fallback CPU visible).

---

## 5. Qwen4-35B-A3B dans Artlite — préparation

Fichier testé : `C:\Users\videl\Desktop\PolyStrata-gguf\Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf`.

- Reconnu : architecture `qwen4exp`, **40 couches, 256 experts**, Engram présent.
- Les deux fichiers splittés sont trouvés automatiquement.
- Tailles d'image de poids (calculées sans charger les poids) :
  - image complète : **20,13 Go**
  - `--moe-slots 32` : **4,96 Go**
  - `--moe-slots 128` : **11,46 Go**
  - un expert : 1 781 760 octets (1,78 Mo)
- Test `test_qwen4_pack.py` sur couches 0 et 39, experts 17 et 200 :
  - octets lus depuis le GGUF et packés dans les emplacements du pool = **identiques octet pour octet** à l'image résidente ;
  - 1er expert : 112–140 ms (lecture disque) ;
  - expert suivant : **0,9–2,0 ms** (déjà en RAM, cache de fichiers).
- Conclusion sur l'idée « experts déjà en RAM réutilisés » :
  - Artlite réutilise bien les octets déjà en RAM (cache de fichiers), mais il les **recopie** dans sa disposition NPU.
  - Il n'y a pas de partage direct avec un autre processus (par ex. les experts chargés par PolyStrata).
  - Pour partager sans recopie, il faudrait un buffer partagé créé par un des deux programmes (shared memory / allocation XRT partagée) et un noyau NPU qui lit directement les octets de l'expert dans ce buffer.

---

## 6. Observation du NPU avec `xpu-observer`

Copie locale utilisée : `E:\Documents\xpu-observer` (binaire `dist\xpu-observer.exe`).

- `xpu-observer --once` fonctionne.
- Pendant le run Artlite Qwen3.5-0.8B (`--api`, collecte 0,25 s) :
  - `npu.mem_mb` : 2893 → **3021 Mo** (+128 Mo, contexte Artlite) ;
  - `npu.ctx_count` : 0 → **2** ;
  - `npu.display` : `IDLE` → `ACTIVE` ;
  - `npu.load_pct` WDDM reste à 0 (l'outil précise : activité WDDM déclarée, pas l'occupation physique XDNA2) ;
  - `npu.dispatch_s` et `npu.submissions` restent à 0 dans les instantanés `xrt-smi`.
- Pour tracer les dispatchs réels : utiliser le traceur d'Artlite ou les hooks IAT (`npu_dispatch_timer.dll`) du dossier `xpu-observer`.

---

## 7. Les deux pilotes dans le même processus

Test `test_both_drivers.py` :
- Artlite ouvre XRT et crée un `hw_context` NPU.
- Vulkan crée une instance et énumère les GPU.
- Résultat :
  - `NPU: XRT device + hw_context OK`
  - `Vulkan GPU0: AMD Radeon(TM) 880M Graphics (vendor=0x1002, type=1)`
  - `Vulkan GPU1: NVIDIA GeForce RTX 5070 Laptop GPU`
  - `BOTH DRIVERS OK in one process`
- `vulkaninfo --summary` confirme Radeon 880M : Vulkan 1.4.349, driver AMD 26.6.4 (LLPC), iGPU.
- Donc XRT (NPU) et Vulkan (iGPU) cohabitent sans conflit.
- Pas encore testé : calcul Vulkan/DirectML sur l'iGPU et partage de buffers entre les deux.

---

## 8. Blocage actuel pour Qwen4 en entier

`strata-poly.exe` tourne (PID 35356) :
- ligne de commande : `--serve --model Qwen4-...-00001-of-00002.gguf ... --ram-experts-mib 2048 --vram-pool ...`
- mémoire : ~9,5 Go working set, ~11,8 Go privé.
- mémoire disponible : ~2,5–5,9 Go.

Qwen4 avec `--moe-slots 128` demande ~14,5 Go pour le process Artlite (d'après la doc Artlite, mesuré sur Strix Halo) plus la RAM déjà prise.
Donc impossible sans libérer la RAM.

---

## 9. Fichiers créés dans `C:\Users\videl\Desktop\artlite`

- `test_xrt.cpp`, `test_pdi.cpp`, `test_both_drivers.py`, `devtest.py`, `whichxrt.py`, `mods.py`
- `qwen4_probe.py`, `test_qwen4_pack.py`
- `buildrel.cmd`, `rebuild_rel.cmd`, `maketest_abi.cmd`, `makepdi.cmd`
- logs : `probe_run.log`, `cli_run.log`, `cli_run2.log`, `bench_run.log`, `qwen4_pack.log`, `xpu_hist.json`, `xpu_once.json`, `cdb.log`
- rapport détaillé aussi ajouté dans `C:\Users\videl\Desktop\PolyStrata-upstream\docs\RAPPORT_NPU_IGPU_XDNA2.md` (section 10).
- Aucun fichier PolyStrata modifié.
- Dossier `E:\reverse_git` et `E:\Documents\xpu-observer` utilisés en lecture seule.

---

## 10. Prochaines étapes proposées

1. Avec ton accord : arrêter `strata-poly`, lancer `artlite-cli` sur Qwen4 OBLITERATED avec `--moe-slots 128 -c 4096 -n 32 --greedy`, mesurer le débit et vérifier le texte. Relancer PolyStrata après.
2. Faire un calcul réel sur la Radeon 880M (Vulkan ou DirectML) et mesurer son débit.
3. Tester le partage direct : buffer XRT ou shared memory contenant des octets d'expert GGUF, lu par un noyau NPU sans recopie.
