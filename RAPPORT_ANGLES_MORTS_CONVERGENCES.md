# Fork Artlite — angles morts, convergences et preuve de partage RAM → NPU/iGPU

Dossier dédié : `C:\Users\videl\Desktop\artlite-fork`
Base : `artlite-project/artlite` commit `4e833e8`, copie du dossier `Desktop\artlite` (dont le venv a été re-pointé vers le fork).
Aucun fichier PolyStrata modifié. L'original `Desktop\artlite` n'est plus modifié.

## 1. Objectif

Tester l'idée : **les experts déjà chargés en RAM peuvent-ils être réutilisés directement par le NPU (et l'iGPU), sans recopie ?**

Réponse testée sur cette machine : **oui pour le chemin mémoire**, via `xrt::ext::bo` (mémoire utilisateur épinglée par XRT).
Un buffer mémoire qui existe déjà (VirtualAlloc, mémoire d'un buffer Vulkan de la Radeon 880M, ou un mapping partagé Windows entre deux processus) peut être lu directement par un noyau NPU. Aucune copie dans un buffer Artlite.

Il reste une limite : un expert GGUF brut n'est pas encore calculé par un noyau NPU dans son format d'origine. Le test prouve le chemin mémoire (le NPU lit les octets d'un expert GGUF dans un buffer externe), avec un noyau qui traite ces octets comme des bf16 (SiLU). Pour un vrai calcul d'expert Qwen4, il faut soit le pack Artlite (déjà testé, identique octet pour octet), soit un noyau de déquantification qui lit le format GGUF en place.

## 2. Ce qui a été ajouté au fork

1. `csrc/shim_xrt/bo.h` / `bo.cpp`
   - nouveau constructeur `region(void* external_host, size_t size)` : région **non possédée** (le pointeur externe n'est pas libéré).
   - `region::~region()` ne libère que si `owned == true`.
2. `csrc/bindings/device.cpp`
   - nouvelle méthode Python : `Device.wrap_host_buffer(ptr, size)`.
   - crée un `bo` Artlite sur la mémoire existante à l'adresse `ptr`, sans copie.
   - XRT la voit comme un `xrt::ext::bo` (mémoire utilisateur).
3. Scripts de test dans le fork :
   - `test_ext_buffer.py` — buffer VirtualAlloc avec octets d'un expert Qwen4 → noyau NPU.
   - `test_ext_direct.py` — modifie le buffer après le wrap et après un premier dispatch → prouve que le NPU lit la mémoire, pas une copie.
   - `test_vulkan_npu_share.py` — buffer host-visible Vulkan sur la Radeon 880M → lu par le NPU.
   - `test_shared_memory.py` — mapping partagé Windows entre 2 processus → lu par le NPU dans le processus enfant.
4. `buildrel.cmd` — build Release du fork (`cmake -B build -DCMAKE_BUILD_TYPE=Release`, puis copie du `.pyd`).
5. `fix_editable.py` — re-pointe le venv copié vers `artlite-fork`.

## 3. Résultats des tests (exécutés)

### 3.1 Buffer RAM externe → noyau NPU

`test_ext_buffer.py` :
- octets : premiers 8192 octets de `blk.0.ffn_gate_exps.weight` du fichier `Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf` ;
- opérateur : `SiluOperator(size=4096)` (bf16) ;
- chemin normal (buffer Artlite) : résultat A ;
- chemin externe (`VirtualAlloc` + `Device.wrap_host_buffer`) : résultat B ;
- **B == A bit pour bit** ; buffer d'entrée inchangé après lecture NPU ;
- `ext.paddr` = `0x15000` (adresse XRT du buffer utilisateur), host = adresse VirtualAlloc.

### 3.2 Preuve que le NPU lit la mémoire externe, pas une copie

`test_ext_direct.py` :
- pattern A → dispatch → sortie A (ext == normal) ;
- on écrase la même mémoire avec pattern B, on appelle `ext.sync_to_device()` (pour un buffer de données Artlite ne fait que des `CLFLUSH`, pas de `memcpy`) ;
- dispatch → sortie B (ext == normal), et B != A ;
- `paddr` buffer normal = `0x8000000`, `paddr` externe = `0x13000` (adresses différentes).
- Conclusion : le NPU a bien lu la nouvelle mémoire au même emplacement. XRT ne recopie pas dans un buffer intermédiaire.

### 3.3 Le même buffer vu par Vulkan (Radeon 880M) et par le NPU

`test_vulkan_npu_share.py` :
- instance Vulkan créée, GPU0 = `AMD Radeon(TM) 880M Graphics` (vendor 0x1002) ;
- device Vulkan créé sur la 880M, famille de queue compute = 0 ;
- buffer Vulkan `STORAGE_BUFFER` 8192 octets, mémoire `memoryType=1` host-visible, pointeur mappé aligné page (`0x1e674980000`) ;
- octets d'expert Qwen4 écrits dans la mémoire mappée Vulkan ;
- `Device.wrap_host_buffer(ptr, NBYTES)` → paddr XRT `0x15000` ;
- sortie NPU **bit-identique** au chemin normal ;
- contenu Vulkan inchangé après lecture NPU.

Donc un buffer mémoire alloué et mappé par le pilote Vulkan de l'iGPU peut être lu directement par le NPU via XRT, sans copie.

### 3.4 Partage entre deux processus

`test_shared_memory.py` :
- processus parent : `CreateFileMappingW("Local\\artlite_fork_expert_share_test")`, `MapViewOfFile`, écrit les octets de l'expert Qwen4 (SHA-256 `a4cda9df9be0dc5d`) ;
- processus enfant : `OpenFileMappingW`, `MapViewOfFile`, `Device.wrap_host_buffer`, `SiluOperator` sur le NPU ;
- sorties NPU parent (chemin normal) et enfant : identiques (`b50079b0...` sur les 64 premiers octets hex) ;
- hash lu par l'enfant identique.

Donc deux processus peuvent partager la même RAM et le NPU peut la lire directement. C'est le mécanisme à utiliser si un moteur (PolyStrata ou un autre) veut exposer ses experts déjà en RAM.

## 4. Angles morts (audits E:\reverse_git + code Artlite)

Référence : `E:\reverse_git\ANGLES_MORTS_DRIVER_RUNTIME_2026-11-13.md`, `AUDIT_XDNA2_CROSSREPO_2026-11-13.md`.

| Axe | État dans Artlite (fork) | Ce qui reste à creuser |
|---|---|---|
| A1 résidence des poids | les poids sont des BO XRT persistants (régions `xrt::ext::bo`) ; pas de re-upload par dispatch | pack initial des experts Qwen4 : 112–140 ms disque, 0,9–2,0 ms en RAM |
| A2 sync de sortie | `sync_to_device` sur un buffer de données = `CLFLUSH` seulement ; pas de copie | vérifier les cas où le CPU écrit pendant que le NPU lit |
| A3 transitions de contexte | 1 `hw_context` par design ; commentaire `kernel_xrt.cpp` montre que les contextes listent les régions des autres pour éviter les évictions | mesurer le coût d'un aller-retour modèle/drafter |
| A4 objet `run` | Artlite réutilise des `xrt::run` inactifs (`idle`, triés par nombre d'arguments) | vérifier si le pool suffit avec plusieurs contextes |
| A5 `xrt::runlist` | pas de runlist ; un dispatch = une transaction / un ELF | possible gain pour les chaînes de petites opérations |
| A6 groupe mémoire | `xrt::ext::bo` sans groupe mémoire : chaque contexte liste le buffer | coût pour de très gros buffers partagés |
| A7 validation `.insts` | non traitée ici | hors sujet pour le partage RAM |
| A8 async | `Kernel` gère `pending`/`wait` | pas testé en pipeline NPU+iGPU |
| A9 infos device | quel que soit le backend | — |
| Partage direct RAM | **nouveau : testé** (VirtualAlloc, Vulkan 880M, mapping partagé inter-processus) | intégration dans un moteur (PolyStrata) : aucun code PolyStrata modifié |
| Calcul d'expert GGUF brut | testé : octets d'expert dans le buffer → noyau SiLU sur NPU (bf16) | il manque un noyau qui déquantifie le format GGUF de l'expert (IQ4_XS/Q8PLE) en place, ou le pack Artlite |
| iGPU calcul | Vulkan 880M ouverte, buffer host-visible créé | pas encore de calcul Vulkan/DirectML sur l'iGPU, ni de synchronisation NPU↔iGPU |

## 5. Convergences entre projets / idées

- **Artlite** : poids persistants en BO XRT + pack des experts Qwen4 depuis le GGUF (`--moe-slots`). Le packeur lit la RAM (cache de fichiers) et recopie dans la disposition NPU. Avec `wrap_host_buffer`, il peut aussi lire un buffer externe sans recopie.
- **PolyStrata** : garde des experts en RAM (`--ram-experts-mib 2048`) et utilise le GPU CUDA. Pour que le NPU réutilise ces experts sans copie, il faudrait que PolyStrata les place dans une mémoire partagée (mapping nommé ou allocateur partagé) et qu'Artlite la passe à `wrap_host_buffer`. Aujourd'hui : pas de partage direct, car la mémoire d'un processus n'est pas accessible à l'autre sans coopération.
- **OpenFlowLM / FastFlowLM** : noyaux NPU non spécifiques au modèle, pool q4_1, lecture GGUF directe. Convergence : un seul cache d'experts en RAM, partagé entre CPU/iGPU/NPU.
- **ToRc** (Rendeverance/ToRc) : moteur Rust CPU/NPU(Snapdragon)/iGPU. Il utilise un cache d'experts, une hiérarchie NPU (projections denses, expert partagé, experts chauds) et un partage d'attention CPU/GPU Vulkan. Sa roadmap mentionne « Experts on the GPU » et « One copy of the NPU's hot experts instead of two » : même objectif de ne pas dupliquer les experts en RAM. Pour AMD XDNA2, ToRc n'a pas encore de backend NPU.
- **Audits E:\reverse_git** : les leviers identifiés restent valables (réutilisation des runs, runlists, transitions de contexte, cache d'experts). Le fork Artlite apporte la brique manquante côté mémoire : un buffer externe déjà en RAM est directement adressable par le NPU.

## 6. Limites et prochaines étapes

1. Qwen4-35B-A3B en entier sur le NPU : toujours bloqué par la RAM. `strata-poly` tient ~11,8 Go ; mémoire disponible ~2,5–5,9 Go. `--moe-slots 128` demande ~14,5 Go pour Artlite. Demande d'accord pour arrêter `strata-poly` le temps du test.
2. Écrire un noyau NPU qui lit un expert GGUF brut (format IQ4_XS/Q8PLE) et fait le GEMV sans pack préalable, ou brancher le pack Artlite sur un buffer partagé.
3. Tester un vrai calcul Vulkan/DirectML sur la Radeon 880M et la synchronisation NPU↔iGPU (le buffer partagé n'est pour l'instant que lu par le NPU ; l'iGPU ne l'a pas encore calculé).
4. Mesurer le coût des transitions de contexte NPU (A3) et le gain éventuel d'une runlist (A5) sur cette machine.
5. Ne pas modifier PolyStrata sans accord ; si accord, ajouter une option de mapping partagé pour les experts RAM et un test de parité avec `cpu_experts()`.

## 7. Fichiers du fork

- Code modifié : `csrc/shim_xrt/bo.h`, `csrc/shim_xrt/bo.cpp`, `csrc/bindings/device.cpp`.
- Build : `buildrel.cmd`, `fix_editable.py`.
- Tests : `test_ext_buffer.py`, `test_ext_direct.py`, `test_vulkan_npu_share.py`, `test_shared_memory.py`.
- Logs : `ext_test.log`, `ext_direct.log`, `vk_share.log`, `shared_mem.log`, `buildrel.log`.
- Anciens tests de l'original copiés : `test_xrt.cpp`, `test_pdi.cpp`, `test_both_drivers.py`, `qwen4_probe.py`, `test_qwen4_pack.py`, `RAPPORT_TESTS_NPU_2026-12-21.md`.
- Nouveaux tests : `test_gguf_mmap_npu.py` (GGUF mappé → NPU), `probe_mapping.py` (types de mapping acceptés/refusés).

## 8. Creusage « experts déjà en RAM » et axes similaires (2026-12-21)

### 8.1 Ce que fait PolyStrata avec ses experts

- Le pack `PolyStrata-data\packs\qwen4-...` ne contient pas `experts.bin` (seulement `expert-profile.txt` et `tokenizer`). PolyStrata lit donc les tenseurs d'experts dans les GGUF mappés (`CreateFileMappingW` + `MapViewOfFile`, `FileExpertSource`).
- `strata-poly` tourne avec `--ram-experts-mib 2048` : une partie des experts chauds est gardée dans sa mémoire privée (pool), le reste passe par le cache de fichiers Windows (pages des GGUF mappés).
- En plus, PolyStrata **sait déjà** exposer son arène d'experts en mémoire partagée sur Windows : `--shared-expert-arena win:Local\strata-replicas-<pid>` crée/ouvre une section nommée `CreateFileMappingW(INVALID_HANDLE_VALUE, PAGE_READWRITE, ...)` (`engine/src/core/pinned.cu`, lignes 165+). Ce n'est pas activé sur l'instance actuelle (pas de flag dans sa ligne de commande).

### 8.2 Test : le NPU lit les octets d'expert directement dans le GGUF mappé

`test_gguf_mmap_npu.py` :

- tenseur `blk.0.ffn_gate_exps.weight`, fichier GGUF shard 1, offset 951 719 104, 142 606 336 octets ;
- fenêtre de 16 Ko à l'offset 951 779 328 (aligné 64 Ko) mappée en **copie sur écriture** (`PAGE_WRITECOPY` / `FILE_MAP_COPY`) : les pages physiques sont celles du cache de fichiers, partagées avec PolyStrata tant qu'on n'écrit pas ;
- 8 192 octets lus : **199 µs, 0 opération d'I/O disque** (page déjà en RAM) ; hash `6007bf14ade5b4d5` ;
- `wrap_host_buffer(ptr, 8192)` → `paddr=0x15000`, noyau NPU `SiluOperator` : sortie **identique bit pour bit** au chemin buffer Artlite normal (`f8a1ba7e79b0...`) ; octets mappés inchangés.

Contraintes mesurées (`probe_mapping.py`) :

- vue **lecture seule** (`PAGE_READONLY` / `FILE_MAP_READ`) : refusée par XRT (`xrt::ext::bo`) — l'erreur Windows localisée casse même le décodage UTF-8 de nanobind (`UnicodeDecodeError` avec le caractère `é`) ;
- vue **lecture/écriture** du même fichier : impossible pendant que `strata-poly` tourne (`CreateFile` échec 32, partage refusé) ;
- vue **copie sur écriture** : acceptée (paddr `0x15000`), pages partagées. C'est le chemin pratique pour lire un GGUF en RAM avec le NPU sans copie.

### 8.3 Ce que cela change

- Les experts qui sont dans le cache de fichiers (la majorité avec `--ram-experts-mib 2048`) sont **déjà utilisables directement par le NPU**, sans copie et sans arrêter PolyStrata.
- Les 2 Go du pool privé de PolyStrata restent inaccessibles sans coopération. Deux options : (a) lancer PolyStrata avec `--shared-expert-arena win:Local\...` (déjà dans son code) puis ouvrir la section avec `OpenFileMappingW` et `wrap_host_buffer` ; (b) ajouter une option pour que le pool RAM soit dans une section nommée.
- Limite inchangée : le noyau de test lit les octets comme du bf16 (SiLU). Il faut un noyau NPU qui déquantifie IQ4_XS/Q8PLE en place pour un vrai GEMV d'expert.

### 8.4 Axes similaires trouvés (GitHub / arXiv / Reddit)

- **fencerJP/llama-apu** (GitHub) : moteur CPU + iGPU RDNA 3.5 + XDNA2 sur Linux/Strix Halo. Partage de buffers iGPU↔NPU par **PRIME dma-buf** + objets DRM timeline ; revendique 0 copie hôte. Même axe que notre fork, mais sur Linux et sans notre chemin Windows `xrt::ext::bo` + mapping de fichier.
- **otheru-ai/ember**, `docs/xdna2-moe-prototype.md` : prototype MoE DeepSeek-V4-Flash sur CPU + gfx1151 + XDNA2 (32 tuiles). BO persistants, synchronisation sélective, contention mémoire/fabric mesurée entre GPU et NPU ; prochaine étape : runlist d'experts fusionnée. Rejoint nos angles A3/A5 et A6.
- **HeteroMosaic** (arXiv 2607.12839) : exécution CPU/iGPU/NPU avec mémoire unifiée, poids partagés et synchronisation à faible coût sur AMD Ryzen AI sous Linux via DRM (buffers partageables entre devices). Même objectif de poids partagés sans duplication.
- **mikealanni/strix-halo-pipeline** (GitHub) : pipeline NPU (FastFlowLM, draft) + iGPU (llama.cpp, vérificateur) sur Strix Halo. Axe proche de notre pipeline possible NPU/iGPU, mais séquentiel draft/vérification.
- **dmd17/vllm-xdna** : plugin vLLM pour XDNA via OGA/Vitis AI, mode hybride NPU (prefill) + iGPU DirectML (decode).
- **Tobynau/npu-ai** : benchmarks XDNA1 ; l'iGPU atteint ~65–85 Go/s de DRAM contre ~13–20 Go/s pour le DMA du NPU. Confirme que l'iGPU est le gros débit et le NPU un complément utile (watts / calculs ciblés).
- **Hybe** (ISCA 2025) : système hybride GPU-NPU, prefill sur GPU et decode sur NPUs légers (contexte long).
- **FastFlowLM / ROCm** : LLM sur NPU et iGPU, support MoE ; pas de partage d'experts NPU↔iGPU à notre connaissance.
- **Reddit r/StrixHalo, « Tried GPU+NPU hybrid tensor parallelism on AMD Strix Halo »** : le prefill iGPU n'est presque pas ralenti par le NPU (~0–4 %), mais le NPU perd ~15–20 % pendant le prefill GPU. À prendre en compte pour un partage simultané.
- **Reddit r/LocalLLaMA, « Offloading LLM matrix multiplication to the AMD XDNA2 NPU »** : backend llama.cpp XDNA2 (Strix Halo) ; décode ~43,7 t/s à 0,947 J/tok, ~10 W de moins que Vulkan seul.
- **Reddit r/LocalLLaMA, « ToRc: a from-scratch Rust engine... »** et **EXPERT-CACHE.md** (Rendeverance/ToRc) : cache d'experts par slots page-alignés, lectures non bufferisées, CLOCK + fréquence, warm-up par fichier d'usage ; NPU Snapdragon pour projections denses/expert partagé/experts chauds ; attention partagée CPU/Vulkan. Roadmap : « Experts on the GPU », « One copy of the NPU's hot experts instead of two », NPU Intel/AMD quand le matériel sera accessible. Leur objectif « une seule copie des experts chauds du NPU » correspond exactement à notre section 8.2/8.3 (section partagée + lecture directe).
- **Reddit r/LocalLLaMA, « AMD now allows hybrid NPU+iGPU inference »** : annonce et débat sur le mode hybride OGA ; plusieurs retours disent que l'iGPU seul est souvent équivalent.

### 8.5 Angle mort principal : les autres projets sont Linux/Snapdragon

- Les solutions zéro-copie trouvées (llama-apu, HeteroMosaic, Ember) passent par **dma-buf / DRM** sous Linux. Sous Windows, pas de dma-buf : notre fork montre le chemin équivalent avec `xrt::ext::bo` + mémoire utilisateur (VirtualAlloc, Vulkan host-visible, section partagée nommée, vue copie-sur-écriture d'un GGUF).
- Aucun projet trouvé ne combine : XDNA2 Strix Point (Ryzen AI 9 365) + Radeon 880M + Windows + experts MoE réutilisés directement en RAM entre deux processus. C'est la niche de ce fork.
