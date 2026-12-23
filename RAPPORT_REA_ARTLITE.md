# Rapport REA — Artlite (dossier `artlite-fork`)

Dossier examine : `C:/Users/videl/Desktop/artlite-fork`
Date : 2026-12-22. Outil : REA 6.8.0 (CLI), sortie JSON conservee.

## 1. Ce que REA a observe

| Preuve | Preuve ID (`evidence_id`) | Operation | Objet |
|---|---|---|---|
| `rea_desktop_artlite.json` | `ev_3cd81bee64d851eba78256c834683a35d12e5e98a3a73b21fbb09f65e1776008` | `inspect_desktop_application` | dossier `artlite-fork` |
| `rea_artifact_native.json` | `ev_4314f24759b4ee35d43f84ea5239ebae105ae4c450ea58daca8f8e58c05f2d26` | `inspect_artifact` | `build/_native.pyd` |
| `rea_exports_native.json` | `ev_850ef6922f48966d9731e34a87888e5cf158e92e83ee2d1623aa3a26f3e1436e` | `inspect_native_exports` | `build/_native.pyd` |
| `rea_imports_native.json` | `ev_80ad59fe8b6995ccb2a18e873cc16ad5ab1124bb09b0a2d1e200b5aa2625811a` | `inspect_pe_imports` | `build/_native.pyd` |

Faits observes :
- Le dossier contient 6645 fichiers inventories (status `partial` : 6646 entrees examinees, limite 20000 non atteinte mais scan tronque sur les dossiers caches ; `.venv` = 6456 fichiers).
- `build/_native.pyd` : PE 32+/64 bits `amd64`, 980 992 octets, SHA-256 `370b9809c66357d13bf8d6e91c92e66ef4bcc5346cc29bdfb5de9b92448a49c8`.
- Exports : 20 symboles, dont `PyInit__native` et des symboles de `nanobind` (binding Python/C++).
- Imports : `python3.dll`, `xrt_coreutil.dll`, `KERNEL32.dll`, `ADVAPI32.dll`, `MSVCP140*.dll`, `VCRUNTIME140*.dll` et API CRT. `xrt_coreutil.dll` = couche d'acces XRT (pilote NPU). imphash `7c785973acd11969f1f673172f2a3158`.
- Aucun candidat runtime desktop ni composant detecte dans le dossier (attendu : projet Python/C++, pas une app packgee).

Limites REA :
- `import-reference-source` a echoue sur Windows (`Safe no-follow file opens are unavailable on this host`). Il demande Linux/WSL ou macOS.
- REA ne lit pas le code source : il inventorie et scanne des en-tetes de fichiers. La comprehension du code vient de la lecture des sources.

## 2. Arborescence (chemins)

```
artlite-fork/
├─ README.md                  description du projet
├─ AGENTS.md                  regles de dev
├─ CMakeLists.txt             build C++
├─ pyproject.toml             paquet Python
├─ RAPPORT_REA_*.md           rapports REA (ce fichier)
├─ csrc/                      runtime C++ (device, buffers, dispatch ELF, profiler)
│  ├─ artlite/                dequant, BPE, MoE host, packers, memory, kernel...
│  ├─ bindings/               module Python `artlite._native` (nanobind)
│  ├─ shim_xdna/              acces direct pilote amdxdna
│  └─ shim_xrt/               acces XRT
├─ src/
│  ├─ artlite/                coeur Python
│  │  ├─ operators/           framework d'operateurs (base, build, toolchain, kmath, fused, paging)
│  │  ├─ decode/              decode overlay des LLM (GEMV, attention, KV, pages)
│  │  ├─ prefill/             prefill
│  │  ├─ moe/                 routage, experts, pool, gather, combine
│  │  ├─ gemm/                GEMM sur tuiles de poids
│  │  ├─ formats/             formats GGUF (awq, nvfp4, q6h, q8h, bf16)
│  │  ├─ dit/ vision/         image / diffusion
│  │  ├─ backend.py           selection backend
│  │  ├─ cache.py, txn.py, overlay.py, elf_parser.py ...
│  └─ models/                 modeles: llama, qwen35, gemma4, lfm*, flint, inkling2, server...
├─ tests/                     tests par sous-systeme et par modele
├─ docs/                      code-map.md, design.md, install.md, npu-vs-igpu.md...
├─ build/                     DLL `_native.pyd` compilee (Linux/Windows)
├─ scripts/                   fclk-hold, npu-coredump
├─ .venv/                     environnement (ignore par REA)
└─ polystrata-src/            copie des sources PolyStrata (voir autre rapport)
```

## 3. Comprendre Artlite (lecture des sources)

- But : moteur d'inference pour le NPU AMD XDNA 2 (Ryzen AI 9), Linux/Windows.
- Le JIT genere les noyaux AIE/MLIR a la taille du modele et au format de poids, puis les compile au runtime (`src/artlite/operators/`, `toolchain.py`).
- Le runtime bas niveau est en C++ : `csrc/artlite/` + `csrc/bindings/` exposes a Python en `artlite._native`.
- Deux chemins bas niveau : `shim_xrt/` (XRT) et `shim_xdna/` (pilote direct).
- Formats de poids supportes : `src/artlite/formats/` (awq, nvfp4, q8, q6, bf16).
- Modeles : dossier par modele dans `src/models/`.
- Tests : `tests/` par sous-systeme, avec references CPU.

Aucune execution n'a ete faite par REA. Ce rapport reste une observation statique.
