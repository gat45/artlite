# Rapport REA — PolyStrata (copie `artlite-fork/polystrata-src`)

Dossier examine : `C:/Users/videl/Desktop/artlite-fork/polystrata-src`
Date : 2026-12-22. Outil : REA 6.8.0 (CLI), sorties JSON conservees.

## 1. Ce que REA a observe

| Preuve | Preuve ID (`evidence_id`) | Operation | Objet |
|---|---|---|---|
| `rea_desktop_polystrata.json` | `ev_6dc7362210759613748b7be1d11331a43ac86ad7fb37531478a0b3220dce6a90` | `inspect_desktop_application` | `polystrata-src` |

Faits observes :
- 5682 fichiers inventories, snapshot SHA-256 `6b28bdd6920823f958986a0c242d7d2bee4f26071c66084ebe264c3edd6870b5`.
- Repartition : `engine/` 3464 fichiers, `terminal/` 1586, `docs/` 387, `tools/` 208, `tests/` 12, plus fichiers racine.
- Coverage : `complete-within-scan`, 13 fichiers sondes, 832 octets lus.
- Aucun candidat desktop ni composant detecte : la copie ne contient que des sources (pas de binaire).
- Le dossier `polystrata-src` est une copie de `C:/Users/videl/Desktop/PolyStrata` (sans `.git`, sans builds, sans modeles). PolyStrata d'origine n'a pas ete modifie.

Limites REA :
- `import-reference-source` a echoue sur Windows (`Safe no-follow file opens are unavailable on this host`).
- REA ne lit pas le code : l'interpretation vient de la lecture des sources.

## 2. Arborescence (chemins)

```
polystrata-src/
├─ README.fr.md / README.md ...     14 modeles, 2 moteurs (Strata + strata-poly)
├─ AGENTS.md                        version 0.2.20, engine 0.1.66
├─ polystrata.py                    point d'entree
├─ engine/                          moteurs C++/CUDA/HIP/SYCL/Metal
│  ├─ src/                          core, poly, kernels, quant, plan, prefill, program,
│  │                                qwen35, hy4flash, spec, split, tp, ngram, image, artifact
│  ├─ include/                      en-tetes stratum
│  ├─ metal/                        backend Apple
│  ├─ sycl/                         backend Intel
│  ├─ tests/                        tests CUDA/HIP/quant/prefill...
│  ├─ third_party/                  ggml, gufo, libstrix, sfnx, strata-*
│  └─ CMakeLists.txt
├─ terminal/                        partie Python + serveur
│  ├─ serve/                        serveur API OpenAI/Anthropic, page web (254 .py)
│  ├─ strata_cli/                   CLI (43 .py)
│  ├─ strata_control/               controle/autotune (92 .py)
│  ├─ tools/                        outils de benchmark et build (410 .py)
│  ├─ tests/                        tests Python (379 .py)
│  ├─ crates/                       Rust (gguf-preflight)
│  ├─ data/                         profils, fingerprints, quant_quality
│  ├─ integrations/                 harness
│  ├─ ref/                          load.py
│  ├─ bin/                          lanceurs strata.cmd / .ps1
│  └─ polystrata.py, strata.py, setup.py, requirements*.txt
├─ tools/                           scripts de benchmark/verification
├─ tests/                           e2e_overnight
└─ docs/                            111 entrees, 275 .md (models, BACKENDS, AI_REFERENCE...)
```

## 3. Comprendre PolyStrata (lecture des sources)

- But : faire tourner de grands modeles MoE sur un PC normal (1 GPU + RAM systeme), Windows/Linux/macOS.
- Deux moteurs :
  - Strata (`engine/src/` + `metal/` + `sycl/`) pour Qwen3.8-Flash-Next ;
  - strata-poly (`engine/src/poly/`) propre a PolyStrata pour 13 modeles (GLM, DeepSeek, LFM2.5, Flint, Qwen3.6, Ornith, Gemma 4, Tiel, MiniCPM-V, Kolibri...).
- Le serveur et la page web viennent de Strata (`terminal/serve/`).
- Les poids viennent de fichiers GGUF (ex. Qwen4-35B-A3B OBLITERATED UD-IQ4_XS-Q8PLE dans `PolyStrata-gguf/`).

Aucune execution n'a ete faite par REA. Ce rapport reste une observation statique.
