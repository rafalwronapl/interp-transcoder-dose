# Dostępność Gemma Scope 2, 27.11.2026

Sprawdzenie przez API Hugging Face z rozmiarami blobów oraz przez konfiguracje przypięte do rewizji. Numery warstw są od zera. W [zapisie metadanych](hf_metadata.json) są dokładne rozmiary, ścieżki konfiguracji i sumy LFS SHA-256 checkpointów oraz wybranych TC. Odczyt wykonano na metadanych, bez pobierania plików parametrów.

| Model PT | Warstwy `transcoder` | Warstwy `transcoder_all` | Rewizja Scope 2 | Rewizja bazy | Wagi bazy (GB, 10⁹ B) |
|---|---|---|---|---|---:|
| 4B | 9, 17, 22, 29 | 0–33 | `a0ffd6132a985bc84077a66d1a1033e10b604fa8` | `cc012e0a6d0787b4adcc0fa2c4da74402494554d` | 8,600 |
| 12B | 12, 24, 31, 41 | 0–47 | `bbabd1e4a3964914f5bf0f5f99b56c2a2da09802` | `295efb63d01a7017928f273a94ebb86105c9526f` | 24,375 |
| 27B | 16, 31, 40, 53 | 0–61 | `5bf702afc144f3ba57b65bb3f76b12616385a213` | `9fe3c4ebc93fbadb14913801536d022054ef11cc` | 54,865 |

W każdym modelu `transcoder` ma 16k, 65k i 262k, warianty L0 small, medium i big, oraz plain i affine skip. Katalog `transcoder_all` ma 16k i 262k, L0 small i big, obie wersje skip. Wagi każdej instancji znajdują się w `params.safetensors` z osobnym `config.json`. Rozmiary poniżej nie obejmują `examples.safetensors`, które nie są potrzebne do pilota.

| Model PT | 16k plain / skip (MB) | 65k plain / skip (MB) | 262k plain / skip (MB) |
|---|---:|---:|---:|
| 4B | 335,686 / 361,901 | 1 342,712 / 1 368,927 | 5 370,817 / 5 397,031 |
| 12B | 503,463 / 562,446 | 2 013,806 / 2 072,788 | 8 055,177 / 8 114,159 |
| 27B | 704,796 / 820,402 | 2 819,118 / 2 934,724 | 11 276,408 / 11 392,014 |

Repozytoria 4B/12B/27B nie mają plików CLT. Scope 2 udostępnia CLT dla 270M i 1B. Katalog `crosscoder` w większych modelach dotyczy strumienia resztowego. W tym protokole używamy jednowarstwowych TC i porównujemy je do odpowiadającej im funkcji natywnej. [Raport techniczny Google](https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/Gemma_Scope_2_Technical_Paper.pdf) · [Karta Scope 2 4B](https://huggingface.co/google/gemma-scope-2-4b-pt/blob/a0ffd6132a985bc84077a66d1a1033e10b604fa8/README.md)

Publiczne repozytoria Scope 2 mają licencję CC BY 4.0. Repozytoria bazowe są oznaczone w API jako `manual` gated pod warunkami Gemma. Publiczna odpowiedź API z listą plików nie potwierdza autoryzowanego pobierania. Do biegu potrzeba przyznanego dostępu do wskazanej bazy w istniejącym koncie i potwierdzenia go na docelowym hoście. [Warunki Gemma](https://ai.google.dev/gemma/terms) · [Baza 4B](https://huggingface.co/google/gemma-3-4b-pt) · [Baza 12B](https://huggingface.co/google/gemma-3-12b-pt) · [Baza 27B](https://huggingface.co/google/gemma-3-27b-pt)

Konfiguracje L17, L22 i L29 potwierdzają `model_name=google/gemma-3-4b-pt`, `architecture=jump_relu`, `width=16384`, `l0=60`. Wskazują na wyjście `model.layers.L.pre_feedforward_layernorm` i wyjście `model.layers.L.post_feedforward_layernorm`. W przypiętym indeksie bazy klucze wag mają prefiks `language_model.model.layers.`; indeks ma embedding `language_model.model.embed_tokens.weight`, bez osobnego `language_model.lm_head.weight`. Konfiguracja to `Gemma3ForConditionalGeneration` z 34 warstwami tekstowymi, szerokością 2560, MLP 10240 i oknem 1024. Końcowa kontrola dotyczy prefiksu modułów konkretnej wersji Transformers i współdzielenia embeddingu z głową logitów. Odczyt configu i indeksu na tym hoście powiódł się z aktualną konfiguracją uwierzytelnienia, a HEAD pierwszego shardu zwrócił przekierowanie 302. Shardu nie pobrano. [Przypięty config L17 plain](https://huggingface.co/google/gemma-scope-2-4b-pt/blob/a0ffd6132a985bc84077a66d1a1033e10b604fa8/transcoder/layer_17_width_16k_l0_medium/config.json) · [Config bazy 4B](https://huggingface.co/google/gemma-3-4b-pt/blob/cc012e0a6d0787b4adcc0fa2c4da74402494554d/config.json)

Źródłowe katalogi z przypiętymi rewizjami: [4B](https://huggingface.co/google/gemma-scope-2-4b-pt/tree/a0ffd6132a985bc84077a66d1a1033e10b604fa8) · [12B](https://huggingface.co/google/gemma-scope-2-12b-pt/tree/bbabd1e4a3964914f5bf0f5f99b56c2a2da09802) · [27B](https://huggingface.co/google/gemma-scope-2-27b-pt/tree/5bf702afc144f3ba57b65bb3f76b12616385a213)
