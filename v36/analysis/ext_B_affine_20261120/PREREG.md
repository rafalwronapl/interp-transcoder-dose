# EXT-B-AFF — transkoder z afinicznym skipem jako komparator na kohorcie B0 (PREREG, 2026-11-20)

Źródło: docs/audyty_2026-11-20/NOWOSC_FABLE_A_B_EVAL.md pkt 8 (SAELens #760: gemma-3-270m L15 16k small_affine FVE 78,6%).
Teza B (TC gorszy od zera przy dawce 0,05, dobry przy pełnej) jest dotąd pokazana tylko dla wariantów bez skipu.

**Pliki** (google/gemma-scope-2-270m-pt, D:/models_dl/gs2_270m_l15_16k_small_affine/transcoder/):
- główny `layer_15_width_16k_l0_medium_affine` (l0=60, ta sama szerokość i L0 co B0 = `..._l0_medium` bez skipu);
- opisowo `layer_15_width_16k_l0_small_affine` (l0=20, wariant z #760).

**Model:** T_aff(x) = JumpReLU(x) @ W_dec + b_dec + x @ W_skip. Orientacja W_skip (W/Wᵀ, por. #760/#761) i konwencja wejścia
(with_gain/no_gain) = min FVU na zwykłym tekście (GATE_TXT z ext_B run.py, wszystkie tokeny, centrowane globalnie).
**Bramka:** FVU głównego ≤ 0,50, inaczej STOP (EXT_B_AFF_FAIL). Wariant bez skipu: konwencja with_gain z B0.

**Kohorta:** bloki TEST B0 (64 bloki × 2 szablony × 2 kierunki = 256 rekordów, run.name_blocks, SEED 20261119), dawki 0,05…2,
interwencja, odczyt (she−he) i ridge (fit_gemma-3-270m.npz) identyczne jak EXT-B. Zamrożony run.py tylko importowany.
Bez nulli HB3. Bootstrap blokowy 4 999, CI 95%. Metryka rel_rms względem natywnego Δ.

**Hipotezy (rozstrzygające):**
- HA1 (odwrócenie znika): przy 0,05 rel_rms(TC_aff) − rel_rms(zero), CI hi < 0.
- HA2 (HB1 mała dawka): przy 0,05 Taylor − TC_aff, CI hi < 0.
- HB1_aff = HA2 i przy 1,0 TC_aff − Taylor CI hi < 0. HB2_aff: przy 1,0 TC_aff < zero i TC_aff < ridge (CI hi < 0).
- Opisowo: TC_aff − TC (bez skipu) przy 0,05 i 1,0; wariant small_affine; replikacja rel_rms Taylor/TC względem result_gemma-3-270m.json.

**Werdykt:** HA1 tak → zawęzić tezę B („gorszy od zera przy małej dawce” tylko dla wariantów bez skipu). HA1 nie → teza
rozszerzona na wariant afiniczny; HB1_aff/HB2_aff raportowane jak w B0.
**Prognoza:** HA1 tak 55% (człon liniowy powinien dawać sensowną odpowiedź przy małej dawce); HA2 tak 60%; HB2_aff tak 70%.

**Wykonanie:** pilot (32 rekordy, 1 dawka; ETA < 1 h), zapis result.json po każdej dawce, postęp % w log.txt, krok LIGHT `b_aff`
w tools/queue_chain.py (wolne ≥ 3 GiB). Lekki model (270M), bez wpływu na ciężki łańcuch.
