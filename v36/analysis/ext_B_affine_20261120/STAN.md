# EXT-B-AFF — STAN
- 2026-11-20 (agent): pobrane z google/gemma-scope-2-270m-pt na D:/models_dl/gs2_270m_l15_16k_small_affine/transcoder/: layer_15_width_16k_l0_medium_affine (główny, l0=60 = B0 `l0_medium`) i ..._l0_small_affine (opisowo, #760). Klucze: w_enc, b_enc, threshold, w_dec, b_dec, affine_skip_connection [640,640].
- run_affine.py (importuje zamrożony ext_B run.py, bez zmian), PREREG.md; selftest PASS. Krok LIGHT `b_aff` w tools/queue_chain.py + czekacz tools/waiter_b_aff.py.
- 12:45 pilot: bramka FVU PASS (medium_affine with_gain|W 0,152; small 0,195; bez skipu 0,172; Wᵀ 0,74 = błąd #760), ETA 0,32 h. FROZEN.json + commit + tag freeze/ext_B_aff/20261120. Czekacz waiter_b_aff uruchomiony (start przy wolnym ≥3 GiB, 2×60 s); wynik: result.json (zapis po dawce), log.txt (%), EXT_B_AFF_DONE/FAIL.
- UWAGA: niezależna recenzja przed startem NIE wykonana (limit) — do zrobienia przy analizie wyniku.
