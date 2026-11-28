# ANEKS_FVU (2026-11-19 ~22:10) — kalibracja bramki sanity FVU; hipotezy i pozostałe progi BEZ ZMIAN
Decyzja C (19.11 ~22:10). Bramka FVU>0,5 miała wykrywać złe podłączenie transkodera (zła konwencja daje FVU ~37,8), a nie oceniać transkodera z B v18. Zatrzymała B0 przy FVU 0,580 (with_gain).
Uzasadnienie: ten sam plik (models/ab_gs2_270m_l15/params.safetensors) i ta sama konwencja co w B v18 (wejście pre_feedforward_layernorm.output z gain, wyjście post_feedforward_layernorm.output). Jego FVU (centrowana) na 128 capture'ach B v18 wynosi 0,571 (fvu_check/fvu_B_captures.json).
Zmiana: próg bramki ≤0,65 (run.py, Site.choose_conv). Nic poza tym się nie zmienia.
gemma-2-2b L22 (Gemma Scope): offline nie da się tego policzyć (nie ma zapisanych aktywacji). Jeśli FVU >0,65, bramka zatrzyma bieg i C zdecyduje.
