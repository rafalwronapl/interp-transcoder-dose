# ANEKS_FVU_TEKST_v2 — powrót do pierwotnego progu 0,50 w metryce tekstowej (decyzja koordynatora 20.11.2026 wg rekomendacji Fable, RECENZJA_FABLE_NOC §5.2 p.4, §7)

**Zmiana:** próg bramki FVU na zwykłym tekście (metryka z ANEKS_FVU_TEKST) 0,65 → **0,50**, czyli pierwotny próg z PREREG. Jedyna zmiana kodu: `run.py` l. 79 (i docstring l. 73). Metryka, teksty, konwencja min-FVU, hipotezy, nulle, dawki, analiza — bez zmian.

**Uzasadnienie:** próg 0,65 (ANEKS_FVU) dobrano po zobaczeniu wartości 0,580 w metryce na ostatnim tokenie B; po zmianie metryki (ANEKS_FVU_TEKST) nie ma powodu utrzymywać złagodzonego progu. W metryce tekstowej oba modele przechodzą pierwotne 0,50: gemma-3-270m L15 0,172 (with_gain, centr.; fvu_check/fvu_270m_text.json), gemma-2-2b L22 0,390 (no_gain; fvu_check/fvu_gemma2_variants.json).

**Uczciwy opis sekwencji (do artykułu B):** (1) ANEKS_FVU 19.11 22:12 — próg 0,50→0,65 w metryce B, po STOP, przed wynikami HB, próg dobrany po wartości; (2) ANEKS_FVU_TEKST 20.11 (plik 04:41, decyzja C ~05:10) — zmiana metryki na zwykły tekst, po wynikach B0 i po STOP gemma-2-2b (FVU B 0,80/0,96), przed wynikiem gemma-2-2b; (3) ten aneks — powrót do 0,50 w nowej metryce, przed jakimkolwiek wynikiem gemma-2-2b (bieg nieuruchomiony). B0 przeszedłby pierwotną bramkę w metryce tekstowej, ale bramka z jego biegu była liczona w metryce B z progiem 0,65.

**Selftest:** PASS (wszystkie 15 testów, w tym fvu_gate_text, fvu_gate_stop). sha w FROZEN.json (annexes).
