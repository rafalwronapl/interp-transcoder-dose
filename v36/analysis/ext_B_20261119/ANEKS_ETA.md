# ANEKS_ETA — budżet czasu EXT-B gemma-2-2b (20.11.2026)
Pilot 20.11 07:27 (pilot_gemma-2-2b.json): equiv_ok=True (insert vs zpatch 3,8e-6; grad_rel_err 4,4e-4), FVU zwykły tekst no_gain 0,390 < 0,50 (PASS, ANEKS_FVU_TEKST_v2), FVU ost. tokenu B tylko opisowo.
Jedyne zablokowane kryterium: eta_h 3,014 > 3 (przekroczenie 0,5%, marginalne, techniczne).
Decyzja C (wcześniejsza: podnosić budżety, gdy pilot OK): próg ETA 3 -> 4,5 h w run.py (linia bramki pilota). Bez zmian w metodzie/kryteriach; pilot nie jest powtarzany (plik pilota zachowany).
FROZEN.json sha run.py dotyczy wersji sprzed aneksu (jak poprzednie aneksy).
