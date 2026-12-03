# Wyniki rozszerzenia Sekcji 4 Artykułu B ($N=1 \to N=5$ komórek)

## Eksperyment A: Wielomodelowy test własnego jakobianu transkodera ($c = 0.01$)

| Komórka | L0 | s = ||d||/||z|| (med) | Lin. Nat vs Tay | TC Jac dense RMS [95% CI] | Sign dense (%) | TC Jac top-4 enc RMS [95% CI] | Sign enc (%) |
| :--- | :-: | :-: | :-: | :--- | :-: | :--- | :-: |
| Gemma-3-270M L15 pronoun | 35.9 | 0.0040 | 0.0226 | 1.232 [1.044, 1.446] | 70.3% | 0.903 [0.839, 0.983] | 86.8% |
| Gemma-2-2B L22 SVA | 45.3 | 0.0046 | 0.0121 | 0.646 [0.588, 0.710] | 82.0% | 0.236 [0.210, 0.267] | 78.8% |
| Llama-3.2-1B L14 IOI | 19.1 | 0.0038 | 0.0041 | 0.388 [0.317, 0.476] | 81.6% | 0.519 [0.446, 0.613] | 79.4% |
| Qwen3-0.6B L22 capital | 10.3 | 0.0057 | 0.0073 | 0.677 [0.578, 0.800] | 82.8% | 0.946 [0.842, 1.051] | 85.4% |
| Llama-3.2-1B L11 SVA | 27.8 | 0.0043 | 0.0101 | 1.119 [1.005, 1.251] | 65.2% | 1.230 [1.121, 1.348] | 72.7% |

## Eksperyment B: Geometria błędu przy $c = 1.0$ (wektor vs odczyt i nulle kierunkowe)

| Komórka | Vec RMS (TC / Ridge) | Readout RMS (TC / Ridge) | Inwersja? | TC / Iso null (p) | TC / Perm null (p) |
| :--- | :---: | :---: | :-: | :--- | :--- |
| Gemma-3-270M L15 pronoun | 0.570 / 0.451 | 0.101 / 0.269 | TAK | 0.111x (p=0.030) | 0.804x (p=0.015) |
| Gemma-2-2B L22 SVA | 0.742 / 0.781 | 0.187 / 0.202 | NIE | 2.502x (p=1.000) | 0.629x (p=0.015) |
| Llama-3.2-1B L14 IOI | 0.556 / 0.939 | 0.144 / 0.887 | NIE | 2.080x (p=1.000) | 1.768x (p=1.000) |
| Qwen3-0.6B L22 capital | 0.586 / 0.911 | 0.283 / 0.622 | NIE | 1.892x (p=1.000) | 1.637x (p=1.000) |
| Llama-3.2-1B L11 SVA | 0.592 / 0.792 | 1.194 / 0.431 | TAK | 15.834x (p=1.000) | 0.800x (p=0.015) |

## Eksperyment C1: Natywny rzadki baseline MLP przy dopasowanym $L_0$ ($c = 1.0$)

| Komórka | Dopasowane L0 | Publiczny TC (RMS) | Natywny top-L0 wg |dh| (RMS) | Natywny top-L0 wg |dh|·||w_down|| (RMS) |
| :--- | :-: | :-: | :-: | :-: |
| Gemma-3-270M L15 pronoun | 36 | 0.101 | 0.058 | 0.057 |
| Gemma-2-2B L22 SVA | 45 | 0.187 | 0.126 | 0.168 |
| Llama-3.2-1B L14 IOI | 19 | 0.144 | 0.150 | 0.148 |
| Qwen3-0.6B L22 capital | 10 | 0.283 | 0.285 | 0.265 |
| Llama-3.2-1B L11 SVA | 28 | 1.194 | 0.549 | 0.622 |
