# Kontrola exact32 na RunPodzie

12B SVA L31 i 27B capitals L40 mają po 256 rekordów i 128 zaplanowanych forwardów przy dawce 0,05. Przy każdej partii worker odtwarza poprzedni natywny margines. Wagi transkodera są zbędne, bo jego zapisane predykcje stanowią odniesienie.

Na hoście z Torch 2.4.1+cu124 utwórz środowisko poleceniem python3 -m venv --system-site-packages .gemma. Zainstaluj w nim transformers==4.53.3 accelerate==1.9.0 safetensors==0.5.3. Z katalogu pakietu uruchom .gemma/bin/python stage.py z dostępem HF do checkpointu. Skrypt pobierze przypięte pliki i utworzy migawkę dla tego hosta. Po uzyskaniu niezależnej zgody na tę migawkę uruchom polecenie poniżej.

    PYTHONUTF8=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .gemma/bin/python -m research_checks launch --snapshot admission_exact32/snapshot.json --review admission_exact32/review.json

Wcześniejszy 12B działał na A6000 48 GB, a 27B na A100 80 GB. Same wagi zajmują około 23 i 52 GiB. Dla osobnych podów przewidź odpowiednio około 40 i 80 GB woluminu.
