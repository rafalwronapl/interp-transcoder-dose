# Independent scientific release review of article B v36

28 November 2026. The larger-Gemma TEST, exact local FP32 and Gemma 270M edit-path tables agree with the record-level evidence. I approve the numerical results and their checkpoint-specific interpretation in the v36 paper. The historical v31 paper review covers the earlier matrices. This additional check covers the extension and the two controls.

I ran `python verification/check_v36_gemma.py` from the v36 release tree using NumPy and the packaged JSON records. The script independently reconstructs the metrics and all published paired intervals in these three tables from 4,999 resamples of lexical blocks. All checks passed at the printed precision.

- Four campaigns contributed 256 distinct TEST records each. The median full-patch signal was .4122, .7223, .7395 and .5303 logits for 4B capital, 4B SVA, 12B SVA and 27B capital. The first fell below the .5 threshold. In the three eligible cells Taylor beat TC at .05, IG4 beat TC at 1, and TC beat Taylor at 1 in two cells.
- Each of the three precision controls reproduced all 256 historical native margin changes by record ID. Taylor minus exact local FP32 absolute RMS was +.00071, -.00015 and -.00502 logits. Only the 27B pair-resampling interval excluded zero. Repeated countries restrict that interval's interpretation.
- The path comparison comprised 1,024 distinct contexts in 256 blocks. Pre-normalization minus post-normalization Taylor-to-TC gap differences were +.01698, +.00060 and +.00353 at doses .05, .5 and 1. The native and TC readouts agreed record-for-record at dose 1.

The manuscript discloses reused prompts, sequential checkpoint exposure and the unverified common freeze and 27B pre-TEST tag. These qualify the strength of cross-checkpoint inference. The checks use recorded measurements and do not rerun model inference. The original PDF's repository placeholder needs a public URL in the hosting release notes.

Authoritative inputs reside in the TEST campaign directories under `runs/GEMMA*B_RUNPOD*`, the three `runs/GEMMA*_EXACT32*/**/units` trees, and `runs/GEMMA270M_PATH_MAIN/units`. The validator names the cells, method contrasts, bootstrap seeds and expected printed values.
