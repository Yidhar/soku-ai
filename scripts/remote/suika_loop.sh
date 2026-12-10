#!/bin/bash
# Resume Suika until it has 400 updates; a crash just starts the next attempt from latest.pt.
cd ~/soku-ai; export DISPLAY=:99 PYTHONPATH=python
pgrep -x Xvfb >/dev/null || (nohup Xvfb :99 -screen 0 640x480x16 -nolisten tcp >/dev/null 2>&1 &)
for attempt in 1 2 3 4 5 6 7 8; do
  done=$(venv/bin/python -c "import torch; print(torch.load(\"data/p10_v10_9_suika/latest.pt\",map_location=\"cpu\",weights_only=False)[\"training\"][\"updates\"])")
  [ "$done" -ge 400 ] && break
  left=$((400-done))
  echo "$(date +%H:%M:%S) attempt $attempt from update $done" >> data/suika_loop.log
  venv/bin/python -u run_ppo.py --out-dir data/p10_v10_9_suika --init-from data/p10_v10_9_suika/latest.pt --kl-anchor data/v10_bc_9_suika.pt --p1-char 9 --schedule league --com-fraction 0.25 --opponent-pool data/p7_r4_prodeck_18_utsuho/best.pt data/p7_r3_8_yukari/best.pt data/p7_r3_4_patchouli/best.pt data/p7_r4_prodeck_1_marisa/best.pt data/p7_r3_2_sakuya/best.pt data/p7_r3_13_iku/best.pt data/p10b_v10_18_utsuho_r10/best.pt data/p10_v10_5_youmu/best.pt data/p10_v10_0_reimu/best.pt data/p10_v10_6_remilia/best.pt data/v10_bc_all.pt data/v10_bc_0_reimu.pt data/v10_bc_1_marisa.pt data/v10_bc_2_sakuya.pt data/v10_bc_4_patchouli.pt data/v10_bc_5_youmu.pt data/v10_bc_6_remilia.pt data/v10_bc_8_yukari.pt data/v10_bc_13_iku.pt data/v10_bc_18_utsuho.pt --eval-pool data/p7_r5_polish_0_reimu/best.pt data/p7_r4_prodeck_6_remilia/best.pt data/roster_models_backup_v8ppo_1208/char_1.pt data/roster_models_backup_v8ppo_1208/char_9.pt data/p9_v8_5_youmu_s2/best.pt data/p9_v8_18_utsuho_s2/best.pt --eval-com-opponents 15,6,1,4,18,2 --opponents 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 --eval-matches 12 --eval-com-matches 6 --workers 4 --rollout-steps 3072 --chunk 32 --batch-chunks 8 --epochs 2 --train-threads 8 --lr 3e-5 --entropy-coef 0.002 --kl-coef 0.05 --kl-final 0.025 --anneal-steps 4000000 --snapshot-every 20 --eval-every 40 --seed 17 --reward-profile clean_v9 --aggression-range 0.9,1.2 --prioritize-com --updates $left --async-sampling --random-decks >> data/p10_v10_9_suika.log 2>> data/p10_v10_9_suika.err
done
echo "$(date +%H:%M:%S) loop ended at update $done" >> data/suika_loop.log
