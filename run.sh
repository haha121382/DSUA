#!/usr/bin/env bash
set -e

# 1. Source-model (white-box) attack: AGW on SYSU-MM01 (evaluates both Vis->IR and IR->Vis)
CUDA_VISIBLE_DEVICES=0 python dsua.py \
  --data ./data -s sysu_v2 -a AGW \
  --batch_size 32 --epoch 5 --max-eps 8 \
  --resume ./AGW/save_model/sysu_agw_best.t \
  --save-noise ./outputs/dsua_agw_sysu.pt

# 2. Source-model (white-box) attack: DDAG on RegDB
CUDA_VISIBLE_DEVICES=0 python dsua.py \
  --data ./data -s regdb_v2 -a DDAG \
  --batch_size 32 --epoch 5 --max-eps 8 \
  --resume ./DDAG/save_model/regdb_G_P_3_drop_0.2_4_8_lr_0.1_seed_0_best.t \
  --save-noise ./outputs/dsua_ddag_regdb.pt

# 3. Source-model (white-box) attack: DEEN on LLCM
# CUDA_VISIBLE_DEVICES=0 python dsua.py \
#   --data ./data -s llcm -a DEEN \
#   --batch_size 32 --epoch 5 --max-eps 8 \
#   --resume ./DEEN/save_model/llcm_deen_best.t

# 4. Cross-model transfer attack: AGW -> DDAG on SYSU-MM01
# CUDA_VISIBLE_DEVICES=0 python dsua.py \
#   --data ./data -s sysu_v2 -a AGW --resume ./AGW/save_model/sysu_agw_best.t \
#   --arch-test DDAG --resume2 ./DDAG/save_model/sysu_ddag_best.t \
#   --batch_size 32 --epoch 5 --max-eps 8

# 5. Cross-dataset transfer attack: SYSU-MM01 -> RegDB on AGW
# CUDA_VISIBLE_DEVICES=0 python dsua.py \
#   --data ./data -s sysu_v2 -t regdb_v2 -a AGW \
#   --resume ./AGW/save_model/sysu_agw_best.t \
#   --resume2 ./AGW/save_model/regdb_agw_best.t \
#   --batch_size 32 --epoch 5 --max-eps 8
