#DDAG

CUDA_VISIBLE_DEVICES=0 python dsua.py --data data -s regdb_v2  --batch_size 32  --resume DDAG/save_model/regdb_G_P_3_drop_0.2_4_8_lr_0.1_seed_0_best.t  --max-eps 8 
