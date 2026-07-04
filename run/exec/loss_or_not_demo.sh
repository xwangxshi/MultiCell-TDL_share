python scripts/MC_main.py --task_type "loss_or_not" \
  --HO_hidden_channels 24 \
  --dropout 0.5 --edge_attr_gamma 10.0 --test_idx_lst 1 --input_time_scale 60 \
  --scheduler_name "cosine" --EpochNum 200 --learning_rate 5e-3 --RandSeedNumber 12345 \
  --time_emb_type "concat"
