python scripts/MC_main.py --task_type "time_until_events" \
  --HO_hidden_channels 24 \
  --test_idx_lst 2 --input_time_scale 60 --RandSeedNumber 12345 \
  --dropout 0.4 --edge_attr_gamma 10.0 --batch_size 16 \
  --label_cutoff_time 30 --corr_loss_factor 0.1 --weighted_loss_factor 20.0 \
  --scheduler_name "cosine" --learning_rate 1e-2 --EpochNum 200 \
  --time_emb_type "concat"
