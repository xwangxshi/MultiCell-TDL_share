# alignment task should not use --time_emb_type --node_type_mode
python scripts/MC_main.py --task_type "alignment" --train_idx 1 --test_idx_lst 2 --num_layers 3 \
  --hidden_channels 8 --HO_hidden_channels 8 --dropout 0.0 \
  --edge_attr_gamma 10.0 --scheduler_name "cosine" --EpochNum 500 --learning_rate 2e-3 --RandSeedNumber 12345
