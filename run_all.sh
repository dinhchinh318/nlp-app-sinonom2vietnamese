#!/usr/bin/env bash
set -e
python preprocessing.py --input data.csv --output data_processed --seed 42
python train.py --data_dir data_processed --output_dir model_output --epochs 5 --batch 8 --grad_accum 2 --lr 3e-5
python eval_model.py --model_dir model_output/best_model --data_dir data_processed --split test --output_dir eval_results
python app.py --model_dir model_output/best_model
