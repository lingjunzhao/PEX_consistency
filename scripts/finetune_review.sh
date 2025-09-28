#!/bin/bash --login

name=llama2_13b_finetune_review
flag="--model_name $name
      --train_data_file data/train.jsonl
      --val_data_file data/val.jsonl
     "

mkdir -p trained_models/$name

python3 -u finetune_review.py $flag
