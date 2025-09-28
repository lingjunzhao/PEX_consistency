#!/bin/bash --login

name=compute_pex_example
model_name=llama2_13b_finetune_review

flag="--model_name $model_name
      --input_json_file data/val_explanations_processed.json
      --output_json_file test_models/$name/val_explanations_adjusted_woe.json
     "

mkdir -p test_models/$name
python3 -u compute_adjusted_woe.py $flag
