#!/bin/bash --login

name=test_review_llama2_13b_explanation_testset
model_name=llama2_13b_finetune_review
dataset=test

flag="--model_name $model_name
      --val_data_file data/${dataset}.jsonl
      --output_json_file test_models/$name/${dataset}_explanations.json
     "

process_flags="--input_json_file test_models/$name/${dataset}_explanations.json
      --output_json_file test_models/$name/${dataset}_explanations_processed.json
      --reads_json_lines 1
      "

awoe_flag="--model_name $model_name
      --input_json_file test_models/$name/${dataset}_explanations_processed.json
      --output_json_file test_models/$name/${dataset}_explanations_adjusted_woe.json
     "

train_flag="--input_json_file test_models/$name/${dataset}_explanations_adjusted_woe.json
      --input_label_file test_models/$name/${dataset}_explanations_adjusted_woe.json
      --output_json_file test_models/$name/test_explanations_sft.json
     "

mkdir -p test_models/$name

python3 -u explain_cons/test_review_explanation.py $flag

python3 -u explain_cons/utils/process_explanation_output.py $process_flags

python3 -u explain_cons/compute_adjusted_woe.py $awoe_flag

python3 -u explain_cons/utils/prepare_student_model_dataset.py $train_flag
