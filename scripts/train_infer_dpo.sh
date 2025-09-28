#!/bin/bash --login

name=llama2_13b_train_infer_dpo
train_process_name=sample_explanation_review_llama2_13b_trainset
val_process_name=sample_explanation_review_llama2_13b_valset

sft_model_name=llama2_13b_finetune_review
base_model_name=meta-llama/Llama-2-13b-chat-hf
process_name=test_review_llama2_13b_explanation_valset

train_process_flag="--input_json_file test_models/$train_process_name/train_explanations_adjusted_woe.json
      --output_json_file trained_models/$name/train_dpo.json
      --percentage 0.1
      --num_pairs 8
      --model llama13
      "
val_process_flag="--input_json_file test_models/$val_process_name/val_explanations_adjusted_woe.json
      --output_json_file trained_models/$name/val_dpo.json
      --percentage 0.1
      --num_pairs 8
      --model llama13
      "

flag="--model_name $name
      --train_data_file trained_models/$name/train_dpo.json
      --val_data_file trained_models/$name/val_dpo.json
      --input_json_file test_models/$process_name/val_explanations_woe.json
      --output_json_file trained_models/$name/inferred_explanation.json
      --num_epochs 1
      --save_steps 600
      --eval_steps 300
      --batch_size 2
      --lr 2e-4
      --best_metric eval_rewards/accuracies
     "

process_flags="--input_json_file trained_models/$name/inferred_explanation.json
      --output_json_file trained_models/$name/val_explanations_processed.json
      --dpo_format 0
      "

awoe_flag="--model_name $sft_model_name
      --base_model_name $base_model_name
      --input_json_file trained_models/$name/val_explanations_processed.json
      --output_json_file trained_models/$name/val_explanations_adjusted_woe.json
     "

student_flags="--input_json_file trained_models/$name/val_explanations_adjusted_woe.json
      --input_label_file test_models/$process_name/val_explanations_adjusted_woe.json
      --output_json_file trained_models/$name/valtrain_explanations_dpo.json
      --ref_json_file test_models/$process_name/valtrain_explanations_sft.json
      --metric adjusted_woe_score
      "

mkdir -p trained_models/$name

python3 -u utils/merge_peft_adapters.py

python3 -u utils/generate_dpo_dataset.py $train_process_flag
python3 -u utils/generate_dpo_dataset.py $val_process_flag

python3 -u explanation_dpo.py $flag

python3 -u utils/process_explanation_output.py $process_flags

python3 -u compute_adjusted_woe.py $awoe_flag

python3 -u utils/prepare_student_model_dataset.py $student_flags
