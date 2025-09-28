#!/bin/bash --login
#SBATCH --job-name=sample_explanation_review_llama2_13b_trainset
#SBATCH --output=slurm_logs/sample_explanation_review_llama2_13b_trainset.out
#SBATCH --error=slurm_logs/sample_explanation_review_llama2_13b_trainset.err
#SBATCH --time=2-00:00:00
#SBATCH --partition=clip
#SBATCH --account=clip
#SBATCH --qos=medium
#SBATCH --mem=48gb
#SBATCH --gres=gpu:rtxa6000:1


set -x
module add cuda/8.0.44 cudnn/v5.1

name=sample_explanation_review_llama2_13b_trainset
model_name=llama2_13b_finetune_review
dataset=train

flag="--model_name $model_name
      --val_data_file data/${dataset}.jsonl
      --output_json_file test_models/$name/${dataset}_explanations.json
      --do_sampling 1
      --temperature 1.2
      --top_k 300
     "

process_flags="--input_json_file test_models/$name/${dataset}_explanations.json
      --output_json_file test_models/$name/${dataset}_explanations_processed.json
      --reads_json_lines 1
      --remove_labels 0
      "

awoe_flag="--model_name $model_name
      --input_json_file test_models/$name/${dataset}_explanations_processed.json
      --output_json_file test_models/$name/${dataset}_explanations_adjusted_woe.json
     "


mkdir -p test_models/$name

python3 -u test_review_explanation.py $flag

python3 -u utils/process_explanation_output.py $process_flags

python3 -u compute_adjusted_woe.py $awoe_flag
