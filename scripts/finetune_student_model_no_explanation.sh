#!/bin/bash --login

name=finetune_student_model_13b_pred_s10
flag="--model_name $name
      --task_type student_model
      --llama_base_model_name meta-llama/Llama-2-13b-chat-hf
      --lr 2e-4
      --num_epochs 100
      --batch_size 1
      --eval_steps 200
      --save_model 0
      --add_explanation 0
      --num_passes 5
      --train_size 10
      --train_data_file test_models/test_review_llama2_13b_explanation_valset/valtrain_explanations_sft.json
      --val_data_file test_models/test_review_llama2_13b_explanation_testset/test_explanations_sft.json
      --output_pred_file trained_models/$name/output_predictions.json
     "

mkdir -p trained_models/$name

python3 -u finetune_review.py $flag
