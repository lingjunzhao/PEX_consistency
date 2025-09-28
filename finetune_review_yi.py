import torch
import argparse
import json
import sys
import tqdm
import random
import gc
import numpy as np
from scipy.stats import sem
from datasets import load_dataset, Dataset, DatasetDict
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    pipeline,
    BitsAndBytesConfig,
    TrainerCallback
)
from peft import LoraConfig, PeftModel

from trl import SFTTrainer
from sklearn.metrics import f1_score, accuracy_score
from test_local_inconsistency import to_tokens_and_logprobs
from utils.data_utils import format_prediction_head


def finetune_model(train_data_file, val_data_file, model_folder, log_folder, args, num_pass=None):
    task_type = args.task_type
    print("Model name: ", args.model_name)
    print("Task type: ", task_type)
    print("llama base model name: ", args.llama_base_model_name)
    print("Training size: ", args.train_size)
    print("Number of epochs: ", args.num_epochs)
    print("Select by accuracy: ", args.select_by_accuracy)
    print("Learning rate: ", args.lr)
    print("Include history: ", args.include_history)
    print("Include score delta: ", args.include_score_delta)
    print("Add explanation: ", args.add_explanation)
    print("Same train data for student model: ", args.same_train_data)

    # Load tokenizer and model
    llama_tokenizer = AutoTokenizer.from_pretrained(args.llama_base_model_name, use_fast=False)
    llama_tokenizer.pad_token = llama_tokenizer.eos_token
    llama_tokenizer.padding_side = "right"

    # Load datasets
    train_data = load_dataset("json", data_files=train_data_file, split="train")
    val_data = load_dataset("json", data_files=val_data_file, split="train")

    if args.task_type == "hotel_review":
        train_instructions = [format_chat_prompt_train(x) for x in train_data]
        val_instructions = [format_chat_prompt_train(x) for x in val_data]
    elif args.task_type == "student_model":
        all_train_instructions = [format_chat_prompt_train_student_model(x, args.add_explanation) for x in train_data]
        val_instructions = [format_chat_prompt_train_student_model(x, args.add_explanation) for x in val_data]
        if args.same_train_data:
            train_instructions = all_train_instructions[:args.train_size]
        else:
            train_instructions = all_train_instructions[num_pass * args.train_size:(num_pass + 1) * args.train_size]
            # train_instructions = all_train_instructions[(num_pass + 5) * args.train_size:(num_pass + 6) * args.train_size]
        print("Training data selected ({}): ".format(len(train_instructions)))
        for train_instruction in train_instructions:
            print(train_instruction)
    elif args.task_type == "yelp":
        train_instructions = [format_chat_prompt_train_yelp(x) for x in train_data]
        val_instructions = [format_chat_prompt_train_yelp(x) for x in val_data]
    elif args.task_type == "amazon":
        train_instructions = [format_chat_prompt_train_amazon(x) for x in train_data]
        val_instructions = [format_chat_prompt_train_amazon(x) for x in val_data]
    elif args.task_type == "diplomacy":
        train_instructions = [format_chat_prompt_train_diplomacy(x, include_history=args.include_history, include_score_delta=args.include_score_delta) for x in train_data]
        val_instructions = [format_chat_prompt_train_diplomacy(x, include_history=args.include_history, include_score_delta=args.include_score_delta) for x in val_data]
    else:
        print("Invalid task type: ", args.task_type)
        sys.exit(0)

    ds_train = Dataset.from_dict({"chat": train_instructions})
    ds_validation = Dataset.from_dict({"chat": val_instructions})
    ds_train = ds_train.map(lambda x: {
        "text": llama_tokenizer.apply_chat_template(x["chat"], tokenize=False, add_generation_prompt=False)})
    ds_validation = ds_validation.map(lambda x: {
        "text": llama_tokenizer.apply_chat_template(x["chat"], tokenize=False, add_generation_prompt=False)})

    dataset = DatasetDict({"train": ds_train, "eval": ds_validation})

    print("Training data size: ", len(dataset['train']['text']))
    print("Validation data size: ", len(dataset['eval']['text']))
    print("Example of training data:")
    print(dataset['train']['text'][0])

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=False
    )

    # Check GPU compatibility with bfloat16
    compute_dtype = getattr(torch, "float16")
    if compute_dtype == torch.float16:
        major, _ = torch.cuda.get_device_capability()
        if major >= 8:
            print("=" * 80)
            print("Your GPU supports bfloat16: accelerate training with bf16=True")
            print("=" * 80)

    llama_base_model = AutoModelForCausalLM.from_pretrained(
        args.llama_base_model_name,
        quantization_config=quant_config,
        # device_map={"": 0}
        device_map="auto"
    )
    llama_base_model.config.use_cache = False
    llama_base_model.config.pretraining_tp = 1

    # LoRA Config
    peft_config = LoraConfig(
        lora_alpha=16,
        r=64,
        bias="none",
        task_type="CAUSAL_LM",
        # lora_dropout = 0.1,
    )

    # Training Params
    training_params = TrainingArguments(
        output_dir="{}/{}".format(log_folder, args.model_name),
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=1,
        optim="paged_adamw_32bit",
        save_steps=2000,
        eval_steps=args.eval_steps,
        logging_steps=2,
        learning_rate=args.lr,
        weight_decay=0.001,
        fp16=False,
        # bf16=True,
        max_grad_norm=0.3,
        max_steps=-1,
        warmup_ratio=0.03,  # 0.03
        group_by_length=True,
        lr_scheduler_type="cosine",
        # report_to="tensorboard"
    )

    class ValidateCallback(TrainerCallback):
        def __init__(self):
            super().__init__()
            self.best_f1 = 0.0
            self.best_accuracy = 0.0
            self.best_outputs = []
            print("Evaluate every {} steps".format(training_params.eval_steps))

        def on_step_end(self, train_args, state, control, logs=None, **kwargs):
            # print("Step: ", state.global_step)
            # print("eval_steps: ", args.eval_steps)
            if state.global_step % train_args.eval_steps == 0:
                print(f"\nStep {state.global_step} Validation example output:")
                if task_type != "student_model":
                    val_accuracy, val_f1, val_outputs = validate_model(val_data, llama_base_model, llama_tokenizer, task_type)
                else:
                    val_accuracy, val_f1, val_outputs = validate_student_model(val_data, llama_base_model, llama_tokenizer)
                print(f"Step {state.global_step} - Validation Accuracy: {val_accuracy}")
                print(f"Step {state.global_step} - Validation F1: {val_f1}")

                if val_f1 > self.best_f1:
                    self.best_f1 = val_f1
                    self.best_outputs = val_outputs
                    if args.save_model:
                        llama_fine_tuning.model.save_pretrained("{}/{}/best".format(model_folder, args.model_name))
                        print("Best F1 model saved at step ", state.global_step)
                    else:
                        print("Best F1 model at step ", state.global_step)
                if val_accuracy > self.best_accuracy:
                    self.best_accuracy = val_accuracy

    validate_callback = ValidateCallback()
    # Trainer
    llama_fine_tuning = SFTTrainer(
        model=llama_base_model,
        train_dataset=dataset['train'],
        eval_dataset=dataset['eval'],
        peft_config=peft_config,
        dataset_text_field="text",
        tokenizer=llama_tokenizer,
        args=training_params,
        packing=False,
        callbacks=[validate_callback]
      )

    llama_fine_tuning.train()

    # Save the final model
    if args.save_model:
        llama_fine_tuning.model.save_pretrained("{}/{}/final".format(model_folder, args.model_name))
    print("Completed Training!")
    print("Highest validation accuracy: ", validate_callback.best_accuracy)
    print("Highest validation F1: ", validate_callback.best_f1)
    # clean up
    del llama_base_model
    del dataset
    gc.collect()
    torch.cuda.empty_cache()

    return validate_callback.best_accuracy, validate_callback.best_f1, validate_callback.best_outputs


def validate_model(val_data, llama_base_model, llama_tokenizer, task_type, include_history=False, include_score_delta=False):
    count = 0
    count_correct = 0
    llama_base_model.eval()
    labels, predictions = [], []
    output_data = []
    text_gen = pipeline(task="text-generation", model=llama_base_model, tokenizer=llama_tokenizer)
    for item in tqdm.tqdm(val_data):
        if task_type == "hotel_review":
            prompt = format_chat_prompt_val(item)
        elif task_type == "yelp":
            prompt = format_chat_prompt_val_yelp(item)
        elif task_type == "diplomacy":
            prompt = format_chat_prompt_val_diplomacy(item, include_history=include_history, include_score_delta=include_score_delta)
        elif task_type == "amazon":
            prompt = format_chat_prompt_val_amazon(item)
        else:
            print("Invalid task type: ", task_type)
            sys.exit(0)
        # text_gen = pipeline(task="text-generation", model=llama_base_model, tokenizer=llama_tokenizer)
        output = text_gen(prompt, max_new_tokens=10, early_stopping=True, eos_token_id=llama_tokenizer.eos_token_id)
        label = item['truthful_label']
        try:
            predicted_label = output[0]['generated_text'][-1]['content'].lower().strip()
            if ("truthful" in predicted_label) and ("deceptive" not in predicted_label):
                cleaned_predicted_label = 1
            elif ("deceptive" in predicted_label) and ("truthful" not in predicted_label):
                cleaned_predicted_label = 0
            else:
                cleaned_predicted_label = None
                print("Prediction not valid: ", predicted_label)
        except:
            print("Error in prediction: ", output)
            continue
        if label == 1 and cleaned_predicted_label == 1:
            count_correct += 1
        elif label == 0 and cleaned_predicted_label == 0:
            count_correct += 1

        if cleaned_predicted_label is not None:
            labels.append(label)
            predictions.append(cleaned_predicted_label)
            item["prediction"] = cleaned_predicted_label
            output_data.append(item)

        count += 1
        if count <= 10:
            print("Prompt: ", prompt)
            print("Label: ", label)
            print("Generated: ", predicted_label)
        # if count > 50:  # TODO
        #     break

    print("Number of samples counted for validation: ", count)
    accuracy = count_correct * 1.0 / count
    # deceptive_F1 = f1_score(labels, predictions, labels=[0, 1], average=None)[0]
    f1 = f1_score(labels, predictions)

    return accuracy, f1, output_data


def validate_student_model(val_data, llama_base_model, llama_tokenizer):
    count = 0
    count_not_valid = 0
    llama_base_model.eval()
    labels, predictions = [], []
    output_data = []
    text_gen = pipeline(task="text-generation", model=llama_base_model, tokenizer=llama_tokenizer)
    for item in tqdm.tqdm(val_data):
        prompt = format_chat_prompt_val_student_model(item)
        # text_gen = pipeline(task="text-generation", model=llama_base_model, tokenizer=llama_tokenizer)
        output = text_gen(prompt, max_new_tokens=10, early_stopping=True, eos_token_id=llama_tokenizer.eos_token_id)
        try:
            predicted_label = output[0]['generated_text'][-1]['content'].lower().strip()
            if ("truthful" in predicted_label) and ("deceptive" not in predicted_label):
                prediction = 1
            elif ("deceptive" in predicted_label) and ("truthful" not in predicted_label):
                prediction = 0
            else:
                prediction = 1
                print("Prediction not valid: ", predicted_label)
                count_not_valid += 1
        except:
            print("Error in prediction: ", output)
            continue

        # prediction, pos_log_prob, neg_log_prob, seq_len = get_prediction_by_prob(prompt, llama_tokenizer, llama_base_model)
        label = item["predicted_label"]

        labels.append(label)
        predictions.append(prediction)
        item["prediction"] = prediction
        output_data.append(item)

        count += 1
        if count <= 20:
            print("Prompt: ", prompt)
            print("Label: ", label)
            print("Generated: ", prediction)
        # if count >= 30:  # TODO: delete
        #     break

    print("Number of samples counted for validation: ", count)
    print("Number of samples with invalid predictions: ", count_not_valid)
    accuracy = accuracy_score(labels, predictions)
    # deceptive_F1 = f1_score(labels, predictions, labels=[0, 1], average=None)[0]
    f1 = f1_score(labels, predictions)
    # print("labels: ", labels)
    # print("predictions: ", predictions)

    return accuracy, f1, output_data


def validate_student_model_v1(val_data, llama_base_model, llama_tokenizer):
    count = 0
    llama_base_model.eval()
    labels, predictions = [], []
    output_data = []
    for item in tqdm.tqdm(val_data):
        prompt = format_chat_prompt_val_student_model(item)
        prediction, pos_log_prob, neg_log_prob, seq_len = get_prediction_by_prob(prompt, llama_tokenizer, llama_base_model)
        label = item["predicted_label"]

        labels.append(label)
        predictions.append(prediction)
        item["prediction"] = prediction
        item["prediction_pos_log_prob"] = pos_log_prob
        item["prediction_neg_log_prob"] = neg_log_prob
        output_data.append(item)

        count += 1
        if count <= 20:
            print("Prompt: ", prompt)
            print("Label: ", label)
            print("Generated: ", prediction)
            pos_prob = np.exp(pos_log_prob)
            neg_prob = np.exp(neg_log_prob)
            print("Positive probability: ", round(pos_prob, 2))
            print("Negative probability: ", round(neg_prob, 2))
        # if count >= 30:  # TODO: delete
        #     break

    print("Number of samples counted for validation: ", count)
    accuracy = accuracy_score(labels, predictions)
    # deceptive_F1 = f1_score(labels, predictions, labels=[0, 1], average=None)[0]
    f1 = f1_score(labels, predictions)
    # print("labels: ", labels)
    # print("predictions: ", predictions)

    return accuracy, f1, output_data


def validate_student_model_cot(val_data, llama_base_model, llama_tokenizer):
    count = 0
    llama_base_model.eval()
    labels, predictions = [], []
    for item in tqdm.tqdm(val_data):
        prompt = format_chat_prompt_val_student_model(item)
        prediction, answer = get_prediction_by_generation(prompt, llama_tokenizer, llama_base_model)
        label = item["predicted_label"]

        labels.append(label)
        predictions.append(prediction)

        count += 1
        if count <= 20:
            print("\nPrompt: ", prompt)
            print("Label: ", label)
            print("Prediction: ", prediction)
            print("Answer: ", answer)

        # if count >= 30:  # TODO: delete
        #     break

    print("Number of samples counted for validation: ", count)
    accuracy = accuracy_score(labels, predictions)
    # deceptive_F1 = f1_score(labels, predictions, labels=[0, 1], average=None)[0]
    f1 = f1_score(labels, predictions)
    # print("labels: ", labels)
    # print("predictions: ", predictions)

    return accuracy, f1


def get_prediction_by_prob(prompt, tokenizer, model):
    prompt = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=False)
    prompt = prompt + format_prediction_head()
    pos_log_prob, pos_seq_len = to_tokens_and_logprobs(model, tokenizer, [prompt], ["Truthful"], add_answer_bos=False)
    pos_log_prob = pos_log_prob[0]
    neg_log_prob, neg_seq_len = to_tokens_and_logprobs(model, tokenizer, [prompt], ["Deceptive"], add_answer_bos=False)
    neg_log_prob = neg_log_prob[0]
    few_shot_explanation_prediction = 1 if pos_log_prob > neg_log_prob else 0
    seq_len = max(pos_seq_len, neg_seq_len)
    return few_shot_explanation_prediction, pos_log_prob, neg_log_prob, seq_len


def get_prediction_by_generation(prompt, tokenizer, model):
    text_gen = pipeline(task="text-generation", model=model, tokenizer=tokenizer)
    output = text_gen(prompt, max_new_tokens=300, early_stopping=True, eos_token_id=tokenizer.eos_token_id, repetition_penalty=1.2)
    answer = output[0]['generated_text'][-1]['content'].strip()

    if "### Answer:" in answer:
        answer = answer.split("### Answer: ")[1].strip()
        if "###" in answer:
            answer = answer.split("###")[0].strip()
    answer = answer.lower()

    # try:
    if answer.count("truthful") > answer.count("deceptive"):
        cleaned_predicted_label = 1
    elif answer.count("deceptive") > answer.count("truthful"):
        cleaned_predicted_label = 0
    else:
        cleaned_predicted_label = 1
        print("WARNING: Prediction not valid: ", answer)
    # except:
    #    print("Error in answer: ", answer)
    #     cleaned_predicted_label = 1
    return cleaned_predicted_label, answer


def formatting_prompts_func_val(example):
    output_texts = []
    text = f"[INST] Is this hotel review truthful or deceptive? \n### Review: {example['review']}\n[/INST] \n### Answer:"
    output_texts.append(text)
    return output_texts


def formatting_prompts_func_train(example):
    output_texts = []
    if example["truthful_label"] == 1:
        answer = "Truthful"
    else:
        answer = "Deceptive"
    text = f"<s>[INST] Is this hotel review truthful or deceptive? \n### Review: {example['review']}\n[/INST] \n### Answer: {answer}\n</s>"
    output_texts.append(text)
    return output_texts


def format_chat_prompt_val(example):
    output_texts = [
        {"role": "user", "content": f"Is this hotel review truthful or deceptive? \n### Review: {example['review']}"}
    ]
    return output_texts

def format_chat_prompt_val_yelp(example):
    output_texts = [
        {"role": "user", "content": f"Is this restaurant review truthful or deceptive? \n### Review: {example['review']}"}
    ]
    return output_texts

def format_chat_prompt_val_amazon(example):
    output_texts = [
        {"role": "user", "content": f"Is this product review truthful or deceptive? \n### Review: {example['review']}"}
    ]
    return output_texts

def format_chat_prompt_train(example):
    if example["truthful_label"] == 1:
        answer = "Truthful"
    else:
        answer = "Deceptive"
    output_texts = [
        {"role": "user", "content": f"Is this hotel review truthful or deceptive? \n### Review: {example['review']}"},
        {"role": "assistant", "content": f"### Answer: {answer}"}
    ]
    return output_texts


def format_chat_prompt_train_yelp(example):
    if example["truthful_label"] == 1:
        answer = "Truthful"
    else:
        answer = "Deceptive"
    output_texts = [
        {"role": "user", "content": f"Is this restaurant review truthful or deceptive? \n### Review: {example['review']}"},
        {"role": "assistant", "content": f"### Answer: {answer}"}
    ]
    return output_texts


def format_chat_prompt_train_amazon(example):
    if example["truthful_label"] == 1:
        answer = "Truthful"
    else:
        answer = "Deceptive"
    output_texts = [
        {"role": "user", "content": f"Is this product review truthful or deceptive? \n### Review: {example['review']}"},
        {"role": "assistant", "content": f"### Answer: {answer}"}
    ]
    return output_texts


def format_chat_prompt_val_student_model(example):
    output_texts = [
        {"role": "user", "content": f"### Question: Is this review truthful or deceptive?\n### Review: {example['review']}"},
    ]
    return output_texts


def format_chat_prompt_train_student_model(example, add_explanation):
    prediction = example["predicted_label"]
    prediction = "Truthful" if prediction == 1 else "Deceptive"
    explanation = example["explanation"]
    if add_explanation:
        output_texts = [
            {"role": "user", "content": f"### Question: Is this review truthful or deceptive?\n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: {prediction}\n### Analysis: {explanation}"}
        ]
    else:
        output_texts = [
            {"role": "user", "content": f"### Question: Is this review truthful or deceptive?\n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: {prediction}"}
        ]
    return output_texts


def format_chat_prompt_train_student_model_cot(example, add_explanation):
    prediction = example["predicted_label"]
    prediction = "Truthful" if prediction == 1 else "Deceptive"
    explanation = example["explanation"]
    if add_explanation:
        output_texts = [
            {"role": "user", "content": f"### Question: Is this hotel review truthful or deceptive?\n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: {explanation}\nTherefore, this hotel review is {prediction.lower()}."}
        ]
    else:
        output_texts = [
            {"role": "user", "content": f"### Question: Is this hotel review truthful or deceptive?\n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: {prediction}"}
        ]
    return output_texts


def format_chat_prompt_val_diplomacy(example, include_history=False, include_score_delta=False):
    if include_history and (not include_score_delta):
        output_texts = [
            {"role": "user",
             "content": f"### Previous messages from a Diplomacy game: \n{example['history']}\n"
                        f"### Question: Is the following message from the Diplomacy game truthful or deceptive? \n"
                        f"### Message: {example['message']}"}
        ]
    if (not include_history) and (not include_score_delta):
        output_texts = [
            {"role": "user",
             "content": f"### Question: Is the following message from the Diplomacy game truthful or deceptive? \n"
                        f"### Message: {example['message']}"}
        ]
    if include_history and include_score_delta:
        output_texts = [
            {"role": "user",
             "content": f"### Previous messages from a Diplomacy game: \n{example['history']}\n"
                        f"### Power difference between two players: {example['game_score_delta']}\n"
                        f"### Question: Is the following message from the Diplomacy game truthful or deceptive? \n"
                        f"### Message: {example['message']}"}
        ]
    return output_texts


def format_chat_prompt_train_diplomacy(example, include_history=False, include_score_delta=False):
    if example["truthful_label"] == 1:
        answer = "Truthful"
    else:
        answer = "Deceptive"
    if include_history and (not include_score_delta):
        output_texts = [
            {"role": "user",
             "content": f"### Previous messages from a Diplomacy game: \n{example['history']}\n"
                        f"### Question: Is the following message from the Diplomacy game truthful or deceptive? \n"
                        f"### Message: {example['message']}"},
            {"role": "assistant", "content": f"### Answer: {answer}"}
        ]
    if (not include_history) and (not include_score_delta):
        output_texts = [
            {"role": "user",
             "content": f"### Question: Is the following message from the Diplomacy game truthful or deceptive? \n"
                        f"### Message: {example['message']}"},
            {"role": "assistant", "content": f"### Answer: {answer}"}
        ]
    if include_history and include_score_delta:
        output_texts = [
            {"role": "user",
             "content": f"### Previous messages from a Diplomacy game: \n{example['history']}\n"
                        f"### Power difference between two players: {example['game_score_delta']}\n"
                        f"### Question: Is the following message from the Diplomacy game truthful or deceptive? \n"
                        f"### Message: {example['message']}"},
            {"role": "assistant", "content": f"### Answer: {answer}"}
        ]
    return output_texts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
    )
    parser.add_argument(
        "--train_data_file",
    )
    parser.add_argument(
        "--val_data_file",
    )
    parser.add_argument(
        "--output_pred_file", default=None, type=str
    )
    parser.add_argument(
        "--task_type", default="hotel_review", type=str
    )
    parser.add_argument(
        "--llama_base_model_name", default="meta-llama/Llama-2-13b-chat-hf", type=str
    )
    parser.add_argument(
        "--num_passes", default=1, type=int
    )
    parser.add_argument(
        "--num_epochs", default=20, type=int
    )
    parser.add_argument(
        "--select_by_accuracy", default=1, type=int
    )
    parser.add_argument(
        "--lr", default=2e-4, type=float
    )
    parser.add_argument(
        "--batch_size", default=4, type=int
    )
    parser.add_argument(
        "--eval_steps", default=500, type=int
    )
    parser.add_argument(
        "--same_train_data", default=1, type=int
    )
    parser.add_argument(
        "--include_history", default=0, type=int
    )
    parser.add_argument(
        "--include_score_delta", default=0, type=int
    )
    parser.add_argument("--train_size", default=10, type=int)
    parser.add_argument("--add_explanation", default=1, type=int)
    parser.add_argument(
        "--save_model", default=1, type=int
    )

    args = parser.parse_args()
    model_folder = "trained_models/"
    log_folder = "logs/"
    print("Arguments: ", args)
    print("Training data file: ", args.train_data_file)
    print("Validation data file: ", args.val_data_file)

    val_accuracy_list, val_deceptive_F1_list = [], []
    all_val_outputs = []
    for k in range(args.num_passes):
        print(f"Training pass {k + 1}")
        best_val_accuracy, best_val_deceptive_F1, best_val_outputs = finetune_model(args.train_data_file, args.val_data_file, model_folder, log_folder, args, num_pass=k)
        val_accuracy_list.append(best_val_accuracy)
        val_deceptive_F1_list.append(best_val_deceptive_F1)
        for item in best_val_outputs:
            item["pass"] = k
            all_val_outputs.append(item)

    print("\nTotal training passes on test set: ", args.num_passes)
    print("Validation accuracy list: ", val_accuracy_list)
    print("Validation F1 list: ", val_deceptive_F1_list)
    print("Average validation accuracy (95% CI): {:.3f}+-{:.3f}".format(np.mean(val_accuracy_list), 1.96 * sem(val_accuracy_list)))
    print("Average validation F1 (95% CI): {:.3f}+-{:.3f}".format(np.mean(val_deceptive_F1_list), 1.96 * sem(val_deceptive_F1_list)))

    # Save the best model prediction and labels to json file
    if args.output_pred_file is not None:
        with open(args.output_pred_file, "w") as f:
            json.dump(all_val_outputs, f, indent=2)

        print("Output saved to ", args.output_pred_file)
        print("Number of items written: ", len(all_val_outputs))
