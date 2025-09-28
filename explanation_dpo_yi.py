import os
import torch
import json
import tqdm
import argparse
import bitsandbytes as bnb

from transformers import AutoTokenizer, TrainingArguments, AutoModelForCausalLM, BitsAndBytesConfig, TrainerCallback
from datasets import load_dataset
from trl import DPOTrainer, DPOConfig
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from infer_dpo_explanation import infer_dpo_explanation


def find_all_linear_names(model):
    cls = bnb.nn.Linear4bit
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

    return list(lora_module_names)


def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
      f"trainable params: {trainable_params} || all params: {all_param} || trainables%: {100 * trainable_params / all_param}"
    )


def save_model(trainer, tokenizer, folder):
    trainer.save_model(folder)
    tokenizer.save_pretrained(folder)
    trainer.model.save_pretrained(folder)
    # trainer.model.config.save_pretrained(folder)


def validate_model(data_json_file, model, tokenizer, device="cuda"):
    with open(data_json_file, "r") as f:
        val_data = json.load(f)
    num_samples = len(val_data)
    print("Validate model using dataset from: {}".format(data_json_file))

    model.eval()
    count = 0
    for item in tqdm.tqdm(val_data):
        question = item["input"]
        inputs = tokenizer.encode(
            question,
            return_tensors="pt").to(device)

        generate_kwargs = dict(
            input_ids=inputs,
            max_new_tokens=500,
        )
        try:
            with torch.inference_mode():
                outputs = model.generate(**generate_kwargs)
        except:
            print("Error in generation")
            continue
        print("\n\nPrompt: ", question)
        print("\nAnswer:", tokenizer.decode(outputs[0, inputs.shape[1]:]))
        print("\nRef Chosen: ", item["chosen"])
        count += 1
        if count >= 10:
            break


def finetune_dpo(train_data_path, val_data_path, model_folder, log_folder, model_name, ref_model_name, args):
    print("Arguments: ", args)
    print("Ref model name: ", ref_model_name)
    # ref_model_name = "trained_models/llama2_13b_chat_finetune_review_v6_train_merged/final_merged_checkpoint"

    output_dir = "{}/{}".format(model_folder, model_name)
    best_folder = "{}/{}/best".format(model_folder, model_name)
    final_folder = "{}/{}/final".format(model_folder, model_name)

    train_data = load_dataset("json", data_files=train_data_path, split="train")
    # val_data = load_dataset("json", data_files=val_data_path, split="train")
    val_data = load_dataset("json", data_files=val_data_path, split='train[:20%]')
    val_data = val_data.rename_column("input", "prompt")
    print("Training data size: ", len(train_data))
    print("Validation data size: ", len(val_data))
    print("Example of training data:")
    print(train_data[0])
    print("Example of validation data:")
    print(val_data[0])

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(ref_model_name, torch_dtype=torch.bfloat16,
                                                 quantization_config=bnb_config, device_map="auto")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    print("Model generation config: ", model.generation_config)

    model_ref = AutoModelForCausalLM.from_pretrained(ref_model_name, torch_dtype=torch.bfloat16,
                                                     quantization_config=bnb_config, device_map="auto")

    if "yi" in ref_model_name:
        tokenizer = AutoTokenizer.from_pretrained("01-ai/Yi-1.5-9B-Chat", use_fast=False)
        print("Tokenizer from Yi model")
    else:
        tokenizer = AutoTokenizer.from_pretrained(ref_model_name, use_fast=False)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    vocab_size = tokenizer.vocab_size
    print("Vocab size: ", vocab_size)

    def find_invalid_token_ids(example):
        invalid_ids = {}
        for field in ["input", "chosen", "rejected"]:
            try:
                token_ids = tokenizer(example[field], truncation=True, padding=False)["input_ids"]
            except:
                print("field not found: ", field)
                print("example: ", example)
            bad = [tid for tid in token_ids if tid < 0 or tid >= vocab_size]
            if bad:
                invalid_ids[field] = bad
        return {"invalid_token_ids": invalid_ids}

    # Check for invalid token IDs in the training data
    checked = train_data.map(find_invalid_token_ids)
    # Filter for examples with any invalid IDs
    bad = checked.filter(lambda x: len(x["invalid_token_ids"]) > 0)
    # Print the invalid token IDs
    if len(bad) == 0:
        print("No invalid token IDs found in train data.")
    for i, ex in enumerate(bad):
        print(f"--- Example {i + 1} in train has valid token ids ---")
        for field, ids in ex["invalid_token_ids"].items():
            print(f"{field}: {ids}")
        if i >= 20:
            break  # limit output

    def return_prompt_and_responses(samples):
        return {
            "prompt": samples["input"],
            "chosen": samples["chosen"],
            "rejected": samples["rejected"],
        }

    original_columns = train_data.column_names

    train_data = train_data.map(
        return_prompt_and_responses,
        batched=True,
        remove_columns=original_columns
    )

    # training_args = TrainingArguments(
    training_args = DPOConfig(
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        max_grad_norm=0.3,
        num_train_epochs=args.num_epochs,  # make this larger
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        save_strategy="steps",
        evaluation_strategy="steps",
        metric_for_best_model=args.best_metric,
        learning_rate=args.lr,
        bf16=True,
        save_total_limit=6,
        logging_steps=1,
        output_dir=output_dir,
        optim="paged_adamw_32bit",
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        remove_unused_columns=False
    )

    peft_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=find_all_linear_names(model),
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    print_trainable_parameters(model)

    class ValidateCallback(TrainerCallback):
        def __init__(self):
            super().__init__()
            self.best_score = float('inf')
            print("Evaluate every {} steps".format(training_args.eval_steps))

        def on_step_end(self, args, state, control, logs=None, **kwargs):
            # print("Step: ", state.global_step)
            # print("eval_steps: ", args.eval_steps)
            if state.global_step % args.eval_steps == 0:
                # dpo_trainer.evaluate(val_data)
                print(f"\nStep {state.global_step} Validation example output:")
                validate_model(val_data_path, model, tokenizer)
                # if wer_score < self.best_score:
                #     self.best_score = wer_score
                #     save_model(dpo_trainer, tokenizer, best_folder)
                #     print("Best WER model saved at step ", state.global_step)
                #     print("Saved best model to: ", best_folder)

    class SaveCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            checkpoint_dir = os.path.join(args.output_dir, 'checkpoint-{}'.format(state.global_step))
            print("Saving model during training to: ", checkpoint_dir)
            save_model(dpo_trainer, tokenizer, checkpoint_dir)

    dpo_trainer = DPOTrainer(
        model,
        model_ref,
        # callbacks=[ValidateCallback(), SaveCallback()],
        callbacks=[ValidateCallback()],
        args=training_args,
        beta=0.1,
        train_dataset=train_data,
        eval_dataset=val_data,
        tokenizer=tokenizer,
        max_prompt_length=1024,
        max_length=2048,
    )

    # print(dpo_trainer.evaluate())
    dpo_trainer.train()
    # validate_model(val_data_path, model, tokenizer)

    save_model(dpo_trainer, tokenizer, final_folder)
    print("Final DPO Model saved to: ", final_folder)

    if (args.input_json_file is not None) and (args.output_json_file is not None):
        print("\nInput json file for inference: ", args.input_json_file)
        print("Output json file for inference: ", args.output_json_file)
        infer_dpo_explanation(args.input_json_file, args.output_json_file, model, tokenizer, -1, args.task_type, args.zero_shot)
        print("Inference finished. Results saved to: ", args.output_json_file)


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
        "--input_json_file", type=str, default=None, help="Input file containing the data"
    )
    parser.add_argument(
        "--output_json_file", type=str, default=None, help="Output file to save the results"
    )
    parser.add_argument(
        "--zero_shot",  # 1: not use examples, 0: use examples. 2: use one small example
        default=0,
        type=int,
    )
    parser.add_argument(
        "--task_type",
        default="review",
        type=str
    )
    parser.add_argument(
        "--is_hotel_review", default=1, type=int
    )
    parser.add_argument(
        "--lr", default=2e-4, type=float
    )
    parser.add_argument(
        "--num_epochs", default=20, type=int
    )
    parser.add_argument(
        "--save_steps", default=20, type=int
    )
    parser.add_argument(
        "--eval_steps", default=10, type=int
    )
    parser.add_argument(
        "--batch_size", default=2, type=int
    )
    parser.add_argument(
        "--warmup_ratio", default=0.05, type=float
    )
    parser.add_argument(
        "--lora_alpha", default=16, type=int
    )
    parser.add_argument(
        "--lora_rank", default=32, type=int
    )
    parser.add_argument(
        "--best_metric", default="eval_rewards/margins", type=str
    )
    parser.add_argument("--ref_model", default="llama_review", type=str)

    args = parser.parse_args()
    model_folder = "trained_models/"
    log_folder = "logs/"
    print("Training data file: ", args.train_data_file)
    print("Validation data file: ", args.val_data_file)
    print("Args: ", args)

    if args.ref_model == "llama_review":
        ref_model_name = "trained_models/llama2_13b_chat_finetune_review_v6_train_merged/final_merged_checkpoint"
    elif args.ref_model == "mistral_review":
        ref_model_name = "trained_models/mistral_7b_finetune_review_merged/final_merged_checkpoint"
    elif args.ref_model == "yi_review":
        ref_model_name = "trained_models/yi9B_finetune_review_merged/final_merged_checkpoint"
    elif args.ref_model == "llama_yelp":
        ref_model_name = "trained_models/llama2_13b_chat_finetune_yelp_merged/final_merged_checkpoint"
    elif args.ref_model == "mistral_yelp":
        ref_model_name = "trained_models/mistral_7b_finetune_yelp_merged/final_merged_checkpoint"
    elif args.ref_model == "mistral_amazon":
        ref_model_name = "trained_models/mistral_7b_finetune_amazon_merged/final_merged_checkpoint"
    elif args.ref_model == "llama_amazon":
        ref_model_name = "trained_models/llama13_finetune_amazon_merged/final_merged_checkpoint"
    elif args.ref_model == "yi_amazon":
        ref_model_name = "trained_models/yi9B_finetune_amazon_merged/final_merged_checkpoint"
    else:
        print("Invalid ref_model name: ", args.ref_model)
        exit(0)

    finetune_dpo(args.train_data_file, args.val_data_file, model_folder, log_folder, args.model_name, ref_model_name, args)
    print("Finished running DPO model.")
