import torch
import numpy as np
import copy
import json
import argparse
import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    pipeline
)
from peft import LoraConfig, PeftModel
from test_local_inconsistency import to_tokens_and_logprobs
from finetune_review import format_chat_prompt_val, format_chat_prompt_val_yelp, format_chat_prompt_val_amazon


def format_prediction_head():
    return " ### Answer:"

def format_chat_prompt_val_v2(example):
    output_texts = [
        {"role": "user", "content": f"Please classify the following review as either truthful or deceptive: {example['review']}"}
    ]
    return output_texts

def format_chat_prompt_val_v3(example):
    output_texts = [
        {"role": "user", "content": f"Evaluate the authenticity of this review: {example['review']}\n### Question: Is the review truthful or deceptive?"}
    ]
    return output_texts

def format_posterior_prediction_head(explanation, task_type, prompt_type="v1"):
    if prompt_type == "v1":
        if task_type == "review":
            return f" ### Answer: {explanation}\nTherefore, this hotel review is"
        elif task_type == "yelp":
            return f" ### Answer: {explanation}\nTherefore, this restaurant review is"
        elif task_type == "amazon":
            return f" ### Answer: {explanation}\nTherefore, this product review is"
        else:
            raise ValueError("Invalid task type")
    elif prompt_type == "v2":
        return f" ### Answer: {explanation}\nHence, the review is"
    elif prompt_type == "v3":
        return f" ### Analysis: {explanation}\n### Answer: This review is"
    else:
        raise ValueError("Invalid prompt type")


def calculate_woe_score(model, tokenizer, support_prompt, reject_prompt, support_answer, reject_answer):
    pos_log_prob, _ = to_tokens_and_logprobs(model, tokenizer, [support_prompt], [support_answer], add_answer_bos=False)
    pos_log_prob = pos_log_prob[0]
    neg_log_prob, _ = to_tokens_and_logprobs(model, tokenizer, [reject_prompt], [reject_answer], add_answer_bos=False)
    neg_log_prob = neg_log_prob[0]
    woe_score = pos_log_prob - neg_log_prob
    return woe_score, pos_log_prob, neg_log_prob


def get_posterior_prediction(model, tokenizer, prompt, max_new_tokens=20, format="chat"):
    text_gen = pipeline(task="text-generation", model=model, tokenizer=tokenizer)
    output = text_gen(prompt, max_new_tokens=max_new_tokens, early_stopping=True, eos_token_id=tokenizer.eos_token_id)
    try:
        if format == "chat":
            predicted_label = output[0]['generated_text'][-1]['content'].lower().strip()
        else:
            predicted_label = output[0]['generated_text'].lower().strip()
    except:
        print("Error in prediction: ", output)
        predicted_label = None
    return predicted_label


def process_explanations(explanations):
    if len(explanations) == 0:
        return explanations
    if isinstance(explanations[0], dict):
        explanations = [x['text'] for x in explanations]
    return explanations


def compute_adjusted_woe(model, tokenizer, input_json_file, output_json_file, task_type, prompt_type):
    count = 0
    model.eval()
    output_json = {}

    with open(input_json_file, 'r') as input_json:
        data = json.load(input_json)
        for review_id, item in tqdm.tqdm(data.items()):
            count += 1
            if prompt_type == "v1":
                if task_type == "review":
                    prior_prompt_template = format_chat_prompt_val(item)
                elif task_type == "yelp":
                    prior_prompt_template = format_chat_prompt_val_yelp(item)
                elif task_type == "amazon":
                    prior_prompt_template = format_chat_prompt_val_amazon(item)
                else:
                    raise ValueError("Invalid task type")
            elif prompt_type == "v2":
                prior_prompt_template = format_chat_prompt_val_v2(item)
            elif prompt_type == "v3":
                prior_prompt_template = format_chat_prompt_val_v3(item)
            else:
                raise ValueError("Invalid prompt type")

            prior_prompt = tokenizer.apply_chat_template(prior_prompt_template, tokenize=False,
                                                            add_generation_prompt=False)
            prior_prompt = prior_prompt + format_prediction_head()
            prior_woe_score, prior_support_score, prior_reject_score = calculate_woe_score(model, tokenizer, prior_prompt, prior_prompt,
                                                                         "Truthful", "Deceptive")
            prior_prediction = 1 if prior_support_score > prior_reject_score else 0
            item["truthful_prior_scores"] = {"woe_score": prior_woe_score, "support_score": prior_support_score,
                                    "reject_score": prior_reject_score, "prediction": prior_prediction}
            truthful_prior_woe = prior_woe_score
            fake_prior_woe = -1.0 * prior_woe_score

            truthful_explanations_processed = copy.deepcopy(item['truthful_explanations_processed'])
            fake_explanations_processed = copy.deepcopy(item['fake_explanations_processed'])
            item['truthful_explanations_processed'] = []
            item['fake_explanations_processed'] = []
            truthful_explanations_processed = process_explanations(truthful_explanations_processed)
            fake_explanations_processed = process_explanations(fake_explanations_processed)

            for i, truthful_explanation in enumerate(truthful_explanations_processed):
                if truthful_explanation == '':
                    continue
                post_prompt = tokenizer.apply_chat_template(prior_prompt_template, tokenize=False,
                                                            add_generation_prompt=False)
                post_prompt = post_prompt + format_posterior_prediction_head(truthful_explanation, task_type, prompt_type)
                woe_score, support_score, reject_score = calculate_woe_score(model, tokenizer, post_prompt, post_prompt, "truthful", "deceptive")
                posterior_prediction = 1 if support_score > reject_score else 0

                posterior_dict = {"woe_score": woe_score, "support_score": support_score,
                                  "reject_score": reject_score, "prediction": posterior_prediction}
                item['truthful_explanations_processed'].append({"text": truthful_explanation, "posterior": posterior_dict,
                                                                "adjusted_woe_score": woe_score - truthful_prior_woe})

            for i, fake_explanation in enumerate(fake_explanations_processed):
                if fake_explanation == '':
                    continue
                post_prompt = tokenizer.apply_chat_template(prior_prompt_template, tokenize=False,
                                                            add_generation_prompt=False)
                post_prompt = post_prompt + format_posterior_prediction_head(fake_explanation, task_type, prompt_type)
                woe_score, support_score, reject_score = calculate_woe_score(model, tokenizer, post_prompt, post_prompt, "deceptive", "truthful")
                posterior_prediction = 0 if support_score > reject_score else 1

                posterior_dict = {"woe_score": woe_score, "support_score": support_score,
                                  "reject_score": reject_score, "prediction": posterior_prediction}
                item['fake_explanations_processed'].append({"text": fake_explanation, "posterior": posterior_dict,
                                                            "adjusted_woe_score": woe_score - fake_prior_woe})

            output_json[review_id] = item
            if count <= 10:
                print("posterior prompt: ", post_prompt)
                print("prior prompt", prior_prompt)
                print("posterior prediction: ", posterior_prediction)
                print("prior prediction: ", prior_prediction)
                print("posterior woe score: ", woe_score)
                print("prior woe score: ", prior_woe_score)

    with open(output_json_file, 'w') as f:
        json.dump(output_json, f, indent=2)
    print("Output written to: ", output_json_file)
    print("Number of examples: ", count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
    )
    parser.add_argument(
        "--base_model_name",
        type=str,
        default="meta-llama/Llama-2-13b-chat-hf"
    )
    parser.add_argument(
        "--input_json_file",
    )
    parser.add_argument(
        "--output_json_file",
    )
    parser.add_argument(
        "--task_type",
        default="review",
        type=str
    )
    parser.add_argument(
        "--prompt_type",
        default="v1",
        type=str,
    )


    args = parser.parse_args()
    print("Pretrained model name: ", args.model_name)
    print("Base model name: ", args.base_model_name)
    print("input data file: ", args.input_json_file)
    print("Task type: ", args.task_type)
    print("Prompt type: ", args.prompt_type)

    # Reload model in FP16 and merge it with LoRA weights
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_name,
        low_cpu_mem_usage=True,
        return_dict=True,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    if args.model_name == args.base_model_name:
        model = base_model
        print("Using base model")
    else:
        new_model = "trained_models/{}/best/".format(args.model_name)
        model = PeftModel.from_pretrained(base_model, new_model)
        model = model.merge_and_unload()
        print("Merged model with base model")

    # Reload tokenizer to save it
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    compute_adjusted_woe(model, tokenizer, args.input_json_file, args.output_json_file, args.task_type, args.prompt_type)
