import torch
import json
import numpy as np
import argparse
import tqdm
import copy
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    pipeline
)
from peft import LoraConfig, PeftModel
from test_review_explanation import formatting_prompts_func_truthful_pred_explanation, formatting_prompts_func_fake_pred_explanation, formatting_prompts_func_truthful_pred_zeroshot_explanation, formatting_prompts_func_fake_pred_zeroshot_explanation
from test_local_inconsistency import to_tokens_and_logprobs
from utils.data_utils import combine_explanations_to_str, format_prediction_head


def format_explanation_head():
    return " ### Answer: [reason1] "


def calculate_woe_score(model, tokenizer, support_prompt, reject_prompt, answer):
    pos_log_prob, _ = to_tokens_and_logprobs(model, tokenizer, [support_prompt], [answer], add_answer_bos=False)
    pos_log_prob = pos_log_prob[0]
    neg_log_prob, _ = to_tokens_and_logprobs(model, tokenizer, [reject_prompt], [answer], add_answer_bos=False)
    neg_log_prob = neg_log_prob[0]
    # print("pos_log_prob: ", np.exp(pos_log_prob))
    # print("neg_log_prob: ", np.exp(neg_log_prob))
    woe_score = pos_log_prob - neg_log_prob
    return woe_score, pos_log_prob, neg_log_prob


def process_explanations(explanations, combine_explanations):
    if len(explanations) == 0:
        return explanations
    if combine_explanations:
        if isinstance(explanations[0], dict):
            explanations = [x['text'] for x in explanations]
        combined_explanation = combine_explanations_to_str(explanations)
        explanations = [combined_explanation]
    else:
        if isinstance(explanations[0], dict):
            explanations = [x['text'] for x in explanations]
    return explanations


def compute_woe(model, tokenizer, input_json_file, output_json_file, combine_explanations, include_oneshot_example, task_type):
    count = 0
    model.eval()
    output_json = {}

    with open(input_json_file, 'r') as input_json:
        # read json dict
        data = json.load(input_json)
        for review_id, item in tqdm.tqdm(data.items()):
            count += 1
            # if count <= 160: # TODO
            #     continue

            if include_oneshot_example:
                truthful_prompt = formatting_prompts_func_truthful_pred_explanation(item, task_type=task_type)
                fake_prompt = formatting_prompts_func_fake_pred_explanation(item, task_type=task_type)
            else:
                truthful_prompt = formatting_prompts_func_truthful_pred_zeroshot_explanation(item, task_type=task_type)
                fake_prompt = formatting_prompts_func_fake_pred_zeroshot_explanation(item, task_type=task_type)

            truthful_prompt = tokenizer.apply_chat_template(truthful_prompt, tokenize=False,
                                                            add_generation_prompt=False)
            fake_prompt = tokenizer.apply_chat_template(fake_prompt, tokenize=False, add_generation_prompt=False)
            if combine_explanations:
                truthful_prompt = truthful_prompt + format_prediction_head()
                fake_prompt = fake_prompt + format_prediction_head()
            else:
                truthful_prompt = truthful_prompt + format_explanation_head()
                fake_prompt = fake_prompt + format_explanation_head()

            # truthful_phrases = item['truthful_phrases']
            # fake_phrases = item['fake_phrases']
            truthful_explanations_processed = copy.deepcopy(item['truthful_explanations_processed'])
            fake_explanations_processed = copy.deepcopy(item['fake_explanations_processed'])
            item['truthful_explanations_processed'] = []
            item['fake_explanations_processed'] = []
            item.pop("truthful_prior_scores", None)
            item.pop("truthful_phrases", None)
            item.pop("fake_phrases", None)
            truthful_explanations_processed = process_explanations(truthful_explanations_processed, combine_explanations)
            fake_explanations_processed = process_explanations(fake_explanations_processed, combine_explanations)

            for i, truthful_explanation in enumerate(truthful_explanations_processed):
                if truthful_explanation == '':
                    continue
                woe_score, support_score, reject_score = calculate_woe_score(model, tokenizer, truthful_prompt, fake_prompt, truthful_explanation)
                item['truthful_explanations_processed'].append({"text": truthful_explanation, "woe_score": woe_score, "support_score": support_score, "reject_score": reject_score})

            for i, fake_explanation in enumerate(fake_explanations_processed):
                if fake_explanation == '':
                    continue
                woe_score, support_score, reject_score = calculate_woe_score(model, tokenizer, fake_prompt, truthful_prompt, fake_explanation)
                item['fake_explanations_processed'].append({"text": fake_explanation, "woe_score": woe_score, "support_score": support_score, "reject_score": reject_score})

            if count <= 5:
                print("Truthful prompt: ", truthful_prompt)
                print("Truthful completion: ", truthful_explanations_processed)
                print("Fake prompt", fake_prompt)
                print("Fake completion: ", fake_explanations_processed)

            output_json[review_id] = item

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
        "--combine_explanations",
        required=False,
        type=int,
        default=0,
    )
    parser.add_argument(
        "--include_oneshot_example",
        required=False,
        type=int,
        default=1,
    )
    parser.add_argument(
        "--task_type",
        default="review",
        type=str
    )

    args = parser.parse_args()
    print("Args: ", args)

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
    # tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    compute_woe(model, tokenizer, args.input_json_file, args.output_json_file, args.combine_explanations, args.include_oneshot_example, args.task_type)
