import torch
import sys
import argparse
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    pipeline
)
from peft import LoraConfig, PeftModel
from compute_adjusted_woe import calculate_woe_score, format_prediction_head


def compute_pex_score(model, tokenizer, review_text, prediction, explanation_text, prior_prompt_text, posterior_prompt_text):
    prior_prompt_template = [
        {"role": "user", "content": f"{prior_prompt_text} {review_text}"}
    ]
    prior_prompt = tokenizer.apply_chat_template(prior_prompt_template, tokenize=False,
                                                 add_generation_prompt=False)
    prior_prompt = prior_prompt + format_prediction_head()
    prior_woe_score, prior_support_score, prior_reject_score = calculate_woe_score(model, tokenizer, prior_prompt,
                                                                                   prior_prompt,
                                                                                   "Truthful", "Deceptive")
    truthful_prior_woe = prior_woe_score
    fake_prior_woe = -1.0 * prior_woe_score

    post_prompt = tokenizer.apply_chat_template(prior_prompt_template, tokenize=False,
                                                add_generation_prompt=False)
    post_prompt = post_prompt + posterior_prompt_text
    if prediction.lower() == "truthful":
        woe_score, support_score, reject_score = calculate_woe_score(model, tokenizer, post_prompt, post_prompt,
                                                                     "truthful", "deceptive")
        pex_score = woe_score - truthful_prior_woe

    elif prediction.lower() == "deceptive":
        woe_score, support_score, reject_score = calculate_woe_score(model, tokenizer, post_prompt, post_prompt,
                                                                     "deceptive", "truthful")
        pex_score = woe_score - fake_prior_woe

    else:
        print("Prediction not valid, need to be Truthful/Deceptive: ", prediction)
        sys.exit(0)

    print("Prior prompt: {}", prior_prompt)
    print("\nPosterior prompt: ", post_prompt)
    print("\nPEX score: ", round(pex_score, 2))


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
        "--review",
        type=str
    )
    parser.add_argument(
        "--prediction",
        type=str,
        choices=["Truthful", "Deceptive", "truthful", "deceptive"]
    )
    parser.add_argument(
        "--explanation",
        type=str
    )

    args = parser.parse_args()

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

    prior_prompt_text = "Is this hotel review truthful or deceptive? \n### Review:"
    posterior_prompt_text = f" ### Answer: {args.explanation}\nTherefore, this hotel review is"

    compute_pex_score(model, tokenizer, args.review, args.prediction, args.explanation, prior_prompt_text, posterior_prompt_text)
