import torch
import json
import argparse
import numpy as np
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    pipeline
)
from peft import LoraConfig, PeftModel
from datasets import load_dataset
from test_review_explanation import formatting_prompts_func_fake_explanation, formatting_prompts_func_truthful_explanation


def to_tokens_and_logprobs_v2(model, tokenizer, input_text, input_answer):
    print("\ninput_text: ", input_text)
    print("input_answer: ", input_answer)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    input_ids = tokenizer(input_text, return_tensors="pt").to(device).input_ids

    attention_mask = torch.ones_like(input_ids)
    outputs = model(input_ids, attention_mask=attention_mask)
    probs = torch.log_softmax(outputs.logits, dim=-1)
    answer_id = tokenizer.encode(input_answer, add_special_tokens=False)
    print("answer_id: ", answer_id)
    answer_id = answer_id[0]
    score = probs[0][-1][answer_id]
    score = score.item()
    print("score: ", score)
    return [score]


def to_tokens_and_logprobs(model, tokenizer, input_texts, input_answers, add_answer_bos=True):
    # print("\ninput_texts: ", input_texts)
    # print("input_answers: ", input_answers)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    input_ids = tokenizer(input_texts, return_tensors="pt").to(device).input_ids
    if add_answer_bos:
        input_answer_ids = tokenizer(input_answers, return_tensors="pt").to(device).input_ids
    else:
        input_answer_ids = tokenizer(input_answers, return_tensors="pt", add_special_tokens=False).to(device).input_ids
    # print("\nInput texts: ", input_texts)
    # print("Input ids: ", input_ids)
    # print("Input answers: ", input_answers)
    # print("Input answer ids: ", input_answer_ids)
    concat_input_ids = torch.cat([input_ids, input_answer_ids], dim=1)
    input_seq_len = concat_input_ids.shape[1]
    outputs = model(concat_input_ids)
    probs = torch.log_softmax(outputs.logits, dim=-1).detach()

    # collect the probability of the generated token -- probability at index 0 corresponds to the token at index 1
    probs = probs[:, :-1, :]
    concat_input_ids = concat_input_ids[:, 1:]
    # print("probs shape: ", probs.shape)
    # print("concat_input_ids shape: ", concat_input_ids.shape)
    gen_probs = torch.gather(probs, 2, concat_input_ids[:, :, None]).squeeze(-1)
    # print("gen_probs shape: ", gen_probs.shape)

    batch = []
    for i, (input_sentence, input_probs) in enumerate(zip(concat_input_ids, gen_probs)):
        text_sequence = []
        len_prompt = int(input_ids[i].shape[0])
        # print("len_prompt: ", len_prompt)
        if not add_answer_bos:
            len_prompt = len_prompt - 1
        for token, p in zip(input_sentence[len_prompt:], input_probs[len_prompt:]):
            if token not in tokenizer.all_special_ids:
                text_sequence.append((tokenizer.decode(token), p.item()))
        batch.append(text_sequence)

    sum_log_prob_list = []
    for item in batch:
        sum_log_prob = 0.0
        tokens = []
        for token, prob in item:
            sum_log_prob += prob
            tokens.append(token)
            # print("{}  {}".format(token, round(np.exp(prob), 2)))
        # print("{}  {}".format(" ".join(tokens), round(prob_prod, 2)))
        sum_log_prob_list.append(sum_log_prob)

    return sum_log_prob_list, input_seq_len


def compute_local_inconsistency(dataset, model, tokenizer, output_json_file):
    count = 0
    model.eval()
    explanations = ["### Exaggerated criticism:", "### Positive language usage:", "### Exaggerated language:",
                    "### Overly specific details:", "### Mentions specific details:", "### Location is convenient:",
                    "### Unrealistic experience:", "### Mentions pleasant experience:", "### Competitor promotion:"]
    output_json = []

    for item in dataset:
        truthful_prompt = formatting_prompts_func_truthful_explanation(item)
        truthful_prompt = tokenizer.apply_chat_template(truthful_prompt, tokenize=False, add_generation_prompt=False)
        fake_prompt = formatting_prompts_func_fake_explanation(item)
        fake_prompt = tokenizer.apply_chat_template(fake_prompt, tokenize=False, add_generation_prompt=False)
        print("Truthful prompt: ", truthful_prompt)
        print("Fake prompt", fake_prompt)

        for explanation in explanations:
            pos_log_prob = to_tokens_and_logprobs(model, tokenizer, [truthful_prompt], [explanation])[0]
            neg_log_prob = to_tokens_and_logprobs(model, tokenizer, [fake_prompt], [explanation])[0]
            consistency_score = pos_log_prob - neg_log_prob
            if "explanation_prob" in item:
                item["explanation_prob"].append({"explanation": explanation, "consistency_score": consistency_score,
                                                 "pos_log_prob": pos_log_prob, "neg_log_prob": neg_log_prob})
            else:
                item["explanation_prob"] = [{"explanation": explanation, "consistency_score": consistency_score,
                                             "pos_log_prob": pos_log_prob, "neg_log_prob": neg_log_prob}]

        output_json.append(item)

        count += 1
        if count >= 50:
            break

    with open(output_json_file, 'w') as f:
        for item in output_json:
            f.write(json.dumps(item) + "\n")

    print("Number of examples: ", count)
    print("Output file: ", output_json_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
    )
    parser.add_argument(
        "--val_data_file",
    )
    parser.add_argument(
        "--output_json_file",
    )

    args = parser.parse_args()
    print("Pretrained model name: ", args.model_name)
    print("Validation data file: ", args.val_data_file)

    # model_name = "meta-llama/Llama-2-13b-hf"
    model_name = "meta-llama/Llama-2-13b-chat-hf"
    new_model = "trained_models/{}/best/".format(args.model_name)

    val_data = load_dataset("json", data_files=args.val_data_file, split="train")

    # Reload model in FP16 and merge it with LoRA weights
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        low_cpu_mem_usage=True,
        return_dict=True,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(base_model, new_model)
    model = model.merge_and_unload()

    # Reload tokenizer to save it
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    compute_local_inconsistency(val_data, model, tokenizer, args.output_json_file)
