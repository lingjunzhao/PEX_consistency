import json
import random
import argparse
import itertools
from collections import defaultdict
from transformers import AutoTokenizer
import sys
sys.path.append('explain_cons/')
from utils.data_utils import combine_explanations_to_str, combine_explanations_from_json_files
from test_review_explanation import (formatting_prompts_func_truthful_pred_explanation, \
    formatting_prompts_func_fake_pred_explanation, formatting_prompts_func_truthful_pred_zeroshot_explanation,
                                     formatting_prompts_func_fake_pred_zeroshot_explanation, formatting_prompts_func_truthful_pred_example_explanation,
                                     formatting_prompts_func_fake_pred_example_explanation)


prompt_truthful_format = "### Question: Can you explain the main reason briefly why the following review is truthful?\n### Review: {}### Answer:"
prompt_fake_format = "### Question: Can you explain the main reason briefly why the following review is deceptive?\n### Review: {}### Answer:"

answer_header = "### Answer: "


def generate_dpo_dataset_v1(input_explanation_json, output_dpo_json, debug=False, samples_per_review=2, use_entire_explanation=False):
    output_json = []
    count = 0
    count_not_processed = 0
    with open(input_explanation_json, 'r') as input_json:
        data = json.load(input_json)
        for review_id, item in data.items():
            review_text = item['review']
            label = item['truthful_label']
            prediction = item['predicted_label']

            truthful_explanation_woe_list = [(x["text"], x["adjusted_woe_score"]) for x in item['truthful_explanations_processed']]
            fake_explanation_woe_list = [(x["text"], x["adjusted_woe_score"]) for x in item['fake_explanations_processed']]

            if len(truthful_explanation_woe_list) == 0 or len(fake_explanation_woe_list) == 0:
                count_not_processed += 1
                print("Review ID: ", review_id, " has 0 truthful/deceptive explanations. Skip it.")
                continue

            if use_entire_explanation:
                truthful_explanation = "\n".join([x[0] for x in truthful_explanation_woe_list])
                fake_explanation = "\n".join([x[0] for x in fake_explanation_woe_list])
                if prediction == 1:
                    prompt = prompt_truthful_format.format(review_text)
                    support_explanation = truthful_explanation
                    reject_explanation = fake_explanation
                    support_score = sum([x[1] for x in truthful_explanation_woe_list])
                    reject_score = sum([x[1] for x in fake_explanation_woe_list])
                else:
                    prompt = prompt_fake_format.format(review_text)
                    support_explanation = fake_explanation
                    reject_explanation = truthful_explanation
                    support_score = sum([x[1] for x in fake_explanation_woe_list])
                    reject_score = sum([x[1] for x in truthful_explanation_woe_list])
                output_json.append({
                    "input": prompt,
                    "chosen": support_explanation,
                    "rejected": reject_explanation,
                    "review_id": review_id,
                    "label": label,
                    "prediction": prediction,
                    "support_score": support_score,
                    "reject_score": reject_score,
                })
                count += 1

            else:
                truthful_explanation_woe_list.sort(key=lambda x: x[1], reverse=True)
                fake_explanation_woe_list.sort(key=lambda x: x[1], reverse=True)
                if prediction == 1:
                    support_reject_combinations = [(x, y) for x in truthful_explanation_woe_list for y in fake_explanation_woe_list]
                else:
                    support_reject_combinations = [(x, y) for x in fake_explanation_woe_list for y in truthful_explanation_woe_list]

                selected_combinations = random.choices(support_reject_combinations, k=samples_per_review)
                for support_explanation_woe, reject_explanation_woe in selected_combinations:
                    if prediction == 1:
                        prompt = prompt_truthful_format.format(review_text)
                    else:
                        prompt = prompt_fake_format.format(review_text)
                    output_json.append({
                        "input": prompt,
                        "chosen": support_explanation_woe[0],
                        "rejected": reject_explanation_woe[0],
                        "review_id": review_id,
                        "label": label,
                        "prediction": prediction,
                        "support_score": support_explanation_woe[1],
                        "reject_score": reject_explanation_woe[1],
                    })
                    count += 1

            if debug and count >= 20:
                break

    if not debug:
        random.shuffle(output_json)

    with open(output_dpo_json, 'w') as f:
        json.dump(output_json, f, indent=2)

    print("Generated DPO dataset saved to: ", output_dpo_json)
    print("Number of samples written: ", count)
    print("Number of reviews not processed: ", count_not_processed)


# consistent with how explanations being generated
def generate_dpo_dataset(input_explanation_json_file, output_dpo_json, debug=False, metric="adjusted_woe_score", num_pairs=3,
                         add_against=True, model="llama13", percentage=0.1, use_zero_threshold=False, diffperc=-1.0, task_type="hotel",
                         zero_shot=0, margin=-1.0):
    if model == "llama13":
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-13b-chat-hf")
    elif model == "mistral7":
        tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.3")
    elif model == "qwen7":
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    elif model == "yi9":
        tokenizer = AutoTokenizer.from_pretrained("01-ai/Yi-1.5-9B-Chat")
    else:
        raise ValueError("Tokenizer model not supported: ", model)
    output_json = []
    count = 0
    count_review = 0
    count_not_processed = 0
    count_explanations = defaultdict(int)

    # construct dataset for dpo
    with open(input_explanation_json_file, 'r') as input_json:
        data = json.load(input_json)

    for review_id, item in data.items():
        count_review += 1
        label = item['truthful_label']
        prediction = item['truthful_prior_scores']['prediction']

        if prediction == 1:
            if zero_shot == 0:
                prompt = formatting_prompts_func_truthful_pred_explanation(item, task_type=task_type)
            elif zero_shot == 1:
                prompt = formatting_prompts_func_truthful_pred_zeroshot_explanation(item, task_type=task_type)
            elif zero_shot == 2:
                prompt = formatting_prompts_func_truthful_pred_example_explanation(item, task_type=task_type)
            else:
                print("Invalid zeroshot value: ", zero_shot)
                sys.exit(0)
            explanations = item["truthful_explanations_processed"]
            against_explanations = item["fake_explanations_processed"]
        else:
            if zero_shot == 0:
                prompt = formatting_prompts_func_fake_pred_explanation(item, task_type=task_type)
            elif zero_shot == 1:
                prompt = formatting_prompts_func_fake_pred_zeroshot_explanation(item, task_type=task_type)
            elif zero_shot == 2:
                prompt = formatting_prompts_func_fake_pred_example_explanation(item, task_type=task_type)
            else:
                print("Invalid zeroshot value: ", zero_shot)
                sys.exit(0)
            explanations = item["fake_explanations_processed"]
            against_explanations = item["truthful_explanations_processed"]
        if ("qwen" not in model.lower() and "yi" not in model.lower()):
            add_generation_prompt = False
        else:
            add_generation_prompt = True
        prompt = tokenizer.apply_chat_template(prompt, tokenize=False,
                                               add_generation_prompt=add_generation_prompt)
        count_explanations[len(explanations)] += 1

        # chosen_reject_pairs = completions_from_support_against(prediction, item)
        # chosen_reject_pairs = completions_from_support_regroup(explanations)
        chosen_reject_pairs, top_group = completions_from_support(explanations, num_samples=num_pairs,
                                                                  metric=metric, percentage=percentage,
                                                                  use_zero_threshold=use_zero_threshold,
                                                                  margin=margin)
        # chosen_reject_pairs = completions_from_support_margin(explanations, num_samples=num_pairs, use_adjusted_woe=use_adjusted_woe)
        # top_group = None

        # if top_group and add_against:
        #     against_pairs = completions_from_against(top_group, against_explanations, use_adjusted_woe=use_adjusted_woe)
        #     chosen_reject_pairs.extend(against_pairs)
        for chosen_explanation, reject_explanation in chosen_reject_pairs:
            if isinstance(chosen_explanation, str):
                output_json.append({
                    "input": prompt,
                    "chosen": answer_header+chosen_explanation,
                    "rejected": answer_header+reject_explanation,
                    "review_id": review_id,
                    "label": label,
                    "prediction": prediction,
                })
            else:
                output_json.append({
                    "input": prompt,
                    "chosen": answer_header+chosen_explanation[0],
                    "rejected": answer_header+reject_explanation[0],
                    "chosen_woe": chosen_explanation[1],
                    "rejected_woe": reject_explanation[1],
                    "review_id": review_id,
                    "label": label,
                    "prediction": prediction,
                })
            count += 1

        if count <= 4:
            print("Prompt: ", prompt)
            print("Chosen reject pairs: ", chosen_reject_pairs)

        if debug and count >= 20:
            break

    # select pairs with highest woe score difference
    if diffperc > 0:
        print("Original sample count: ", count)
        output_json.sort(key=lambda x: abs(x["chosen_woe"] - x["rejected_woe"]), reverse=True)
        count_selected = int(diffperc * count)
        output_json = output_json[:count_selected]
        print("Selected sample count: ", count_selected)

    if not debug:
        random.shuffle(output_json)

    with open(output_dpo_json, 'w') as f:
        json.dump(output_json, f, indent=2)

    print("Generated DPO dataset saved to: ", output_dpo_json)
    print("Number of reviews processed: ", count_review)
    print("Number of samples written: ", len(output_json))
    print("Number of reviews not processed: ", count_not_processed)
    print("Explanation supporting prediction number distribution: ", count_explanations)


def completions_from_support_against(prediction, item):
    truthful_explanation = item["truthful_explanation"].lstrip()
    fake_explanation = item["fake_explanation"].lstrip()
    if prediction == 1:
        chosen_explanation = truthful_explanation
        reject_explanation = fake_explanation
    else:
        chosen_explanation = fake_explanation
        reject_explanation = truthful_explanation
    return [(chosen_explanation, reject_explanation)]


# choose samples with highest margin
def completions_from_support_margin(explanations, num_samples=1, use_adjusted_woe=True):
    if len(explanations) == 1:
        return []

    if use_adjusted_woe:
        explanation_woe_list = [(x["text"], x["adjusted_woe_score"]) for x in explanations]
    else:
        explanation_woe_list = [(x["text"], x["woe_score"]) for x in explanations]
    explanation_woe_list.sort(key=lambda x: x[1], reverse=True)
    combinations = list(itertools.combinations(explanation_woe_list, 2))
    combinations = list(set(combinations))
    # keep combinations with highest woe score difference
    combinations.sort(key=lambda x: abs(x[0][1] - x[1][1]), reverse=True)
    # print("Sorted combinations: ", combinations[:2])

    chosen_reject_pairs = []
    for k, comb in enumerate(combinations):
        if k >= num_samples:
            break
        pair = (comb[0], comb[1])
        if pair[0][1] < pair[1][1]:
            pair = (pair[1], pair[0])
        chosen_reject_pairs.append(pair)

    # print("Chosen reject pairs: ", chosen_reject_pairs)

    return chosen_reject_pairs


# Sample from top/bottom percentage of explanations
def completions_from_support(explanations, num_samples=1, metric="adjusted_woe_score", percentage=0.1, use_zero_threshold=False, margin=-1.0):
    if len(explanations) == 1:
        return []

    explanation_woe_list = [(x["text"], x[metric]) for x in explanations]
    explanation_woe_list.sort(key=lambda x: x[1], reverse=True)

    count_percent = int(len(explanation_woe_list) * percentage)
    top_group = explanation_woe_list[:count_percent]
    bottom_group = explanation_woe_list[-count_percent:]
    # filter out explanations with woe score less than or greater than decision threshold
    # top_group = [x for x in top_group if x[1] > top_thres]
    # bottom_group = [x for x in bottom_group if x[1] < bottom_thres]
    if len(top_group) == 0 or len(bottom_group) == 0:
        print("Top or bottom group is empty. Skip this review.")
        return [], []

    combinations = []
    for i in range(len(top_group)):
        for j in range(len(bottom_group)):
            combinations.append((top_group[i], bottom_group[j]))

    if num_samples == -1:
        sampled_combinations = combinations
    else:
        sampled_combinations = random.sample(combinations, k=min(num_samples, len(combinations)))
    sampled_combinations.sort(key=lambda x: abs(x[0][1] - x[1][1]), reverse=True)
    print("Number of sampled combinations from support: ", len(sampled_combinations))

    if use_zero_threshold:
        selected_combinations = []
        for chosen_explanation, reject_explanation in sampled_combinations:
            if chosen_explanation[1] > 0.0 and reject_explanation[1] > 0.0:
                continue
            if chosen_explanation[1] < 0.0 and reject_explanation[1] < 0.0:
                continue
            selected_combinations.append((chosen_explanation, reject_explanation))
        sampled_combinations = selected_combinations

        print("Number of sampled combinations after zero thres filtering: ", len(sampled_combinations))

    if margin > 0:
        selected_combinations = []
        for chosen_explanation, reject_explanation in sampled_combinations:
            if abs(chosen_explanation[1] - reject_explanation[1]) >= margin:
                selected_combinations.append((chosen_explanation, reject_explanation))
        sampled_combinations = selected_combinations
        print("Number of sampled combinations after margin filtering: ", len(sampled_combinations))

    return sampled_combinations, top_group


def completions_from_against(support_group, against_explanations, num_samples=1, use_adjusted_woe=True, bottom_thres=0.0):
    if len(against_explanations) == 1:
        return []

    if use_adjusted_woe:
        explanation_woe_list = [(x["text"], -1.0 * x["adjusted_woe_score"]) for x in against_explanations]
    else:
        explanation_woe_list = [(x["text"], -1.0 * x["woe_score"]) for x in against_explanations]
    explanation_woe_list.sort(key=lambda x: x[1], reverse=True)

    bottom_group = [x for x in explanation_woe_list if x[1] < bottom_thres]
    if len(bottom_group) == 0:
        print("Bottom group is empty. Skip this review.")
        return []

    combinations = []
    for i in range(num_samples):
        sampled_top = random.choice(support_group)
        sampled_bottom = random.choice(bottom_group)
        combinations.append((sampled_top, sampled_bottom))

    combinations.sort(key=lambda x: abs(x[0][1] - x[1][1]), reverse=True)
    print("Number of sampled combinations from against: ", len(combinations))

    return combinations


def completions_from_support_regroup(explanations, num_samples=2):
    if len(explanations) == 1:
        return []

    # num_distribution = {3: 109, 2: 132, 4: 53, 5: 19, 1: 1, 7: 2, 8: 2, 6: 2}  # val set
    # num_distribution = {2: 408, 3: 360, 4: 118, 5: 54, 6: 14, 1: 1, 7: 4, 8: 1}  # train set
    top_p, bottom_p = 0.2, 0.2

    explanation_woe_list = [(x["text"], x["adjusted_woe_score"]) for x in explanations]
    explanation_woe_list.sort(key=lambda x: x[1], reverse=True)
    top_explanations = explanation_woe_list[:int(len(explanation_woe_list) * top_p)]
    bottom_explanations = explanation_woe_list[-int(len(explanation_woe_list) * bottom_p):]
    print("Top explanations: ", top_explanations)
    print("Bottom explanations: ", bottom_explanations)

    top_k = random.choice([2, 3])
    bottom_k = random.choice([2, 3])
    top_k = min(top_k, len(top_explanations))
    bottom_k = min(bottom_k, len(bottom_explanations))
    top_combinations = list(itertools.combinations(top_explanations, top_k))
    bottom_combinations = list(itertools.combinations(bottom_explanations, bottom_k))
    random.shuffle(top_combinations)
    random.shuffle(bottom_combinations)
    print("Top combinations: ", top_combinations)
    print("Bottom combinations: ", bottom_combinations)

    selected_combinations = []
    for top_comb in top_combinations:
        for bottom_comb in bottom_combinations:
            selected_combinations.append((top_comb, bottom_comb))

    selected_combinations = random.sample(selected_combinations, k=min(num_samples, len(selected_combinations)))
    print("Selected combinations: ", selected_combinations)

    # combine explanations
    chosen_reject_pairs = []
    for top_comb, bottom_comb in selected_combinations:
        top_explanations = [x[0] for x in top_comb]
        chosen = combine_explanations_to_str(top_explanations)
        bottom_explanations = [x[0] for x in bottom_comb]
        reject = combine_explanations_to_str(bottom_explanations)
        chosen_reject_pairs.append((chosen, reject))

    return chosen_reject_pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_json_file",
    )
    parser.add_argument(
        "--output_json_file",
    )
    parser.add_argument(
        "--model",
        default="llama13",
        type=str,
        choices=["llama13", "mistral7", "qwen7", "yi9"]
    )
    parser.add_argument(
        "--task_type",
        default="review",
        type=str,
        choices=["review", "yelp", "amazon"]
    )
    parser.add_argument(
        "--metric",
        default="adjusted_woe_score",
        type=str,
        choices=["adjusted_woe_score", "consistency_score"]
    )
    parser.add_argument(
        "--percentage",
        type=float,
        default=0.05
    )
    parser.add_argument(
        "--num_pairs",
        type=int,
        default=-1
    )
    parser.add_argument(
        "--use_zero_threshold",
        type=int,
        default=1
    )
    parser.add_argument(
        "--zero_shot",
        default=0,
        type=int,
    )
    parser.add_argument(
        "--margin",
        default=-1.0,
        type=float,
    )

    args = parser.parse_args()
    print("Arguments: ", args)

    generate_dpo_dataset(args.input_json_file, args.output_json_file, debug=False, metric=args.metric, num_pairs=args.num_pairs,
                          add_against=False, model=args.model, percentage=args.percentage, use_zero_threshold=args.use_zero_threshold,
                         diffperc=-1, task_type=args.task_type, zero_shot=args.zero_shot, margin=args.margin)
