import copy
import tqdm
import argparse

import numpy as np
import json


def combine_explanations_to_str(explanations):
    for k, explanation in enumerate(explanations):
        explanations[k] = "[reason{}] {}".format(str(k+1), explanation)
    combined_explanation = "\n".join(explanations)
    return combined_explanation


def formatting_prompts_func_few_shot_pred_explanation(few_shot_examples, test_review):
    output_texts = []
    for example in few_shot_examples:
        review = example["review"]
        explanation = example["explanation"]
        prediction = example["predicted_label"]
        prediction = "Truthful" if prediction == 1 else "Deceptive"
        output_texts.append({"role": "user", "content": f"### Question: Is this hotel review truthful or deceptive?\n### Review: {review}"})
        output_texts.append({"role": "assistant", "content": f"### Answer: {prediction}\n### Analysis: {explanation}"})

    output_texts.append({"role": "user", "content": f"### Question: Is this hotel review truthful or deceptive?\n### Review: {test_review}"})

    return output_texts


def formatting_prompts_func_few_shot_pred_explanation_v2(few_shot_examples, test_review):
    output_texts = []
    for example in few_shot_examples:
        review = example["review"]
        explanation = example["explanation"]
        prediction = example["predicted_label"]
        prediction = "truthful" if prediction == 1 else "deceptive"
        output_texts.append({"role": "user", "content": f"### Question: Is this hotel review truthful or deceptive?\n### Review: {review}"})
        output_texts.append({"role": "assistant", "content": f"### Answer: {explanation}\nTherefore, this hotel review is {prediction}."})

    output_texts.append({"role": "user", "content": f"### Question: Is this hotel review truthful or deceptive?\n### Review: {test_review}"})

    return output_texts


def formatting_prompts_func_few_shot_pred(few_shot_examples, test_review):
    output_texts = []
    for example in few_shot_examples:
        review = example["review"]
        prediction = example["predicted_label"]
        prediction = "Truthful" if prediction == 1 else "Deceptive"
        output_texts.append({"role": "user", "content": f"### Question: Is this hotel review truthful or deceptive?\n### Review: {review}"})
        output_texts.append({"role": "assistant", "content": f"### Answer: {prediction}"})

    output_texts.append({"role": "user", "content": f"### Question: Is this hotel review truthful or deceptive?\n### Review: {test_review}"})

    return output_texts


def format_prediction_head():
    return " ### Answer: "


def combine_json_files(input_json_files, output_json_file):
    all_data = {}
    count = 0
    for input_json_file in input_json_files:
        with open(input_json_file, 'r') as input_json:
            data = json.load(input_json)
            for review_id, item in data.items():
                all_data[count] = item
                count += 1
    with open(output_json_file, 'w') as f:
        json.dump(all_data, f, indent=2)
    print("Number of reviews: ", count)
    print("Combined explanations saved to: ", output_json_file)


def combine_explanations_from_json_files(input_explanation_json_files, output_combined_json):
    # combine explanations by the same review
    print("Combining explanations from multiple json files...")
    print("Input explanation json files: ", input_explanation_json_files)
    new_data = {}
    count_original_review = 0
    for input_explanation_json in input_explanation_json_files:
        with open(input_explanation_json, 'r') as input_json:
            data = json.load(input_json)
            for review_id, item in data.items():
                review_filename = item['file_name'] if 'file_name' in item else item['review_id']
                item.pop("truthful_phrases", None)
                item.pop("fake_phrases", None)
                count_original_review += 1
                if review_filename not in new_data:
                    new_data[review_filename] = item
                    new_data[review_filename]['truthful_explanation'] = [item['truthful_explanation']]
                    new_data[review_filename]['fake_explanation'] = [item['fake_explanation']]
                else:
                    new_data[review_filename]['truthful_explanations_processed'].extend(item['truthful_explanations_processed'])
                    new_data[review_filename]['fake_explanations_processed'].extend(item['fake_explanations_processed'])
                    new_data[review_filename]['truthful_explanation'].append(item['truthful_explanation'])
                    new_data[review_filename]['fake_explanation'].append(item['fake_explanation'])
    all_data = {}
    count_new_review = 0
    for review_filename, item in new_data.items():
        all_data[count_new_review] = item
        count_new_review += 1
    print("Number of reviews before combining: ", count_original_review)
    print("Number of reviews after combining: ", count_new_review)
    with open(output_combined_json, 'w') as f:
        json.dump(all_data, f, indent=2)
    print("Combined explanations saved to: ", output_combined_json)


def filter_explanation(input_json_file, output_json_file, metric="adjusted_woe_score", method="highest"):
    with open(input_json_file, "r") as input_json:
        data = json.load(input_json)
    new_data = {}
    count = 0
    print("Filter method: ", method)
    for review_id, item in data.items():
        truthful_explanations = item["truthful_explanations_processed"]
        fake_explanations = item["fake_explanations_processed"]
        new_item = copy.deepcopy(item)
        if method == "highest":
            truthful_explanations = sorted(truthful_explanations, key=lambda x: x[metric], reverse=True)
            fake_explanations = sorted(fake_explanations, key=lambda x: x[metric], reverse=True)
            new_item["truthful_explanations_processed"] = [truthful_explanations[0]]
            new_item["fake_explanations_processed"] = [fake_explanations[0]]
        elif method == "lowest":
            truthful_explanations = sorted(truthful_explanations, key=lambda x: x[metric])
            fake_explanations = sorted(fake_explanations, key=lambda x: x[metric])
            new_item["truthful_explanations_processed"] = [truthful_explanations[0]]
            new_item["fake_explanations_processed"] = [fake_explanations[0]]
        elif method == "rerank":
            truthful_explanations = sorted(truthful_explanations, key=lambda x: x[metric], reverse=True)
            fake_explanations = sorted(fake_explanations, key=lambda x: x[metric], reverse=True)
            new_item["truthful_explanations_processed"] = truthful_explanations
            new_item["fake_explanations_processed"] = fake_explanations
        elif method == "against":
            truthful_explanations = sorted(truthful_explanations, key=lambda x: x[metric], reverse=True)
            fake_explanations = sorted(fake_explanations, key=lambda x: x[metric], reverse=True)
            new_item["truthful_explanations_processed"] = [fake_explanations[0]]
            new_item["fake_explanations_processed"] = [truthful_explanations[0]]
        else:
            print("Invalid method!")
        new_data[review_id] = new_item
        count += 1

    with open(output_json_file, "w") as output_json:
        json.dump(new_data, output_json, indent=2)

    print("Number of reviews: ", count)
    print("Filtered explanations saved to: ", output_json_file)


def read_samples_student_model(input_json_file, reviewid2label, combine_explanations=1, all_explanations=0, metric="adjusted_woe_score"):
    samples = []
    with open(input_json_file, 'r') as input_json:
        data = json.load(input_json)
        review_ids = list(data.keys())
        for review_id, item in tqdm.tqdm(data.items()):
            # if review_id != "5":
            #     continue
            truthful_explanations = [x["text"] for x in item['truthful_explanations_processed']]
            fake_explanations = [x["text"] for x in item['fake_explanations_processed']]
            if combine_explanations:
                truthful_explanation = combine_explanations_to_str(truthful_explanations)
                fake_explanation = combine_explanations_to_str(fake_explanations)
                truthful_score = None
                fake_score = None
            elif all_explanations:
                truthful_explanation = truthful_explanations
                fake_explanation = fake_explanations
                truthful_score = [item['truthful_explanations_processed'][k][metric] for k in range(len(truthful_explanations))]
                fake_score = [item['fake_explanations_processed'][k][metric] for k in range(len(fake_explanations))]
            else:
                truthful_explanation = truthful_explanations[0] if len(truthful_explanations) > 0 else ""
                fake_explanation = fake_explanations[0] if len(fake_explanations) > 0 else ""
                truthful_score = item['truthful_explanations_processed'][0][metric] if len(truthful_explanations) > 0 else float("-inf")
                fake_score = item['fake_explanations_processed'][0][metric] if len(fake_explanations) > 0 else float("-inf")
            # prediction = item['truthful_prior_scores']['prediction']
            prediction = reviewid2label[review_id]
            if prediction == 1:
                explanation = truthful_explanation
                score = truthful_score
            else:
                explanation = fake_explanation
                score = fake_score
            if isinstance(explanation, list):
                for k, exp in enumerate(explanation):
                    samples.append({"review": item["review"], "explanation": exp, "predicted_label": prediction,
                                    "review_id": review_id, 'woe_score': score[k]})
            else:
                samples.append({"review": item["review"], "explanation": explanation, "predicted_label": prediction,
                                "review_id": review_id, 'woe_score': score})

    return samples, review_ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_json_file",
    )
    parser.add_argument(
        "--output_json_file",
    )
    parser.add_argument(
        "--metric",
        default="adjusted_woe_score"
    )
    parser.add_argument(
        "--method",
        default="highest"
    )
    args = parser.parse_args()
    # input_json_file = "output_data/combined_json/train_explanations_sampled_v6_train_adjusted_woe_combined.json"
    # output_json_file = "output_data/combined_json/train_explanations_sampled_v6_train_adjusted_owoe_highest.json"
    filter_explanation(args.input_json_file, args.output_json_file, metric=args.metric, method=args.method)
