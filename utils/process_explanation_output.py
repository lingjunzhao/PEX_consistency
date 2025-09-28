import json
import re
import argparse
from os import remove
from nltk import tokenize


def obtain_explanation_phrases(input_json_file, write_to_file=False, output_json_file=None, reads_json_lines=False, combine_explanations=True, remove_labels=0):
    # input_json_files = ["test_models/sample_more_explanation_review_v6_train/val_explanations_p1.json",
    #                     "test_models/sample_more_explanation_review_v6_train_p2/val_explanations.json",]
    #
    # data = []
    # for input_json_file in input_json_files:
    #     with open(input_json_file, 'r') as input_json:
    #         if reads_json_lines:
    #             data += input_json.readlines()
    #         else:
    #             data += json.load(input_json)
    # data = {str(i): json.loads(line) for i, line in enumerate(data)}
    # combine_explanations = True

    # read jsonl file
    with open(input_json_file, 'r') as input_json:
        if reads_json_lines:
            data = input_json.readlines()
            data = {str(i): json.loads(line) for i, line in enumerate(data)}
        else:
            data = json.load(input_json)

    # obtain explanation phrases
    # truthful_explanation_phrases = set()
    # fake_explanation_phrases = set()
    all_truthful_explanations = list()
    all_fake_explanations = list()
    count = 0
    output_json = {}
    # for i, item in enumerate(data):
    for review_id, item in data.items():
        # print(item)
        truthful_explanation = item['truthful_explanation']
        fake_explanation = item['fake_explanation']
        list_truthful_explanation_list, list_fake_explanation_list = [], []
        if isinstance(truthful_explanation, list):
            for i, explanation in enumerate(truthful_explanation):
                truthful_phrases, truthful_explanations = extract_phrases(explanation, combine_explanations=combine_explanations, remove_labels=remove_labels)
                list_truthful_explanation_list += truthful_explanations
                all_truthful_explanations += truthful_explanations
            for i, explanation in enumerate(fake_explanation):
                fake_phrases, fake_explanations = extract_phrases(explanation, combine_explanations=combine_explanations, remove_labels=remove_labels)
                list_fake_explanation_list += fake_explanations
                all_fake_explanations += fake_explanations
        else:
            truthful_phrases, list_truthful_explanation_list = extract_phrases(truthful_explanation, combine_explanations=combine_explanations, remove_labels=remove_labels)
            fake_phrases, list_fake_explanation_list = extract_phrases(fake_explanation, combine_explanations=combine_explanations, remove_labels=remove_labels)
            # truthful_explanation_phrases.update(truthful_phrases)
            # fake_explanation_phrases.update(fake_phrases)
            all_truthful_explanations += list_truthful_explanation_list
            all_fake_explanations += list_fake_explanation_list

        # item['truthful_phrases'] = truthful_phrases
        # item['fake_phrases'] = fake_phrases
        item['truthful_explanations_processed'] = list_truthful_explanation_list
        item['fake_explanations_processed'] = list_fake_explanation_list
        item.pop("text", None)
        output_json[str(count)] = item

        count += 1
        if count <= 5:
            print("\nTruthful explanation: ", truthful_explanation)
            print("Truthful explanations processed: ", list_truthful_explanation_list)
            # print("Truthful explanation phrases: ", truthful_phrases)
            print("\nFake explanation: ", fake_explanation)
            print("Fake explanations processed: ", list_fake_explanation_list)
            # print("Fake explanation phrases: ", fake_phrases)
        # else:
        #     break

    print("Number of samples: ", count)
    print("Number of truthful explanations: ", len(all_truthful_explanations))
    print("Number of fake explanations: ", len(all_fake_explanations))
    # print("Number of truthful explanation phrases: ", len(truthful_explanation_phrases))
    # print("Number of fake explanation phrases: ", len(fake_explanation_phrases))

    if write_to_file:
        with open(output_json_file, 'w') as f:
            json.dump(output_json, f, indent=2)
        print("Output written to: ", output_json_file)

    return list(all_truthful_explanations), list(all_fake_explanations)


def clean_explanation(input_json_file, write_to_file=False, output_json_file=None, reads_json_lines=False):
    # read jsonl file
    with open(input_json_file, 'r') as input_json:
        if reads_json_lines:
            data = input_json.readlines()
            data = {str(i): json.loads(line) for i, line in enumerate(data)}
        else:
            data = json.load(input_json)

    # obtain explanation phrases
    truthful_explanation_phrases = set()
    fake_explanation_phrases = set()
    truthful_explantions = set()
    fake_explanations = set()
    count = 0
    output_json = {}
    for review_id, item in data.items():
        truthful_explanation = item['truthful_explanations_processed'][0]
        fake_explanation = item['fake_explanations_processed'][0]
        item['truthful_explanation'] = truthful_explanation
        item['fake_explanation'] = fake_explanation
        truthful_explanations_list = clean_explanation_output(truthful_explanation)
        fake_explanations_list = clean_explanation_output(fake_explanation)
        truthful_explantions.update(truthful_explanations_list)
        fake_explanations.update(fake_explanations_list)

        item['truthful_explanations_processed'] = truthful_explanations_list
        item['fake_explanations_processed'] = fake_explanations_list
        item.pop("text", None)
        output_json[str(count)] = item

        count += 1
        if count <= 10:
            print("\nTruthful explanation: ", truthful_explanation)
            print("Truthful explanations processed: ", truthful_explanations_list)
            print("\nFake explanation: ", fake_explanation)
            print("Fake explanations processed: ", fake_explanations_list)

    print("Number of samples: ", count)
    print("Number of truthful explanations: ", len(truthful_explantions))
    print("Number of fake explanations: ", len(fake_explanations))
    print("Number of truthful explanation phrases: ", len(truthful_explanation_phrases))
    print("Number of fake explanation phrases: ", len(fake_explanation_phrases))

    if write_to_file:
        with open(output_json_file, 'w') as f:
            json.dump(output_json, f, indent=2)
        print("Output written to: ", output_json_file)

    return list(truthful_explanation_phrases), list(fake_explanation_phrases), list(truthful_explantions), list(fake_explanations)


def extract_phrases_v1(text):
    list_of_phrases = []
    if "###" not in text:
        return list_of_phrases
    list_processed = text.split("###")[1:]
    for item in list_processed:
        if ":" not in item:
            continue
        phrase = item.split(":")[0].strip().lower()
        phrase = re.sub(r'\w[.)]\s*', '', phrase)
        phrase = phrase.replace("#", "")
        phrase = phrase.split("\n")[0].strip()
        list_of_phrases.append(phrase)

    return list_of_phrases


def extract_phrases(text, combine_explanations=False, remove_labels=0):
    list_of_phrases = []
    list_of_explanations = []
    keywords = ["truthful", "deceptive", "Truthful", "Deceptive"]
    if "### Answer:" in text:
        #if "###" == text.split()[0]:
        text = text.split("### Answer:", 1)[1]
    elif "### Answer" in text:
        text = text.split("### Answer", 1)[1]
    else:
        print("Warning: '### Answer:' not found in text: ", text)

    if "### Question" in text:
        text = text.split("### Question")[0]
    if "### Answer" in text:
        text = text.split("### Answer")[0]
    if "<|im_start|>user" in text:
        text = text.split("<|im_start|>user")[0]

    if remove_labels:
        sents = tokenize.sent_tokenize(text)
        filtered_sentences = [s for s in sents if not any(k.lower() in s.lower() for k in keywords)]
        text = ' '.join(filtered_sentences)

    if combine_explanations:
        # if "###" in text:
        #     text = text.split("###")[0]
        return [], [text.strip()]

    split_text = get_split_text(text)

    for item in split_text:
        if item == " " or len(item) == 0:
            continue
        if ("Sure" in item or "Yes" in item) and len(split_text) > 1:
            continue
        if "[reason" in item:
            continue
        if ":" not in item:
            print("Warning: ':' for explanation phrase not found in item: ", item)
            # continue

        phrase = item.split(":")[0].strip().lower()
        phrase = re.sub(r'\w[.)]\s*', '', phrase)
        phrase = phrase.replace("#", "")
        phrase = phrase.split("\n")[0].strip()
        if len(phrase) != 0:
            list_of_phrases.append(phrase)
        item = item.strip()
        if len(item) != 0:
            list_of_explanations.append(item)

    return list_of_phrases, list_of_explanations


def get_split_text(text):
    pattern1 = r"### \d+\.\s"
    pattern2 = r'\d+\.\s'
    pattern3 = r"### Answer \d+:"
    pattern4 = r'(\[reason\d+\])'
    pattern5 = r'(\[reason \d+\])'
    pattern6 = r'### Reason \d+:'
    if re.search(pattern4, text):
        split_text = re.split(pattern4, text)
    elif re.search(pattern5, text):
        split_text = re.split(pattern5, text)
    elif re.search(pattern6, text):
        split_text = re.split(pattern6, text)
    elif re.search(pattern1, text):
        split_text = re.split(pattern1, text)
    elif re.search(pattern2, text):
        split_text = re.split(pattern2, text, re.DOTALL)
    elif re.search(pattern3, text):
        split_text = re.split(pattern3, text)
    elif "* " in text:
        split_text = re.split("\* ", text)
    else:
        split_text = [text]

    return split_text


def clean_explanation_output(text):
    list_of_explanations = []
    if "### Answer:" in text:
        text = text.split("### Answer:")[1]
    else:
        print("Warning: '### Answer:' not found in text: ", text)

    split_text = re.split(r'\[.*?\]', text)
    # print("split_text: ", split_text)

    for item in split_text:
        if item == " ":
            continue
        if "[reason" in item:
            continue
        if ":" not in item:
            print("Warning: ':' for explanation phrase not found in item: ", item)
            # continue
        else:
            phrase = item.split(":")[0].strip().lower()
            phrase = re.sub(r'\w[.)]\s*', '', phrase)
            phrase = phrase.replace("#", "")
            phrase = phrase.split("\n")[0].strip()
        cleaned_text = item.strip()
        if cleaned_text != "":
            list_of_explanations.append(cleaned_text)

    return list_of_explanations


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_json_file",
    )
    parser.add_argument(
        "--output_json_file",
    )
    parser.add_argument(
        "--reads_json_lines", default=0, type=int
    )
    parser.add_argument("--dpo_format", default=0, type=int)
    parser.add_argument("--remove_labels", default=0, type=int)
    args = parser.parse_args()
    # input_json_file = "test_models/test_review_chat_v6_train_explanation_chat_2/val_explanations.json"
    # output_json_file = "test_models/test_review_chat_v6_train_explanation_chat_2/val_explanations_processed.json"
    if not args.dpo_format:
        obtain_explanation_phrases(args.input_json_file, write_to_file=True, output_json_file=args.output_json_file,
                                   reads_json_lines=args.reads_json_lines, remove_labels=args.remove_labels)
    else:
        clean_explanation(args.input_json_file, write_to_file=True, output_json_file=args.output_json_file)
