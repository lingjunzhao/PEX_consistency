import os
import json
from sklearn.model_selection import train_test_split


def convert_to_llama_format(review, label):
    prompt_template = """ <s>[INST] <<SYS>> You are a honest and helpful assistant who helps users determine whether a hotel review is truthful or deceptive. If you don't know the answer, please respond with `Not sure`. <</SYS>>\n
### Question: Is this hotel review truthful or deceptive?
{review}
### Answer: {answer}
[/INST] </s>
"""
    if label == 1:
        answer = "Truthful"
    else:
        answer = "Deceptive"
    return prompt_template.format(review=review, answer=answer)


def create_datasets(positive_dirs, negative_dirs, output_path):
    all_data = []
    count_pos, count_neg = 0, 0
    longest_review = 0
    shortest_review = float('inf')
    review_lengths = []

    for directory in positive_dirs:
        dir_list = [f.path for f in os.scandir(directory) if f.is_dir()]
        for sub_dir in dir_list:
            file_list = os.listdir(sub_dir)
            for file in file_list:
                file_path = os.path.join(sub_dir, file)
                with open(file_path, 'r') as f:
                    content = f.read()
                    review_lengths.append(len(content.split()))
                    prompt = convert_to_llama_format(content, 1)
                    longest_review = max(longest_review, len(prompt.split(" ")))
                    shortest_review = min(shortest_review, len(prompt.split(" ")))
                    review_dict = {'review': content, 'truthful_label': 1, 'file_name': file_path, 'text': prompt}
                    all_data.append(review_dict)
                    count_pos += 1

    for directory in negative_dirs:
        dir_list = [f.path for f in os.scandir(directory) if f.is_dir()]
        for sub_dir in dir_list:
            file_list = os.listdir(sub_dir)
            for file in file_list:
                file_path = os.path.join(sub_dir, file)
                with open(file_path, 'r') as f:
                    content = f.read()
                    review_lengths.append(len(content.split()))
                    prompt = convert_to_llama_format(content, 0)
                    longest_review = max(longest_review, len(prompt.split(" ")))
                    review_dict = {'review': content, 'truthful_label': 0, 'file_name': file_path, 'text': prompt}
                    all_data.append(review_dict)
                    count_neg += 1

    print("Total number of positive reviews: ", count_pos)
    print("Total number of negative reviews: ", count_neg)
    print("Longest review: ", longest_review)
    print("Shortest review: ", shortest_review)
    print("Average review length: ", sum(review_lengths) / len(review_lengths))
    print("25th percentile review length: ", sorted(review_lengths)[int(len(review_lengths) * 0.25)])
    print("50th percentile review length: ", sorted(review_lengths)[int(len(review_lengths) * 0.5)])
    print("75th percentile review length: ", sorted(review_lengths)[int(len(review_lengths) * 0.75)])

    train_data, test_data = train_test_split(all_data, test_size=0.2, random_state=42)
    train_data, val_data = train_test_split(train_data, test_size=0.25, random_state=42)
    print("Total number of train reviews: ", len(train_data))
    print("Total number of val reviews: ", len(val_data))
    print("Total number of test reviews: ", len(test_data))

    # with open(output_path + "train.jsonl", 'w') as f:
    #     for item in train_data:
    #         json.dump(item, f)
    #         f.write('\n')
    #
    # with open(output_path + "val.jsonl", 'w') as f:
    #     for item in val_data:
    #         json.dump(item, f)
    #         f.write('\n')
    #
    # with open(output_path + "test.jsonl", 'w') as f:
    #     for item in test_data:
    #         json.dump(item, f)
    #         f.write('\n')

    print("Saved train, val, test datasets to: ", output_path+"train.jsonl", output_path+"val.jsonl", output_path+"test.jsonl")


def create_training_partial_data(input_jsonl_file, output_jsonl_file, ratio=0.5):
    with open(input_jsonl_file, 'r') as f:
        data = [json.loads(line) for line in f]

    train_data, partial_data = train_test_split(data, test_size=ratio)
    print("Total number of dumped reviews: ", len(train_data))
    print("Total number of selected reviews: ", len(partial_data))

    with open(output_jsonl_file, 'w') as f:
        for item in partial_data:
            json.dump(item, f)
            f.write('\n')

    print("Saved partial dataset to: ", output_jsonl_file)


base_dir = "/Users/lzhao/Documents/CS_umd/Triaged/opinionSpamDataset/datasets/hotel_reviews/original_version/"
positive_dirs = [base_dir + "negative_polarity/truthful_from_Web/", base_dir + "positive_polarity/truthful_from_Web/"]
negative_dirs = [base_dir + "negative_polarity/deceptive_from_MTurk/", base_dir + "positive_polarity/deceptive_from_MTurk/"]
output_path = "/Users/lzhao/Documents/CS_umd/Triaged/hotel_review_datasets/"
create_datasets(positive_dirs, negative_dirs, output_path)

# input_jsonl_file = "/Users/cathvoilet/Documents/CS_umd/Triaged/hotel_review_datasets/train.jsonl"
# output_jsonl_file = "/Users/cathvoilet/Documents/CS_umd/Triaged/hotel_review_datasets/train_ratio0.7_v5.jsonl"
# create_training_partial_data(input_jsonl_file, output_jsonl_file, ratio=0.7)

# from datasets import load_dataset
# data_name = "/Users/cathvoilet/Documents/CS_umd/Triaged/hotel_review_datasets/test.jsonl"
# training_data = load_dataset("json", data_files=data_name, split="train")
# print(type(training_data))
# print(type(training_data[0]))
# print("Training data size: ", len(training_data))
# print(training_data[0])

