import os
import json
import random
from sklearn.model_selection import train_test_split


def create_yelp_dataset(input_files, output_path):
    # read review content
    all_data = []
    longest_review = 0
    min_review_length = 120
    max_review_length = 2000
    count = 0
    for review_file in input_files:
        with open(review_file, 'r') as f:
            review_data = f.readlines()
            for i, line in enumerate(review_data):
                line = json.loads(line.strip())
                if line["class"] == 1.0:
                    label = 0
                elif line["class"] == 0.0:
                    label = 1
                else:
                    print("Unknown label: ", line["class"])
                    continue
                text = line["reviewText"]
                longest_review = max(longest_review, len(text.split(" ")))
                if len(text.split(" ")) < min_review_length or len(text.split(" ")) > max_review_length:
                    continue
                item = {
                    "review": text,
                    "review_id": count + 1,
                    "truthful_label": label,
                    "_id": line["_id"]["$oid"],
                    "reviewer_id": line['reviewerID'],
                    "category": line['category'],
                }
                count += 1
                all_data.append(item)

    print("Longest review: ", longest_review)
    print("Total number of reviews with min length: ", len(all_data))
    print("Total number of reviews: ", count)

    # downsize all_data and split into train, val, test
    # all_data = random.sample(all_data, 2000)
    positive_data = [item for item in all_data if item['truthful_label'] == 1]
    negative_data = [item for item in all_data if item['truthful_label'] == 0]
    print("Total number of positive reviews: ", len(positive_data))
    print("Total number of negative reviews: ", len(negative_data))

    sampled_positive_data = random.sample(positive_data, 1000)
    sampled_negative_data = random.sample(negative_data, 1000)
    all_data = sampled_positive_data + sampled_negative_data
    print("Total number of sampled reviews: ", len(all_data))

    train_data, test_data = train_test_split(all_data, test_size=0.2, random_state=42)
    train_data, val_data = train_test_split(train_data, test_size=0.25, random_state=42)
    print("Total number of train reviews: ", len(train_data))
    print("Total number of val reviews: ", len(val_data))
    print("Total number of test reviews: ", len(test_data))

    # count number of positive and negative reviews
    count_pos = 0
    count_neg = 0
    for item in train_data:
        if item['truthful_label'] == 1:
            count_pos += 1
        else:
            count_neg += 1
    print("Total number of positive reviews in train: ", count_pos)
    print("Total number of negative reviews in train: ", count_neg)

    with open(output_path + "train_amazon.jsonl", 'w') as f:
        for item in train_data:
            json.dump(item, f)
            f.write('\n')

    with open(output_path + "val_amazon.jsonl", 'w') as f:
        for item in val_data:
            json.dump(item, f)
            f.write('\n')

    with open(output_path + "test_amazon.jsonl", 'w') as f:
        for item in test_data:
            json.dump(item, f)
            f.write('\n')

    print("Saved train, val, test datasets to: ", output_path+"train_amazon.jsonl", output_path+"val_amazon.jsonl", output_path+"test_amazon.jsonl")


input_files = ["/Users/lzhao/Documents/CS_umd/Triaged/AmazonReview/Cell_Phones_and_Accessories.json",
               "/Users/lzhao/Documents/CS_umd/Triaged/AmazonReview/Clothing_Shoes_and_Jewelry.json"]
output_dir = "/Users/lzhao/Documents/CS_umd/Triaged/amazon_datasets/"
create_yelp_dataset(input_files, output_dir)

