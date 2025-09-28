import json
import random
import numpy as np
from scipy.stats import sem
import argparse
import sys
sys.path.append('explain_cons/')
from utils.data_utils import read_samples_student_model


def generate_dataset(input_json_file, input_label_file, output_json_file, generate_train=True, ref_json_file=None, total_train_candidates=160, metric="woe_score", balanced_label=0):
    reviewid2label = {}
    gt_labels, pred_labels = [], []
    with open(input_label_file, 'r') as f:
        data = json.load(f)
        for review_id, sample in data.items():
            reviewid2label[review_id] = sample["truthful_prior_scores"]["prediction"]
            pred_labels.append(sample["truthful_prior_scores"]["prediction"])
            gt_labels.append(sample["truthful_label"])

    print("\nInput label file: ", input_label_file)
    print("Number of samples in label file: ", len(reviewid2label))
    accuracy = np.mean(np.array(gt_labels) == np.array(pred_labels))
    print("Accuracy: ", accuracy)

    # print("reviewid2label: ", reviewid2label)

    samples, _ = read_samples_student_model(input_json_file, reviewid2label, combine_explanations=0, metric=metric)
    if total_train_candidates != -1:
        if generate_train:  # split the dataset into train and test
            samples = samples[:total_train_candidates]
        else:
            samples = samples[total_train_candidates:]

        review_ids = []
        if ref_json_file != "none":
            with open(ref_json_file, 'r') as f:
                ref_samples = json.load(f)
                for ref_sample in ref_samples:
                    review_ids.append(ref_sample['review_id'])
            # reorder samples by the order in review_ids
            new_samples = []
            for review_id in review_ids:
                for sample in samples:
                    if sample['review_id'] == review_id:
                        if sample["explanation"] == "":
                            print("Warning: skipping empty explanation: ", sample)
                        else:
                            new_samples.append(sample)
                        break

        else:
            if balanced_label == 0:
                new_samples = samples
                random.shuffle(new_samples)
            else:
                label2count = {0: 0, 1: 0}
                new_samples = []
                for sample in samples:
                    predicted_label = sample['predicted_label']
                    if label2count[predicted_label] < total_train_candidates / 2:
                        new_samples.append(sample)
                        label2count[predicted_label] += 1
                print("Number of samples per label: ", label2count)
                random.shuffle(new_samples)

    else:
        new_samples = samples

    print("\nNumber of valid samples read from input file: ", len(new_samples))
    print("Example data: ", new_samples[0])

    # compute woe stats
    woe_list = [x['woe_score'] for x in new_samples]
    print(
        "Average woe (95%) : {:.3f}+-{:.3f}".format(np.mean(woe_list), 1.96 * sem(woe_list)))

    with open(output_json_file, 'w') as f:
        json.dump(new_samples, f, indent=2)

    print("Dataset saved to ", output_json_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_json_file",
    )
    parser.add_argument("--input_label_file")
    parser.add_argument(
        "--output_json_file",
    )
    parser.add_argument(
        "--ref_json_file",
        default="none"
    )
    parser.add_argument(
        "--generate_train",
        type=int,
        default=1
    )
    parser.add_argument(
        "--total_train_candidates",
        type=int,
        default=160)
    parser.add_argument(
        "--metric",
        type=str,
        default="adjusted_woe_score")
    parser.add_argument(
        "--balanced_label",
        type=int,
        default=0,
    )
    args = parser.parse_args()
    print("Args: ", args)

    generate_dataset(args.input_json_file, args.input_label_file, args.output_json_file, generate_train=args.generate_train,
                     ref_json_file=args.ref_json_file, total_train_candidates=args.total_train_candidates, metric=args.metric, balanced_label=args.balanced_label)


