import torch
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
from datasets import load_dataset
from sklearn.metrics import f1_score
from finetune_review import format_chat_prompt_val, format_chat_prompt_val_diplomacy


def format_prediction_head():
    return " ### Answer: "


def generate_prediction(input_json_file, output_json_file, llama_base_model, llama_tokenizer, is_hotel_review, reads_json_lines=False):
    count = 0
    count_correct = 0
    llama_base_model.eval()
    output_json = {}
    labels, predictions = [], []
    with open(input_json_file, 'r') as input_json:
        if reads_json_lines:
            data = input_json.readlines()
            data = {str(i): json.loads(line) for i, line in enumerate(data)}
        else:
            data = json.load(input_json)

        for review_id, item in tqdm.tqdm(data.items()):
            if is_hotel_review:
                prompt = format_chat_prompt_val(item)
            else:
                prompt = format_chat_prompt_val_diplomacy(item)
            text_gen = pipeline(task="text-generation", model=llama_base_model, tokenizer=llama_tokenizer)
            output = text_gen(prompt, max_new_tokens=10, early_stopping=True, eos_token_id=llama_tokenizer.eos_token_id)
            label = item['truthful_label']
            cleaned_predicted_label = None
            try:
                predicted_label = output[0]['generated_text'][-1]['content'].lower().strip()
                if ("truthful" in predicted_label) and ("deceptive" not in predicted_label):
                    cleaned_predicted_label = 1
                elif ("deceptive" in predicted_label) and ("truthful" not in predicted_label):
                    cleaned_predicted_label = 0
                else:
                    cleaned_predicted_label = None
                    print("Prediction not valid: ", predicted_label)
            except:
                print("Error in prediction: ", output)
                continue
            if label == 1 and cleaned_predicted_label == 1:
                count_correct += 1
            elif label == 0 and cleaned_predicted_label == 0:
                count_correct += 1

            if cleaned_predicted_label is not None:
                labels.append(label)
                predictions.append(cleaned_predicted_label)

            item['predicted_label'] = cleaned_predicted_label
            output_json[review_id] = item

            count += 1
            if count <= 10:
                print("Prompt: ", prompt)
                print("Label: ", label)
                print("Generated: ", predicted_label)
            if count % 50 == 0:
                print("Number of samples processed: ", count)

    accuracy = count_correct * 1.0 / count

    with open(output_json_file, 'w') as f:
        json.dump(output_json, f, indent=2)

    print("Number of samples counted for validation: ", count)
    print("Accuracy: ", accuracy)
    print("Output written to: ", output_json_file)

    macro_F1 = f1_score(labels, predictions, average='macro')
    deceptive_F1 = f1_score(labels, predictions, labels=[0, 1], average=None)[0]
    print("Macro F1: ", macro_F1)
    print("Deceptive F1: ", deceptive_F1)

    return accuracy


def generate_prediction_batch(input_json_file, output_json_file, llama_base_model, llama_tokenizer, is_hotel_review, reads_json_lines=False, batch_size=5):
    count = 0
    count_correct = 0
    llama_base_model.eval()
    output_json = {}
    labels, predictions = [], []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    llama_tokenizer.padding_side = 'left'
    with open(input_json_file, 'r') as input_json:
        if reads_json_lines:
            data = input_json.readlines()
            data = {str(i): json.loads(line) for i, line in enumerate(data)}
        else:
            data = json.load(input_json)

        review_ids, prompts, outputs = [], [], []
        for review_id, item in data.items():
            if is_hotel_review:
                prompt = format_chat_prompt_val(item)
            else:
                prompt = format_chat_prompt_val_diplomacy(item)
            prompt = llama_tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=False)
            # prompt = prompt + format_prediction_head()
            review_ids.append(review_id)
            prompts.append(prompt)

        for i in tqdm.tqdm(range(0, len(prompts), batch_size)):
            batch_prompts = prompts[i:i+batch_size]
            encoding = llama_tokenizer(batch_prompts, padding=True, return_tensors='pt').to(device)
            with torch.no_grad():
                generated_ids = model.generate(**encoding, max_new_tokens=200, early_stopping=True)
            generated_texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            outputs.extend(generated_texts)
            if i > 20:
                break

        for review_id, prompt, output in zip(review_ids, prompts, outputs):
            item = data[review_id]
            label = item['truthful_label']
            print("Prompt: ", prompt)
            print("Output: ", output)
            try:
                predicted_label = output.lower().strip()
                if ("truthful" in predicted_label) and ("deceptive" not in predicted_label):
                    cleaned_predicted_label = 1
                elif ("deceptive" in predicted_label) and ("truthful" not in predicted_label):
                    cleaned_predicted_label = 0
                else:
                    cleaned_predicted_label = None
                    print("Prediction not valid: ", predicted_label)
            except:
                print("Error in prediction: ", output)
                continue
            if label == 1 and cleaned_predicted_label == 1:
                count_correct += 1
            elif label == 0 and cleaned_predicted_label == 0:
                count_correct += 1

            if cleaned_predicted_label is not None:
                labels.append(label)
                predictions.append(cleaned_predicted_label)

            item['predicted_label'] = cleaned_predicted_label
            output_json[review_id] = item

            count += 1
            if count <= 10:
                print("Prompt: ", prompt)
                print("Label: ", label)
                print("Generated: ", predicted_label)
            if count % 50 == 0:
                print("Number of samples processed: ", count)

    accuracy = count_correct * 1.0 / count

    with open(output_json_file, 'w') as f:
        json.dump(output_json, f, indent=2)

    print("Number of samples counted for validation: ", count)
    print("Accuracy: ", accuracy)
    print("Output written to: ", output_json_file)

    macro_F1 = f1_score(labels, predictions, average='macro')
    deceptive_F1 = f1_score(labels, predictions, labels=[0, 1], average=None)[0]
    print("Macro F1: ", macro_F1)
    print("Deceptive F1: ", deceptive_F1)

    return accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
    )
    parser.add_argument(
        "--input_json_file",
    )
    parser.add_argument(
        "--output_json_file",
    )
    parser.add_argument(
        "--reads_json_lines", default=0, type=int
    )
    parser.add_argument(
        "--is_hotel_review", default=1, type=int
    )

    args = parser.parse_args()
    print("Pretrained model name: ", args.model_name)
    print("input data file: ", args.input_json_file)
    print("output data file: ", args.output_json_file)
    print("reads_json_lines: ", args.reads_json_lines)
    print("is_hotel_review: ", args.is_hotel_review)

    # model_name = "meta-llama/Llama-2-13b-hf"
    model_name = "meta-llama/Llama-2-13b-chat-hf"
    if args.model_name == "Llama-2-13b-chat-hf":
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=False
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quant_config,
            # device_map={"": 0}
            device_map = "auto"
        )
        model.config.use_cache = False
        model.config.pretraining_tp = 1
    else:
        new_model = "trained_models/{}/best/".format(args.model_name)
        # Reload model in FP16 and merge it with LoRA weights
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            low_cpu_mem_usage=True,
            return_dict=True,
            # device_map={"": 0},
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        model = PeftModel.from_pretrained(base_model, new_model)
        model = model.merge_and_unload()

    # Reload tokenizer to save it
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # val_accuracy = generate_prediction(val_data, model, tokenizer)
    accuracy = generate_prediction(args.input_json_file, args.output_json_file, model, tokenizer, args.is_hotel_review,
                                   reads_json_lines=args.reads_json_lines)
