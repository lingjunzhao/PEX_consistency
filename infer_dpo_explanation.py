import torch
import argparse
import json
import tqdm
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline


def get_generation(prompt, model, tokenizer, device):
    prompt = tokenizer.apply_chat_template(prompt, tokenize=False,
                                           add_generation_prompt=False)
    inputs = tokenizer.encode(
        prompt,
        return_tensors="pt").to(device)
    generate_kwargs = dict(
        input_ids=inputs,
        max_new_tokens=500,
    )
    with torch.inference_mode():
        outputs = model.generate(**generate_kwargs)
    answer = tokenizer.decode(outputs[0, inputs.shape[1]:], skip_special_tokens=True)
    return answer


def get_generation_by_pipeline(prompt, text_gen, tokenizer, zeroshot, temperature, top_k, top_p):
    # do_sample=False
    # if (zeroshot is True or zeroshot == 1):
    #     do_sample = False
    # else:
    # do_sample = True
    # truthful_output = text_gen(prompt, max_new_tokens=500, early_stopping=True,
    #                            eos_token_id=tokenizer.eos_token_id, batch_size=8, do_sample=do_sample,
    #                            temperature=temperature, top_k=top_k, top_p=top_p)
    if temperature > 0:
        truthful_output = text_gen(prompt, max_new_tokens=500, early_stopping=True,
                                   eos_token_id=tokenizer.eos_token_id, temperature=temperature)
    else:
        truthful_output = text_gen(prompt, max_new_tokens=500, early_stopping=True,
                                   eos_token_id=tokenizer.eos_token_id)
    answer = truthful_output[0]['generated_text'][-1]['content']
    return answer


def infer_dpo_explanation(input_json_file, output_json_file, model, tokenizer, max_samples, task_type, zeroshot,
                          temperature=-1.0, top_k=-1, top_p=-1):
    import sys
    sys.path.append('explain_cons/')
    from test_review_explanation import (formatting_prompts_func_truthful_pred_explanation, formatting_prompts_func_fake_pred_explanation,
                                         formatting_prompts_func_truthful_pred_zeroshot_explanation, formatting_prompts_func_fake_pred_zeroshot_explanation,
                                         formatting_prompts_func_truthful_pred_example_explanation, formatting_prompts_func_fake_pred_example_explanation)

    with open(input_json_file, "r") as f:
        val_data = json.load(f)
    num_samples = len(val_data)
    print("Total samples: ", num_samples)
    print("Temperature: ", temperature)
    print("Task type: ", task_type)

    # prompt_template = ("### Question: Can you explain the main reason briefly why the following review is {}?\n"
    #                    "### Review: {}### Answer:")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    count = 0
    output_json = {}
    text_gen = pipeline(task="text-generation", model=model, tokenizer=tokenizer)
    for review_id, item in tqdm.tqdm(val_data.items()):
        # question = item["input"]
        item.pop("truthful_explanation", None)
        item.pop("fake_explanation", None)
        item.pop("truthful_phrases", None)
        item.pop("fake_phrases", None)
        item.pop("truthful_explanations_processed", None)
        item.pop("fake_explanations_processed", None)
        item.pop("truthful_prior_scores", None)

        # review_text = item['review']
        if (zeroshot is True or zeroshot == 1):
            truthful_prompt = formatting_prompts_func_truthful_pred_zeroshot_explanation(item, task_type=task_type)
            fake_prompt = formatting_prompts_func_fake_pred_zeroshot_explanation(item, task_type=task_type)
        elif (zeroshot is False or zeroshot == 0):
            truthful_prompt = formatting_prompts_func_truthful_pred_explanation(item, task_type=task_type)
            fake_prompt = formatting_prompts_func_fake_pred_explanation(item, task_type=task_type)
        elif zeroshot == 2:
            truthful_prompt = formatting_prompts_func_truthful_pred_example_explanation(item, task_type=task_type)
            fake_prompt = formatting_prompts_func_fake_pred_example_explanation(item, task_type=task_type)
        else:
            print("Invalid zeroshot value: ", zeroshot)
            sys.exit(0)
        for k, prompt in enumerate([truthful_prompt, fake_prompt]):
            # answer = get_generation(prompt, model, tokenizer, device)
            answer = get_generation_by_pipeline(prompt, text_gen, tokenizer, zeroshot, temperature, top_k, top_p)
            if k == 0:
                item["truthful_explanation"] = answer
            else:
                item["fake_explanation"] = answer

            if count <= 10:
                print("\n\nPrompt: ", prompt)
                print("\nAnswer:", answer)

        output_json[review_id] = item
        count += 1
        if (max_samples > 0) and (count >= max_samples):
            break

    with open(output_json_file, "w") as f:
        json.dump(output_json, f, indent=2)

    print("Output file saved: ", output_json_file)


def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
      f"trainable params: {trainable_params} || all params: {all_param} || trainables%: {100 * trainable_params / all_param}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name", type=str, required=True, help="Name of the model to be loaded"
    )
    parser.add_argument(
        "--input_json_file", type=str, required=True, help="Input file containing the data"
    )
    parser.add_argument(
        "--output_json_file", type=str, required=True, help="Output file to save the results"
    )
    parser.add_argument("--max_samples", type=int, default=-1, help="Number of samples to process")
    parser.add_argument(
        "--task_type",
        default="review",
        type=str
    )
    parser.add_argument(
        "--zero_shot",  # 1: not use examples, 0: use examples. 2: use one small example
        default=0,
        type=int,
    )
    parser.add_argument(
        "--temperature",
        default=-1.0,
        type=float,
    )
    parser.add_argument(
        "--top_k",
        default=-1,
        type=int,
    )
    parser.add_argument(
        "--top_p",
        default=-1,
        type=float,
    )

    args = parser.parse_args()
    adapter_path = "trained_models/{}".format(args.model_name)
    print("Arguments: ", args)

    model = AutoPeftModelForCausalLM.from_pretrained(
        adapter_path,
        torch_dtype=torch.bfloat16,
        load_in_4bit=True,
        low_cpu_mem_usage=True,
        device_map="auto",
    )
    # model = AutoModelForCausalLM.from_pretrained(adapter_path, torch_dtype=torch.bfloat16, load_in_4bit=True, device_map="auto", return_dict=True)
    if "yi" in args.model_name:
        tokenizer = AutoTokenizer.from_pretrained(adapter_path, use_fast=False)
        print("Tokenizer from Yi model")
    else:
        tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    print_trainable_parameters(model)

    infer_dpo_explanation(args.input_json_file, args.output_json_file, model, tokenizer, args.max_samples, args.task_type, args.zero_shot,
                          temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
