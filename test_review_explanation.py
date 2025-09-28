import copy
import sys

import torch
import json
import tqdm
import argparse
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    pipeline,
    GenerationConfig
)
from peft import LoraConfig, PeftModel
from datasets import load_dataset


def generate_prediction_explanation(dataset, llama_base_model, llama_tokenizer, output_json_file, task_type, zeroshot=False,
                                    temperature=0.6, top_k=0, top_p=0.9):
    print("Generating explanations for the dataset...")
    count = 0
    llama_base_model.eval()
    output_json = []

    text_gen = pipeline(task="text-generation", model=llama_base_model, tokenizer=llama_tokenizer)
    for item in tqdm.tqdm(dataset):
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
        # text_gen = pipeline(task="text-generation", model=llama_base_model, tokenizer=llama_tokenizer)
        if (zeroshot is True or zeroshot == 1):
            do_sample = False
        else:
            do_sample = True
        # do_sample=False
        truthful_output = text_gen(truthful_prompt, max_new_tokens=500, early_stopping=True, eos_token_id=llama_tokenizer.eos_token_id, batch_size=8)
        fake_output = text_gen(fake_prompt, max_new_tokens=500, early_stopping=True, eos_token_id=llama_tokenizer.eos_token_id, batch_size=8)
        # truthful_output = text_gen(truthful_prompt, max_new_tokens=500, early_stopping=True,
        #                            eos_token_id=llama_tokenizer.eos_token_id, batch_size=8, do_sample=do_sample,
        #                            temperature=temperature, top_k=top_k, top_p=top_p)
        # fake_output = text_gen(fake_prompt, max_new_tokens=500, early_stopping=True,
        #                        eos_token_id=llama_tokenizer.eos_token_id, batch_size=8, do_sample=do_sample,
        #                        temperature=temperature, top_k=top_k, top_p=top_p)
        label = item['truthful_label']

        count += 1
        if count <= 5:
            print("Label: ", label)
            # print("Truthful Prompt: \n", truthful_prompt)
            print("Truthful Prompt:\n", tokenizer.apply_chat_template(truthful_prompt, tokenize=False, add_generation_prompt=True))
            print("Truthful Generated: \n", truthful_output[0]['generated_text'][-1])
            # print("Fake Prompt: \n", fake_prompt)
            print("Fake Prompt:\n", tokenizer.apply_chat_template(fake_prompt, tokenize=False, add_generation_prompt=True))
            print("Fake Generated: \n", fake_output[0]['generated_text'][-1])
        # else:
        #     break  # TODO: remove

        item['truthful_explanation'] = truthful_output[0]['generated_text'][-1]['content']
        item['fake_explanation'] = fake_output[0]['generated_text'][-1]['content']
        output_json.append(item)

    print("Output json: ", output_json)

    with open(output_json_file, 'w') as f:
        for item in output_json:
            f.write(json.dumps(item, default=str) + "\n")

    print("Number of examples: ", count)
    print("Output file: ", output_json_file)


def sample_explanation(dataset, llama_base_model, llama_tokenizer, output_json_file, task_type, sample_size=40, num_batches=10, zeroshot=False, temperature=1.0, top_k=0):
    count = 0
    count_reviews = 0
    llama_base_model.eval()
    output_json = []
    # sample_size = 5  # TODO: delete
    # num_batches = 1  # TODO: delete
    # zeroshot = True  # TODO: delete
    # sample_size = 10  # TODO: delete
    batch_size = int(sample_size / num_batches)
    print("Sampling explanations for the dataset...")
    print("Sample size: ", sample_size)
    print("Batch size: ", batch_size)
    print("Temperature: ", temperature)
    print("Top k: ", top_k)

    text_gen = pipeline(task="text-generation", model=llama_base_model, tokenizer=llama_tokenizer)
    for item in tqdm.tqdm(dataset):
        count_reviews += 1
        # if count_reviews <= 300:  # TODO
        #     continue
        # if count_reviews > 300:
        #     continue
        if zeroshot is True or zeroshot == 1:
            truthful_prompt = formatting_prompts_func_truthful_pred_zeroshot_explanation(item, task_type=task_type)
            fake_prompt = formatting_prompts_func_fake_pred_zeroshot_explanation(item, task_type=task_type)
        elif zeroshot is False or zeroshot == 0:
            truthful_prompt = formatting_prompts_func_truthful_pred_explanation(item, task_type=task_type)
            fake_prompt = formatting_prompts_func_fake_pred_explanation(item, task_type=task_type)
        elif zeroshot == 2:
            truthful_prompt = formatting_prompts_func_truthful_pred_example_explanation(item, task_type=task_type)
            fake_prompt = formatting_prompts_func_fake_pred_example_explanation(item, task_type=task_type)
        else:
            print("Invalid zeroshot value: ", zeroshot)
            sys.exit(0)
        # text_gen = pipeline(task="text-generation", model=llama_base_model, tokenizer=llama_tokenizer)

        truthful_outputs, fake_outputs = [], []
        for k in range(num_batches):
            #tmp_truthful_outputs = text_gen(truthful_prompt, max_new_tokens=500, do_sample=True, temperature=2.0, top_k=0, repetition_penalty=1.2,
            #                           eos_token_id=llama_tokenizer.eos_token_id, num_return_sequences=batch_size)
            #tmp_fake_outputs = text_gen(fake_prompt, max_new_tokens=500, do_sample=True, temperature=2.0, top_k=0, repetition_penalty=1.2,
            #                       eos_token_id=llama_tokenizer.eos_token_id, num_return_sequences=batch_size)
            # repetition_penalty=1.2
            tmp_truthful_outputs = text_gen(truthful_prompt, max_new_tokens=500, do_sample=True, temperature=temperature, top_k=top_k,
                                       eos_token_id=llama_tokenizer.eos_token_id, num_return_sequences=batch_size, batch_size=8)
            tmp_fake_outputs = text_gen(fake_prompt, max_new_tokens=500, do_sample=True, temperature=temperature, top_k=top_k,
                                   eos_token_id=llama_tokenizer.eos_token_id, num_return_sequences=batch_size, batch_size=8)
            truthful_outputs.extend(tmp_truthful_outputs)
            fake_outputs.extend(tmp_fake_outputs)

        new_item = copy.deepcopy(item)
        new_item['truthful_explanation'] = []
        new_item['fake_explanation'] = []
        for truthful_output in truthful_outputs:
            truthful_explanation = truthful_output['generated_text'][-1]['content']
            new_item['truthful_explanation'].append(truthful_explanation)
        for fake_output in fake_outputs:
            fake_explanation = fake_output['generated_text'][-1]['content']
            new_item['fake_explanation'].append(fake_explanation)
        output_json.append(new_item)

        # for k in range(sample_size):
        #     new_item = copy.deepcopy(item)
        #     new_item['truthful_explanation'] = truthful_output[0]['generated_text'][-1]['content']
        #     new_item['fake_explanation'] = fake_output[0]['generated_text'][-1]['content']
        #     output_json.append(new_item)
        #     count += 1

        if count_reviews <= 5:
            print("\nReview: ", item['review'])
            # print("Truthful Prompt: \n", truthful_prompt)
            print("Truthful Generated:\n")
            for explanation in new_item['truthful_explanation']:
                print(explanation, "\n")
            # print("Fake Prompt: \n", fake_prompt)
            print("Fake Generated:\n")
            for explanation in new_item['fake_explanation']:
                print(explanation, "\n")
        # if count_reviews >= 3:  # TODO: delete
        #     break
        # else:
        #     break

    with open(output_json_file, 'w') as f:
        for item in output_json:
            f.write(json.dumps(item, default=str) + "\n")

    print("Number of reviews processed: ", count_reviews)
    print("Number of examples written: ", count)
    print("Output file: ", output_json_file)


def formatting_prompts_func_truthful_explanation(example):
    review_example = "We stayed at Hotel Monaco and upgraded to a suite. I was disappointed with the room layout, and shabby furniture. I bumped into the coffee table and the top almost crashed to the ground. The make up mirror in the bathroom didnt work, the TV reception was very poor and overall the room just wasnt worth the $450 we spent there. Next time, we will go back to Trump Tower across the street, which is far superior to Hotel Monaco."
    explanation_example = "### Suggests an alternative hotel: The reviewer suggests an alternative hotel (Trump Tower) that they believe is superior, which is a practical and often truthful element in a hotel review. \n### Mentions specific details: The reviewer mentions specific details about the room, such as the room layout, shabby furniture. \n"
    # text = (f"[INST] ### Review: {review_example}\n\nQuestion: Can you explain the main reasons why the review is truthful in the format of `### [Reason summary]: [Reason details]`?[/INST] \n{explanation_example}\n"
    #         f"[INST] ### Review: {example['review']}\n\nQuestion: Can you explain the main reasons why the review is truthful in the format of `### [Reason summary]: [Reason details]`?[/INST] \n")
    output_texts = [
        {"role": "user", "content": f"Review: {review_example}\nQuestion: Can you explain the main reasons why the review is truthful in the format of `### [Reason summary]: [Reason details]`?"},
        {"role": "assistant", "content": explanation_example},
        {"role": "user", "content": f"Review: {example['review']}\nQuestion: Can you explain the main reasons why the review is truthful in the format of `### [Reason summary]: [Reason details]`?"}
    ]

    # output_texts.append(text)
    return output_texts


def formatting_prompts_func_fake_explanation(example):
    review_example = "My stay at the Hotel Monaco recently was fantastic. We got a very reasonable price for our stay (especially since we were a AAA member), and there was plenty of perks to utilize; in-room spa treatments and an evening wine wine hour to name a few. Another thing that the kids really enjoyed was that, upon request, the staff brought us a fish in its own fishbowl for our room. How cool is that! The staff were all very helpful and friendly and our stay was very enjoyable. I would definitely recommend the Hotel Monaco to anyone in the downtown Chicago area."
    explanation_example = "### Generic and overly positive tone: The review maintains a very positive tone without any specific details or occurrences that would substantiate such enthusiasm. The language used is quite general, lacking specific details or instances that typically accompany genuine experiences. \n### Uncommon or unrealistic details: The mention of receiving a fish in a fishbowl upon request is an uncommon and specific detail. While some hotels do offer unique services, the presentation of this detail, without further elaboration or context, seems exaggerated and implausible, casting doubt on the review's authenticity. \n"
    # text = (f"[INST] ### Review: {review_example}\n\nQuestion: Can you explain the main reasons why the review is deceptive in the format of `### [Reason summary]: [Reason details]`?[/INST] \n{explanation_example}\n"
    #         f"[INST] ### Review: {example['review']}\n\nQuestion: Can you explain the main reasons why the review is deceptive in the format of `### [Reason summary]: [Reason details]`?[/INST] \n")
    output_texts = [
        {"role": "user", "content": f"Review: {review_example}\nQuestion: Can you explain the main reasons why the review is deceptive in the format of `### [Reason summary]: [Reason details]`?"},
        {"role": "assistant", "content": explanation_example},
        {"role": "user",
         "content": f"Review: {example['review']}\nQuestion: Can you explain the main reasons why the review is deceptive in the format of `### [Reason summary]: [Reason details]`?"}
    ]
    return output_texts


def formatting_prompts_func_truthful_pred_explanation(example, task_type="review"):
    if task_type == "review":
        review_example = "We stayed at Hotel Monaco and upgraded to a suite. I was disappointed with the room layout, and shabby furniture. I bumped into the coffee table and the top almost crashed to the ground. The make up mirror in the bathroom didnt work, the TV reception was very poor and overall the room just wasnt worth the $450 we spent there. Next time, we will go back to Trump Tower across the street, which is far superior to Hotel Monaco."
        explanation_example = "### Answer: [reason1] Suggests an alternative hotel: The reviewer suggests an alternative hotel (Trump Tower) that they believe is superior, which is a practical and often truthful element in a hotel review.\n [reason2] Mentions specific details: The reviewer mentions specific details about the room, such as the room layout, shabby furniture.\n"
        # text = (f"[INST] ### Review: {review_example}\n\nQuestion: Can you explain the main reasons why the review is truthful in the format of `### [Reason summary]: [Reason details]`?[/INST] \n{explanation_example}\n"
        #         f"[INST] ### Review: {example['review']}\n\nQuestion: Can you explain the main reasons why the review is truthful in the format of `### [Reason summary]: [Reason details]`?[/INST] \n")
        output_texts = [
            {"role": "user", "content": f"Is this hotel review truthful or deceptive? \n### Review: {review_example}"},
            {"role": "assistant", "content": f"### Answer: Truthful"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is truthful?"},
            {"role": "assistant", "content": explanation_example},
            {"role": "user", "content": f"Is this hotel review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Truthful"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is truthful?"},
        ]

    elif task_type == "yelp":
        review_example = "I love the decor. It feels like you are eating at home. Has an earthy feel to it. I started with a cappuccino which was perfect. I had a almond croissant which was light, buttery and had a nice filling inside. They were out of their sticky buns which I heard are the best in the city. I had the carbonara next which was good. My boyfriend got the lemon ricotta pancakes and a side of bacon. The bacon was amazing! This was the first time i had lemon ricotta pancakes and they were delicious. Light and airy and the apple butter on top was perfect. I cant wait to go back."
        explanation_example = "### Answer: [reason1] Specific Details: The reviewer provides concrete details about the food and experience, such as the cappuccino being 'perfect,' the almond croissant being 'light, buttery,' and the bacon being 'amazing.' Specific sensory descriptions add credibility.\n [reason2] Balanced Evaluation: The review is not overly positive or exaggerated. While most of the comments are favorable, there is a neutral mention of the carbonara being simply ‘good’ and an acknowledgment that the sticky buns were unavailable. This nuance suggests authenticity.\n [reason3] The reviewer references their own direct experience, such as 'This was the first time I had lemon ricotta pancakes,' which makes the account feel more genuine rather than generic praise."
        output_texts = [
            {"role": "user", "content": f"Is this restaurant review truthful or deceptive? \n### Review: {review_example}"},
            {"role": "assistant", "content": f"### Answer: Truthful"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is truthful?"},
            {"role": "assistant", "content": explanation_example},
            {"role": "user", "content": f"Is this restaurant review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Truthful"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is truthful?"},
        ]

    elif task_type == "amazon":
        review_example = "I only wanted to use this to charge two phones from one adapter.  This item at first seemed to be of decent quality.  However, after 3 months of occasional use, the casing of one of the male plugs just fell apart in my hand as I was plugging it in. I did not apply undue force when it happened. After closer inspection, I could see how weak the plastic was -- tiny, brittle plastic clips hold the case together. I might have been able to glue or tape it back together, but given that it charges $500 phones, not worth the risk of a short.  There is a diode and and two wires soldered inside the housing that broke that could easilly short circuit.  I do not recommend this product if you value the items you are charging."
        explanation_example = "### Answer: [reason1] Firsthand experience: The reviewer shares a personal account of using the product over three months, offering a credible, real-world perspective rather than speculation.\n [reason2] Safety concerns explained logically: The reviewer points out that the internal wiring and diode were exposed after the casing broke, increasing the risk of a short circuit."
        output_texts = [
            {"role": "user", "content": f"Is this product review truthful or deceptive? \n### Review: {review_example}"},
            {"role": "assistant", "content": f"### Answer: Truthful"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is truthful?"},
            {"role": "assistant", "content": explanation_example},
            {"role": "user", "content": f"Is this product review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Truthful"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is truthful?"},
        ]

    else:
        raise ValueError("Invalid task type")

    # output_texts.append(text)
    return output_texts


def formatting_prompts_func_truthful_pred_single_explanation(example):
    review_example = "We stayed at Hotel Monaco and upgraded to a suite. I was disappointed with the room layout, and shabby furniture. I bumped into the coffee table and the top almost crashed to the ground. The make up mirror in the bathroom didnt work, the TV reception was very poor and overall the room just wasnt worth the $450 we spent there. Next time, we will go back to Trump Tower across the street, which is far superior to Hotel Monaco."
    explanation_example = "### Answer:\nMentions specific details: The reviewer mentions specific details about the room, such as the room layout, shabby furniture."
    # text = (f"[INST] ### Review: {review_example}\n\nQuestion: Can you explain the main reasons why the review is truthful in the format of `### [Reason summary]: [Reason details]`?[/INST] \n{explanation_example}\n"
    #         f"[INST] ### Review: {example['review']}\n\nQuestion: Can you explain the main reasons why the review is truthful in the format of `### [Reason summary]: [Reason details]`?[/INST] \n")
    output_texts = [
        # {"role": "user", "content": f"Is this hotel review truthful or deceptive? \n### Review: {review_example}"},
        # {"role": "assistant", "content": f"### Answer: Truthful"},
        # {"role": "user", "content": f"### Question: Can you tell the main reason why the review is truthful?"},
        # {"role": "assistant", "content": explanation_example},
        {"role": "user", "content": f"Is this hotel review truthful or deceptive? \n### Review: {example['review']}"},
        {"role": "assistant", "content": f"### Answer: Truthful"},
        {"role": "user", "content": f"### Question: Can you tell the main reason why the review is truthful?"},
    ]

    # output_texts.append(text)
    return output_texts


def formatting_prompts_func_truthful_pred_zeroshot_explanation(example, task_type="review"):
    if task_type == "review":
        output_texts = [
            {"role": "user", "content": f"Is this hotel review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Truthful"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is truthful?"},
        ]
    elif task_type == "yelp":
        output_texts = [
            {"role": "user", "content": f"Is this restaurant review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Truthful"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is truthful?"},
        ]
    elif task_type == "amazon":
        output_texts = [
            {"role": "user", "content": f"Is this product review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Truthful"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is truthful?"},
        ]
    else:
        raise ValueError("Invalid task type")

    # output_texts.append(text)
    return output_texts


def formatting_prompts_func_truthful_pred_example_explanation(example, task_type="review"):
    if task_type == "review":
        output_texts = [
            {"role": "user", "content": f"Is this hotel review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Truthful"},
            {"role": "user", "content": f"### Question: Can you explain three main reasons why the review is truthful? Give high-level reasons, such as [reason1] Balanced evaluation"},
        ]
    elif task_type == "yelp":
        output_texts = [
            {"role": "user", "content": f"Is this restaurant review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Truthful"},
            {"role": "user", "content": f"### Question: Can you explain three main reasons why the review is truthful? Give high-level reasons, such as [reason1] Balanced evaluation"},
        ]
    elif task_type == "amazon":
        review_example = "I only wanted to use this to charge two phones from one adapter.  This item at first seemed to be of decent quality.  However, after 3 months of occasional use, the casing of one of the male plugs just fell apart in my hand as I was plugging it in. I did not apply undue force when it happened. After closer inspection, I could see how weak the plastic was -- tiny, brittle plastic clips hold the case together. I might have been able to glue or tape it back together, but given that it charges $500 phones, not worth the risk of a short.  There is a diode and and two wires soldered inside the housing that broke that could easilly short circuit.  I do not recommend this product if you value the items you are charging."
        explanation_example = "### Answer: 1. Firsthand experience: The reviewer shares a personal account of using the product over three months, offering a credible, real-world perspective rather than speculation.\n2. Balanced, honest judgment: They mention that the product initially seemed decent, showing they were not biased from the start."
        output_texts = [
            {"role": "user",
             "content": f"Is this product review truthful or deceptive? \n### Review: {review_example}"},
            {"role": "assistant", "content": f"### Answer: Truthful"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is truthful?"},
            {"role": "assistant", "content": explanation_example},
            {"role": "user",
             "content": f"Is this product review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Truthful"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is truthful?"},
        ]

    else:
        raise ValueError("Invalid task type")

    # output_texts.append(text)
    return output_texts


def formatting_prompts_func_fake_pred_explanation(example, task_type="review"):
    if task_type == "review":
        review_example = "My stay at the Hotel Monaco recently was fantastic. We got a very reasonable price for our stay (especially since we were a AAA member), and there was plenty of perks to utilize; in-room spa treatments and an evening wine wine hour to name a few. Another thing that the kids really enjoyed was that, upon request, the staff brought us a fish in its own fishbowl for our room. How cool is that! The staff were all very helpful and friendly and our stay was very enjoyable. I would definitely recommend the Hotel Monaco to anyone in the downtown Chicago area."
        explanation_example = "### Answer: [reason1] Generic and overly positive tone: The review maintains a very positive tone without any specific details or occurrences that would substantiate such enthusiasm. The language used is quite general, lacking specific details or instances that typically accompany genuine experiences.\n [reason2] Uncommon or unrealistic details: The mention of receiving a fish in a fishbowl upon request is an uncommon and specific detail. While some hotels do offer unique services, the presentation of this detail, without further elaboration or context, seems exaggerated and implausible, casting doubt on the review's authenticity.\n"
        # text = (f"[INST] ### Review: {review_example}\n\nQuestion: Can you explain the main reasons why the review is deceptive in the format of `### [Reason summary]: [Reason details]`?[/INST] \n{explanation_example}\n"
        #         f"[INST] ### Review: {example['review']}\n\nQuestion: Can you explain the main reasons why the review is deceptive in the format of `### [Reason summary]: [Reason details]`?[/INST] \n")
        output_texts = [
            {"role": "user", "content": f"Is this hotel review truthful or deceptive? \n### Review: {review_example}"},
            {"role": "assistant", "content": f"### Answer: Deceptive"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is deceptive?"},
            {"role": "assistant", "content": explanation_example},
            {"role": "user", "content": f"Is this hotel review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Deceptive"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is deceptive?"},
        ]

    elif task_type == "yelp":
        review_example = "Gaia Italian cafe was great! The atmosphere was warm and cozy, and definitely reminded us of Italy, where we had recently been. The cappuccino was robust, served in a generous size cup, and cheap. The flakey crust pastry had a big burst of warm chocolate in it, and the cookie the owner brought to us to try was delicious. All homemade, as were the Italian-style sandwiches, which we did not sample because it was morning. This is an authentic Italian coffee bar, in the heart of the lower east side."
        explanation_example = "### Answer: [reason1] Overly Positive and Generic Praise: The review lacks any meaningful critique or balanced perspective, which can be a red flag for deceptive reviews. It only highlights positive aspects in an exaggerated manner.\n [reason2] Lack of Specific Details: While it describes some items (e.g., cappuccino, pastry, cookie), the descriptions are vague and could apply to many cafes. Authentic reviews tend to provide more concrete details (e.g., specific flavors, textures, or service experiences).\n [reason3] Implausible Personal Experience – The mention of having 'recently been' to Italy seems like an attempt to boost credibility. However, the connection feels forced and may be an effort to convince readers of authenticity rather than a genuine reflection."
        output_texts = [
            {"role": "user", "content": f"Is this restaurant review truthful or deceptive? \n### Review: {review_example}"},
            {"role": "assistant", "content": f"### Answer: Deceptive"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is deceptive?"},
            {"role": "assistant", "content": explanation_example},
            {"role": "user",
             "content": f"Is this restaurant review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Deceptive"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is deceptive?"},
        ]

    elif task_type == "amazon":
        review_example = "I was looking to downsize from an otterbox defender (whose holster's clip failed after one year) and this fits the bill nicely. Unlike the defender, the outside of the case is hard so it slides around (and in and out of your pocket) easily. You also don't have to open and close littler rubber doors to gain access to the headphone jack and charging/syncing port. The only hassle is that the rubber lining around the headphone jack wouldn't allow some of my older cheap cords or my good sony MDR 7506 headphones to plug in. Trimming the rubber solved the cheap cord problems but I had to replace the cord on the sonys with a hacked media bridge cord with a stepped plug on it."
        explanation_example = "### Answer: [reason1] Minimizes major flaws: The review glosses over a serious issue — the case blocks headphone and charging ports — by treating it as a minor fix.\n [reason2] Shifts blame: Suggests the problem is due to 'older cheap cords' rather than a design flaw, misleading readers."
        output_texts = [
            {"role": "user", "content": f"Is this product review truthful or deceptive? \n### Review: {review_example}"},
            {"role": "assistant", "content": f"### Answer: Deceptive"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is deceptive?"},
            {"role": "assistant", "content": explanation_example},
            {"role": "user", "content": f"Is this product review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Deceptive"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is deceptive?"},
        ]

    else:
        raise ValueError("Invalid task type")

    return output_texts


def formatting_prompts_func_fake_pred_single_explanation(example):
    review_example = "My stay at the Hotel Monaco recently was fantastic. We got a very reasonable price for our stay (especially since we were a AAA member), and there was plenty of perks to utilize; in-room spa treatments and an evening wine wine hour to name a few. Another thing that the kids really enjoyed was that, upon request, the staff brought us a fish in its own fishbowl for our room. How cool is that! The staff were all very helpful and friendly and our stay was very enjoyable. I would definitely recommend the Hotel Monaco to anyone in the downtown Chicago area."
    explanation_example = "### Answer:\nUncommon or unrealistic details: The mention of receiving a fish in a fishbowl upon request is an uncommon and specific detail. While some hotels do offer unique services, the presentation of this detail, without further elaboration or context, seems exaggerated and implausible, casting doubt on the review's authenticity."
    # text = (f"[INST] ### Review: {review_example}\n\nQuestion: Can you explain the main reasons why the review is deceptive in the format of `### [Reason summary]: [Reason details]`?[/INST] \n{explanation_example}\n"
    #         f"[INST] ### Review: {example['review']}\n\nQuestion: Can you explain the main reasons why the review is deceptive in the format of `### [Reason summary]: [Reason details]`?[/INST] \n")
    output_texts = [
        # {"role": "user", "content": f"Is this hotel review truthful or deceptive? \n### Review: {review_example}"},
        # {"role": "assistant", "content": f"### Answer: Deceptive"},
        # {"role": "user", "content": f"### Question: Can you tell the main reason why the review is deceptive?"},
        # {"role": "assistant", "content": explanation_example},
        {"role": "user", "content": f"Is this hotel review truthful or deceptive? \n### Review: {example['review']}"},
        {"role": "assistant", "content": f"### Answer: Deceptive"},
        {"role": "user", "content": f"### Question: Can you tell the main reason why the review is deceptive?"},
    ]
    return output_texts


def formatting_prompts_func_fake_pred_zeroshot_explanation(example, task_type="review"):
    if task_type == "review":
        output_texts = [
            {"role": "user", "content": f"Is this hotel review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Deceptive"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is deceptive?"},
        ]
    elif task_type == "yelp":
        output_texts = [
            {"role": "user", "content": f"Is this restaurant review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Deceptive"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is deceptive?"},
        ]
    elif task_type == "amazon":
        output_texts = [
            {"role": "user", "content": f"Is this product review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Deceptive"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is deceptive?"},
        ]
    else:
        raise ValueError("Invalid task type")
    return output_texts


def formatting_prompts_func_fake_pred_example_explanation(example, task_type="review"):
    if task_type == "review":
        output_texts = [
            {"role": "user", "content": f"Is this hotel review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Deceptive"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is deceptive? Give high-level reasons, such as [reason1] Uncommon or unrealistic details"},
        ]
    elif task_type == "yelp":
        output_texts = [
            {"role": "user", "content": f"Is this restaurant review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Deceptive"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is deceptive? Give high-level reasons, such as [reason1] Uncommon or unrealistic details"},
        ]
    elif task_type == "amazon":
        review_example = "I was looking to downsize from an otterbox defender (whose holster's clip failed after one year) and this fits the bill nicely. Unlike the defender, the outside of the case is hard so it slides around (and in and out of your pocket) easily. You also don't have to open and close littler rubber doors to gain access to the headphone jack and charging/syncing port. The only hassle is that the rubber lining around the headphone jack wouldn't allow some of my older cheap cords or my good sony MDR 7506 headphones to plug in. Trimming the rubber solved the cheap cord problems but I had to replace the cord on the sonys with a hacked media bridge cord with a stepped plug on it."
        explanation_example = "### Answer: 1. Minimizes major flaws: The review glosses over a serious issue — the case blocks headphone and charging ports — by treating it as a minor fix.\n2. Unfair comparison: Frames the product favorably by criticizing a competitor, instead of honestly assessing this product's own shortcomings."
        output_texts = [
            {"role": "user",
             "content": f"Is this product review truthful or deceptive? \n### Review: {review_example}"},
            {"role": "assistant", "content": f"### Answer: Deceptive"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is deceptive?"},
            {"role": "assistant", "content": explanation_example},
            {"role": "user",
             "content": f"Is this product review truthful or deceptive? \n### Review: {example['review']}"},
            {"role": "assistant", "content": f"### Answer: Deceptive"},
            {"role": "user", "content": f"### Question: Can you explain the main reasons why the review is deceptive?"},
        ]
    else:
        raise ValueError("Invalid task type")
    return output_texts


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
        "--val_data_file",
    )
    parser.add_argument(
        "--output_json_file",
    )
    parser.add_argument(
        "--do_sampling",
        default=0,
        type=int,
    )
    parser.add_argument(
        "--temperature",
        default=1.0,
        type=float,
    )
    parser.add_argument(
        "--top_k",
        default=0,
        type=int,
    )
    parser.add_argument(
        "--top_p",
        default=-1,
        type=float,
    )
    parser.add_argument(
        "--task_type",
        default="review",
        type=str
    )
    parser.add_argument(
        "--sample_size",
        default=40,
        type=int,
    )
    parser.add_argument(
        "--num_batches",
        default=10,
        type=int,
    )
    parser.add_argument(
        "--zero_shot",  # 1: not use examples, 0: use examples. 2: use one small example
        default=0,
        type=int,
    )

    args = parser.parse_args()
    print("Args: ", args)

    # model_name = "meta-llama/Llama-2-13b-hf"
    # model_name = "meta-llama/Llama-2-13b-chat-hf"
    new_model = "trained_models/{}/best/".format(args.model_name)

    val_data = load_dataset("json", data_files=args.val_data_file, split="train")

    # Reload model in FP16 and merge it with LoRA weights
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_name,
        # low_cpu_mem_usage=True,
        return_dict=True,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(base_model, new_model)
    model = model.merge_and_unload()

    # Reload tokenizer to save it
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_name)
    # tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # val_accuracy = generate_prediction(val_data, model, tokenizer)
    # print("Validation accuracy: ", val_accuracy)

    output_json_file = args.output_json_file

    if args.do_sampling:
        sample_explanation(val_data, model, tokenizer, output_json_file, args.task_type,
                           sample_size=args.sample_size, num_batches=args.num_batches, temperature=args.temperature,
                           zeroshot=args.zero_shot, top_k=args.top_k)
    else:
        generate_prediction_explanation(val_data, model, tokenizer, output_json_file, args.task_type, zeroshot=args.zero_shot,
                                        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)

