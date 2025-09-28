import os
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel,AutoPeftModelForCausalLM

torch.cuda.empty_cache()

# Update the path accordingly
adapter_dir = 'trained_models/llama2_13b_finetune_review/best/'
output_dir = 'trained_models/llama2_13b_finetune_review_merged'

model_name = "meta-llama/Llama-2-13b-chat-hf"
# model_name = "mistralai/Mistral-7B-Instruct-v0.3"
# model_name = "01-ai/Yi-1.5-9B-Chat"
base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    low_cpu_mem_usage=True,
    return_dict=True,
    # device_map={"": 0},
    device_map="auto",
    torch_dtype=torch.bfloat16,
)
model = PeftModel.from_pretrained(base_model, adapter_dir)
model = model.merge_and_unload()

# tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
tokenizer = AutoTokenizer.from_pretrained(model_name)

output_merged_dir = os.path.join(output_dir, "final_merged_checkpoint")
model.save_pretrained(output_merged_dir, safe_serialization=True)
tokenizer.save_pretrained(output_merged_dir)

print("Merged model saved to: ", output_merged_dir)
