import os
import json
import hashlib
import random
import numpy as np
import torch
import re
from datasets import Dataset


def generate_api(tokenizer, model, input_ids, sample, top_p, max_new_tokens, use_cache):
    return model.generate(
        **input_ids,
        max_length=max_new_tokens,
        do_sample=sample,
        temperature=None,
        top_p=top_p,
        top_k=None,
        output_scores=True,
        return_dict_in_generate=True,
        pad_token_id=tokenizer.eos_token_id,
        use_cache=use_cache,
    )


def build_results_filepath(response_type, experiment_dir, partition, overwrite=False):
    response_dir = os.path.join(experiment_dir, response_type)
    os.makedirs(response_dir, exist_ok=True)
    filepath = os.path.join(response_dir, f"{partition if partition is not None else 'merged'}.jsonl")
    if os.path.exists(filepath) and not overwrite:
        raise FileExistsError(f"File {filepath} already exists.")
    return filepath


def get_mask_by_text(prompt_tokenized, constraint_tokenized):
    mask = torch.zeros(len(prompt_tokenized), dtype=torch.int8)

    for i in range(len(prompt_tokenized) - len(constraint_tokenized) + 1):
        if prompt_tokenized[i : i + len(constraint_tokenized)] == constraint_tokenized:
            mask[i : i + len(constraint_tokenized)] = 1
            return mask

    raise ValueError("Constraint text not found in tokenized prompt.")


def role_model_rule(prompt_tokenized: list[str], idx: int, model_family: str = "llama3"):
    if model_family == "llama3":
        return prompt_tokenized[idx - 1] == "<|start_header_id|>" and prompt_tokenized[idx + 1] == "<|end_header_id|>"
    elif model_family == "qwen2":
        return prompt_tokenized[idx - 1] == "<|im_start|>"


def find_idx(prompt_tokenized: list[str], role_for_idx: str, nth_occurrence=1, model_family: str = "llama3"):
    for i in range(len(prompt_tokenized)):
        if prompt_tokenized[i] == role_for_idx:
            if role_model_rule(prompt_tokenized, i, model_family):
                nth_occurrence -= 1
                if nth_occurrence == 0:
                    return i


def get_mask_by_role(
    prompt_tokenized: list[str],
    role: str,
    model_family: str = "llama3",
    tokenized_date_block: list | None = None,
    is_post_prompt: bool = False,
):
    mask = torch.zeros(len(prompt_tokenized), dtype=torch.int8)
    n_intervals = 2 if role == "system" and is_post_prompt else 1
    role_pairs = {
        "system": ("user", "assistant"),
        "user": ("system",) if is_post_prompt else ("assistant",),
    }
    for i in range(1, n_intervals + 1):
        role_idx = find_idx(prompt_tokenized, role, i, model_family)
        role_start_idx = role_idx + (3 if model_family == "llama3" else 2)  # skip special tokens and \n
        if tokenized_date_block and i == 1 and role == "system":  # skip date block
            role_start_idx += len(tokenized_date_block)

        next_role = role_pairs[role][i - 1]
        next_role_idx = find_idx(
            prompt_tokenized, next_role, 2 if is_post_prompt and role == "user" else 1, model_family
        )
        role_end_idx = next_role_idx - (2 if model_family == "llama3" else 3)

        mask[role_start_idx:role_end_idx] = 1

    return mask


def get_experiment_dir(args):
    experiment_hash = hashlib.md5(json.dumps(vars(args), sort_keys=True).encode()).hexdigest()[:8]
    print(f"Experiment hash: {experiment_hash}")
    experiment_dir = os.path.join(args.results_dir, os.path.dirname(args.dataset_path), experiment_hash)
    os.makedirs(experiment_dir, exist_ok=True)
    return experiment_dir


def write_config(args_dict, experiment_dir):
    config_filepath = os.path.join(experiment_dir, "config.json")
    if not os.path.exists(config_filepath):
        with open(config_filepath, "w") as f:
            json.dump(args_dict, f, indent=4)


def partition_dataset(dataset, partition, num_partitions):
    dataset_len = len(dataset)
    if partition is not None:
        start_idx = dataset_len // num_partitions * partition
        end_idx = dataset_len // num_partitions * (partition + 1) if partition < num_partitions - 1 else dataset_len
        dataset = (
            dataset.select(list(range(start_idx, end_idx)))
            if isinstance(dataset, Dataset)
            else dataset[start_idx:end_idx]
        )
    print(f"Dataset length: {dataset_len}, partition length: {len(dataset)}")
    print(f"Partition: {partition}")
    return dataset


def set_seeds(seed_value=42):
    """
    Sets the seeds for random, numpy, and torch to ensure reproducibility.
    """
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)

    # Set seeds for CUDA, if available
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)  # For multi-GPU setups

    # Configure PyTorch to use deterministic algorithms
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Set PYTHONHASHSEED environment variable
    # Note: This should ideally be set before the Python interpreter starts.
    os.environ["PYTHONHASHSEED"] = str(seed_value)

    print(f"Seeds set for reproducibility: {seed_value}")


def preprocess_ctx(ctx):
    """Remove special tokens"""
    ctx = ctx.replace("[PAR]", "\n")
    ctx = ctx.replace("[DOC]", "")
    ctx = ctx.replace("[TLE]", "")
    ctx = ctx.replace("[SEP]", "")
    ctx = ctx.strip()
    return ctx


def calculate_entropy(probs):
    """Calculates the Shannon entropy of a probability distribution."""
    return -torch.sum(probs * torch.log2(probs + 1e-9), dim=-1).item()


DATE_BLOCK_PATTERN = r"Cutting Knowledge Date: .*?\nToday Date: .*?\n\n"


def remove_date_block(text: str) -> str:
    return re.sub(DATE_BLOCK_PATTERN, "", text)
