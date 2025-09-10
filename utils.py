import os
import logging
import torch

logger = logging.getLogger(__name__)

SEED = int(os.getenv("SEED"))


def wandb_login():
    import wandb

    KEY = os.getenv("WANDB_API_KEY")
    wandb.login(key=KEY)


def hf_login():
    from huggingface_hub import login

    TOKEN = os.getenv("HF_TOKEN")
    login(token=TOKEN)


def load_regex_tokenizer():
    from transformers import PreTrainedTokenizerFast

    regex_tokenizer = PreTrainedTokenizerFast.from_pretrained(
        "yzimmermann/REGEX-PubChem"
    )
    return regex_tokenizer


def load_bpe_tokenizer():
    bpe_tokenizer = PreTrainedTokenizerFast.from_pretrained("leosct/smiles-bpe")
    return bpe_tokenizer


def load_smiles():
    from datasets import load_dataset

    ds_dict = load_dataset("yzimmermann/smiles-dump")
    return ds_dict


def load_downstream():
    from datasets import load_dataset

    ds_dict = load_dataset("leosct/climb-downstream")
    return ds_dict


def load_sample(ds, size):
    ds_select = ds.shuffle(seed=SEED).select(range(size))
    return ds_select


def load_config(tokenizer, architecture):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(architecture)
    config.vocab_size = tokenizer.vocab_size
    config.pad_token_id = tokenizer.pad_token_id
    # config.hidden_size = 384
    return config


def load_training_args():
    from transformers import TrainingArguments

    repo_id = "leosct/climb_regex_tokenizer_mlm"
    lr = 1e-4
    bs = 128  # H100 has lots of RAM
    epochs = 5
    training_args = TrainingArguments(
        # output
        output_dir="./results",
        overwrite_output_dir=True,
        # training hyperparameters
        learning_rate=lr,
        num_train_epochs=epochs,
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=bs,
        gradient_accumulation_steps=4,
        # save settings
        save_strategy="steps",
        save_steps=5_000,
        save_total_limit=3,
        # logging settings
        logging_dir="./logs",
        logging_strategy="steps",
        logging_steps=1_000,
        # eval settings
        eval_strategy="steps",
        eval_steps=5_000,
        # hf settings
        push_to_hub=True,
        hub_model_id=repo_id,
        hub_strategy="checkpoint",
        hub_token=os.getenv("HF_TOKEN"),
        # performance stuff
        bf16=True,
        gradient_checkpointing=False,
        torch_compile=True,
        dataloader_num_workers=8,
        # random
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="wandb",
    )
    return training_args


def show_mem_usage():
    reserved_bytes = torch.cuda.memory_reserved()
    reserved_GB = reserved_bytes / 1024**3
    logger.info(f"Used memory: {reserved_GB:.2f} GB")
