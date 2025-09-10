from utils import (
    wandb_login,
    hf_login,
    load_smiles,
    load_sample,
    load_training_args,
    load_regex_tokenizer,
    load_bpe_tokenizer,
    load_config,
    show_mem_usage,
)
from model import CLIMBModel
from dotenv import load_dotenv
import logging
import sys
import gc
import torch
import os


load_dotenv()


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S %Z",
        level=logging.INFO,
        stream=sys.stdout,
    )
    logger = logging.getLogger(__name__)

    wandb_login()
    logger.info("logged into wandb")
    hf_login()
    logger.info("logged into hf")

    smiles = load_smiles()
    logger.info("loaded smiles")
    show_mem_usage()
    smiles_select = smiles["train"]
    logger.info("selected sample")
    show_mem_usage()

    training_args = load_training_args()
    logger.info("loaded training args")
    tokenizer = load_regex_tokenizer()
    logger.info("loaded regex tokenizer")
    architecture = "answerdotai/ModernBERT-base"
    config = load_config(tokenizer, architecture)
    logger.info("loaded config")
    show_mem_usage()

    ds = smiles_select.map(
        lambda x: tokenizer(x["SMILES"], truncation=True, padding=False),
        batched=True,
        batch_size=100_000,
        num_proc=os.cpu_count(),
    )
    logger.info("tokenized dataset")
    show_mem_usage()
    model = CLIMBModel("regex_tokenizer", architecture, config, tokenizer)
    show_mem_usage()
    logger.info("starting mlm")
    trainer = model.mlm(training_args, ds)

    del trainer
    gc.collect()
    torch.cuda.empty_cache()
