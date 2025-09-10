import wandb
from zoneinfo import ZoneInfo
from transformers import (
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    DataCollatorForLanguageModeling,
    Trainer,
)
from transformers.trainer_utils import get_last_checkpoint
from utils import show_mem_usage
import datetime
import os
import math
import torch
import logging

SEED = int(os.getenv("SEED"))

logger = logging.getLogger(__name__)


# class Task:
#     def __init__(self, type, num_classes=1):
#         if type not in ["classification", "regression"]:
#             raise ValueError(
#                 "Invalid task type. Must be 'classification' or 'regression'."
#             )
#         if type == "classification" and num_classes == 1:
#             raise ValueError(
#                 "Invalid number of classes. Must be at least 2 for classification tasks."
#             )
#         if type == "regression" and num_classes != 1:
#             raise ValueError("Do not pass num_classes for regression tasks")
#         self.type = type
#         self.num_classes = num_classes


class CLIMBModel:
    def __init__(self, model_name, architecture, config, tokenizer):
        self.model_name = model_name
        self.architecture = architecture
        self.config = config
        self.tokenizer = tokenizer
        self.mlm_model_path = f"mlm/{model_name}"

        self.model = AutoModelForMaskedLM.from_config(self.config)
        logger.info(f"model parameter count {self.model.num_parameters()}")
        # Forget learned weights
        # self.model.apply(self.model._init_weights)

    #     def configure_mtr(self, task):
    #         self.model = AutoModelForSequenceClassification.from_pretrained(
    #             f"{self.mlm_model_path}/best",
    #             num_classes=task.num_classes,
    #             ignore_mismatched_sizes=True,
    #         )

    def mlm(self, training_args, dataset, mlm_probability=0.15, test_size=0.1):
        """
        Trains model on Masked Language Modeling (filling in gaps)
        """
        split = dataset.train_test_split(test_size=test_size, seed=SEED)
        logger.info("created train-test split")
        training_args.output_dir = f"./results/{self.mlm_model_path}"
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer, mlm=True, mlm_probability=mlm_probability
        )
        show_mem_usage()

        def compute_metrics(eval_pred):
            # The labels for unmasked tokens is defaulted to -100, and these labels should be ignored
            ignore_label = -100
            # loss_fn = torch.nn.CrossEntropyLoss(ignore_index=ignore_label)

            logits, labels = eval_pred
            logits = torch.from_numpy(logits)
            labels = torch.from_numpy(labels)

            predictions = torch.argmax(logits, axis=-1)
            mask = labels != ignore_label
            accuracy = (predictions[mask] == labels[mask]).mean()

            # loss = loss_fn(logits.view(-1, logits.shape[-1]), labels.view(-1))
            # try:
            #     perplexity = math.exp(loss.item())
            # except OverflowError:
            #     perplexity = float("inf")
            reserved_bytes = torch.cuda.memory_reserved()

            memory = reserved_bytes / 1024**3
            msg = {"accuracy": accuracy, "memory": memory}
            logger.info(f"accuracy: {accuracy}  memory: {memory}")
            if wandb.run:
                wandb.log(msg)
            return msg

        now = datetime.datetime.now(tz=ZoneInfo("Europe/Berlin")).strftime(
            "%Y-%m-%d_%H-%M"
        )

        run = wandb.init(
            entity="chemical_language_model",
            project="CLIMB",
            name=f"{self.model_name}_mlm_{now}",
            config=self.config,
        )
        logger.info("started wandb run")

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=split["train"],
            eval_dataset=split["test"],
            data_collator=data_collator,
            compute_metrics=compute_metrics,
        )

        show_mem_usage()

        last_checkpoint = None
        if os.path.isdir(training_args.output_dir):
            last_checkpoint = get_last_checkpoint(training_args.output_dir)
        logger.info(f"Last checkpoint: {last_checkpoint}")

        trainer.train(resume_from_checkpoint=last_checkpoint)
        logger.info("finished training")

        trainer.save_model()
        logger.info("saved best model")
        wandb.finish()
        return trainer

    #     def mtr(self, training_args, task, dataset, test_size=1.1):
    #         """
    #         Trains entire model weights on regression/classification
    #         """
    #         split = dataset.train_test_split(test_size=test_size, seed=SEED)
    #         self.configure_mtr(task)
    #         data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
    #
    #         def compute_metrics(eval_pred):
    #             logits, labels = eval_pred
    #             res = {}
    #             if task.type == "classification":
    #                 predictions = np.argmax(logits, axis=-1)
    #                 res = {"accuracy": (predictions == labels).mean()}
    #             elif task.type == "regression":
    #                 res = {"mse": ((logits - labels) ** 2).mean().item()}
    #             if wandb.run:
    #                 wandb.log(res)
    #             return res
    #
    #         trainer = Trainer(
    #             model=self.model,
    #             args=training_args,
    #             train_dataset=split["train"],
    #             eval_dataset=split["test"],
    #             data_collator=data_collator,
    #             compute_metrics=compute_metrics,
    #         )
    #
    #         now = datetime.datetime.now(tz=ZoneInfo("Europe/Berlin")).strftime(
    #             "%Y-%m-%d_%H-%M"
    #         )
    #         run = wandb.init(
    #             entity="chemical_language_model",
    #             project="CLIMB",
    #             name=f"{self.model_name}_mtr_{now}",
    #             config=self.config,
    #         )
    #
    #         trainer.train()
    #         # Create directory if it doesn't exist
    #         os.makedirs(f"{training_args.output_dir}/best", exist_ok=True)
    #         trainer.save_model(f"{training_args.output_dir}/best")
    #         wandb.finish()
    #         return trainer

    def push(self, model_name):
        self.model.push_to_hub(model_name)
