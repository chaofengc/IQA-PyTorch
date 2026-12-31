"""DBCNN model with coarse-to-fine training and finetuning stages."""

from pyiqa.utils import get_root_logger
from pyiqa.utils.registry import MODEL_REGISTRY
from pyiqa.models import lr_scheduler as lr_scheduler
from .general_iqa_model import GeneralIQAModel


@MODEL_REGISTRY.register()
class DBCNNModel(GeneralIQAModel):
    """General module to train an IQA network."""

    def __init__(self, opt):
        """Initialize the DBCNN model from options.

        Args:
            opt (dict): Model and training options.
        """
        super(DBCNNModel, self).__init__(opt)
        self.train_stage = 'train'

    def reset_optimizers_finetune(self):
        """Reset all parameters, optimizer, and schedulers for finetuning."""
        logger = get_root_logger()
        logger.info('\n Start finetune stage. Set all parameters trainable\n')
        train_opt = self.opt['train']
        optim_params = []
        for k, v in self.net.named_parameters():
            v.requires_grad = True
            optim_params.append(v)

        optim_type = train_opt['optim_finetune'].pop('type')
        self.optimizer = self.get_optimizer(
            optim_type, optim_params, **train_opt['optim_finetune']
        )
        self.optimizers = [self.optimizer]

        # reset schedulers
        self.schedulers = []
        self.setup_schedulers('scheduler_finetune')

    def optimize_parameters(self, current_iter):
        """Run a training iteration, entering the finetuning stage when scheduled.

        Args:
            current_iter (int): Current training iteration.
        """
        if (
            current_iter >= self.opt['train']['finetune_start_iter']
            and self.train_stage != 'finetune'
        ):
            # copy best model from coarse training stage and reset optimizers
            self.copy_model(self.net_best, self.net)
            self.reset_optimizers_finetune()
            self.train_stage = 'finetune'

        super().optimize_parameters(current_iter)
