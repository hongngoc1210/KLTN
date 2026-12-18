"""Training callbacks specific to generative repair."""

from transformers import EarlyStoppingCallback


class MinEpochEarlyStoppingCallback(EarlyStoppingCallback):
    """Do not let flat copy-model metrics stop training during warm-up."""

    def __init__(self, *, min_epochs: int, patience: int, threshold: float = 0.0):
        super().__init__(early_stopping_patience=patience,
                         early_stopping_threshold=threshold)
        self.min_epochs = max(0, int(min_epochs))

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        if (state.epoch or 0) < self.min_epochs:
            self.early_stopping_patience_counter = 0
            control.should_training_stop = False
            return control
        return super().on_evaluate(args, state, control, metrics, **kwargs)
