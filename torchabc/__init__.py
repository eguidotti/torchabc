import abc
import torch
from torch import Tensor
from torch.nn import Module
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau
from functools import cached_property
from collections import deque
from typing import Any, Iterable, Optional, Union, Callable

from .profiler import Profiler


class TorchABC(abc.ABC):
    """
    A simple abstract class for training and inference in PyTorch.
    """

    def __init__(self, device: Optional[Union[str, torch.device]] = None, logger: Callable = print, 
                 hparams: Optional[dict] = None, **kwargs) -> None:
        """Initialize the model.

        Parameters
        ----------
        device : str or torch.device, optional
            The device to use. Defaults to None, which will try CUDA, then MPS, and 
            finally fall back to CPU.
        logger : Callable, optional
            A logging function that takes a dictionary in input. Defaults to print.
        hparams : dict, optional
            An optional dictionary of hyperparameters.
        **kwargs :
            Arbitrary keyword arguments.
        """
        super().__init__()
        self.state: dict[str, Any] = {}
        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        self.logger = logger
        self.hparams = hparams.copy() if hparams else {}
        self.__dict__.update(kwargs)

    def train(self, epochs: int, gas: int = 1, mas: Optional[int] = None, 
              on: str = 'train', val: str = 'val', out: Optional[str] = None,
              profile: bool = False) -> None:
        """Train the model.
        
        Parameters
        ----------
        epochs : int
            The number of training epochs to perform.
        gas : int, optional
            Gradient accumulation steps. The number of batches to process 
            before backpropagating the loss.
        mas : int, optional
            Metrics accumulation steps. The number of batches to process 
            before computing and logging metrics. Defaults to `gas`.
        on : str, optional
            The name of the dataloader to use for training.
        val : str, optional
            The name of an optional dataloader to use for validation.
        out : str, optional
            The output path to save checkpoints.
        profile : bool, optional
            If True, log `<on>/time/load`, `<on>/time/forward` and `<on>/time/backward`. 
            Uses device timing events when available, so it adds negligible overhead 
            besides one synchronization every `mas` batches.
        """
        self.network.to(self.device)
        if isinstance(self.scheduler, ReduceLROnPlateau):
            if not val:
                raise ValueError(
                    "ReduceLROnPlateau scheduler requires a validation sample. "
                    "Please provide a validation dataloader with the argument `val`. "
                )
            if not hasattr(self.scheduler, 'metric'):
                raise ValueError(
                    "ReduceLROnPlateau scheduler requires a metric to monitor. "
                    "Please set self.scheduler.metric = 'name' where name is " \
                    "one of the keys returned by `self.metrics`."
                )

        start_epoch = self.state.get("epoch", 0)
        self.state.setdefault("step", 0)
        mas = mas or gas
        losses = deque(maxlen=mas)
        for epoch in range(start_epoch + 1, start_epoch + 1 + epochs):
            self.network.train()
            self.optimizer.zero_grad()
            profiler = Profiler(self.device) if profile else None
            if profiler:
                profiler.reset()

            for i, (inputs, targets) in enumerate(self.dataloaders[on], start=1):
                if profiler:
                    profiler.lap('load')

                inputs, targets = self.move((inputs, targets))
                outputs = self.network(inputs)
                if profiler:
                    profiler.lap('forward')

                loss = self.loss(outputs, targets, self.hparams)
                self.backward(loss, gas)
                self.state["step"] += 1
                if i % gas == 0:
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                if profiler:
                    profiler.lap('backward')

                losses.append(self.detach(loss))
                if i % mas == 0:
                    train_metrics = self.metrics(losses, self.hparams)
                    train_log = {"epoch": epoch, "batch": i, "step": self.state["step"]}
                    train_log.update(train_metrics)
                    if profiler:
                        train_log.update(profiler.flush())
                    self.logger({on + "/" + k: v for k, v in train_log.items()})

            if val:
                val_metrics = self.eval(on=val, profile=profile)
                val_log = {"epoch": epoch, "step": self.state["step"]}
                val_log.update(val_metrics)

            if self.scheduler:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_metrics[self.scheduler.metric])
                    val_log.update({"lr": self.scheduler.get_last_lr()})
                else:
                    self.scheduler.step()
                    val_log.update({"lr": self.scheduler.get_last_lr()})

            if val:
                self.logger({val + "/" + k: v for k, v in val_log.items()})

            if self.checkpoint(val_metrics if val else {}, out):
                break

    def eval(self, on: str, profile: bool = False) -> dict[str, float]:
        """Evaluate the model.

        Parameters
        ----------
        on : str
            The name of the dataloader to evaluate on.
        profile : bool, optional
            If True, include `time/load` and `time/forward` in the returned dict
            (no backward pass happens during evaluation).
        
        Returns
        -------
        dict
            The dictionary of evaluation metrics.
        """
        losses = deque()
        self.network.eval()
        self.network.to(self.device)
        profiler = Profiler(self.device) if profile else None
        with torch.no_grad():
            if profiler:
                profiler.reset()

            for inputs, targets in self.dataloaders[on]:
                if profiler:
                    profiler.lap('load')

                inputs, targets = self.move((inputs, targets))
                outputs = self.network(inputs)
                if profiler:
                    profiler.lap('forward')

                loss = self.loss(outputs, targets, self.hparams)
                losses.append(self.detach(loss))

        metrics = self.metrics(losses, self.hparams)
        if profiler:
            metrics.update(profiler.flush())

        return metrics

    def __call__(self, samples: Iterable[Any]) -> Any:
        """Predict raw samples.

        Parameters
        ----------
        samples : Iterable[Any]
            The raw input samples.

        Returns
        -------
        Any
            The postprocessed predictions.
        """
        self.network.eval()
        self.network.to(self.device)
        with torch.no_grad():
            samples = [
                self.preprocess(sample, self.hparams, flag='') 
                for sample in samples
            ]
            inputs = self.move(self.collate(samples))
            outputs = self.network(inputs)
        return self.postprocess(outputs, self.hparams)

    @abc.abstractmethod
    @cached_property
    def dataloaders(self) -> dict[str, DataLoader]:
        """The dataloaders.

        Return a dictionary containing multiple `DataLoader` instances. 
        The keys of the dictionary are custom names (e.g., 'train', 'val', 'test'), 
        and the values are the corresponding `torch.utils.data.DataLoader` objects.
        """
        pass

    @staticmethod
    @abc.abstractmethod
    def preprocess(sample: Any, hparams: dict, flag: str = '') -> Union[Tensor, Iterable[Tensor]]:
        """The preprocessing step.

        Transform a raw sample. This method is called when preprocessing raw samples 
        for inference. It can also be used in `self.dataloaders` with custom flags 
        for different behaviour (e.g., see examples/mnist.py for data augmentation).

        Parameters
        ----------
        sample : Any
            The raw sample.
        hparams : dict
            The hyperparameters.
        flag : str, optional
            When flag is empty, this method transforms a raw sample for inference.
            A custom flag can be used to specify a different behavior when using
            this method in `self.dataloaders` (e.g., see examples/mnist.py).

        Returns
        -------
        Union[Tensor, Iterable[Tensor]]
            The preprocessed sample.
        """
        pass

    @staticmethod
    @abc.abstractmethod
    def collate(samples: Iterable[Tensor]) -> Union[Tensor, Iterable[Tensor]]:
        """The collating step.

        Collate a batch of preprocessed samples.

        Parameters
        ----------
        samples : Iterable[Tensor]
            The preprocessed samples.

        Returns
        -------
        Union[Tensor, Iterable[Tensor]]
            The batch of collated samples.
        """
        pass

    @abc.abstractmethod
    @cached_property
    def network(self) -> Module:
        """The neural network.

        Return a `torch.nn.Module` whose input and output tensors assume 
        the batch size is the first dimension: (batch_size, ...).
        """
        pass

    @abc.abstractmethod
    @cached_property
    def optimizer(self) -> Optimizer:
        """The optimizer for training the network.

        Return a `torch.optim.Optimizer` configured for 
        `self.network.parameters()`.
        """
        pass

    @abc.abstractmethod
    @cached_property
    def scheduler(self) -> Union[None, LRScheduler, ReduceLROnPlateau]:
        """The learning rate scheduler for the optimizer.

        Return a `torch.optim.lr_scheduler.LRScheduler` or 
        `torch.optim.lr_scheduler.ReduceLROnPlateau` configured 
        for `self.optimizer`.
        """
        pass

    @staticmethod
    @abc.abstractmethod
    def loss(outputs: Union[Tensor, Iterable[Tensor]], 
             targets: Union[Tensor, Iterable[Tensor]], 
             hparams: dict) -> dict[str, Any]:
        """The loss function.

        Compute the loss and optional extra information for a single batch.
        The loss is used for training and all information are passed to `self.metrics`.

        Parameters
        ----------
        outputs : Union[Tensor, Iterable[Tensor]]
            The outputs returned by `self.network`.
        targets : Union[Tensor, Iterable[Tensor]]
            The target values.
        hparams : dict
            The hyperparameters.

        Returns
        -------
        dict[str, Any]
            Dictionary with key 'loss' and optional extra keys.
        """
        pass

    def backward(self, loss: dict[str, Any], gas: int) -> None:
        """The backpropagation step.

        Parameters
        ----------
        loss : dict[str, Any]
            Dictionary returned by `self.loss`.
        gas : int
            The number of gradient accumulation steps.
        """
        return (loss['loss'] / gas).backward()

    @staticmethod
    @abc.abstractmethod
    def metrics(losses: deque[dict[str, Any]], hparams: dict) -> dict[str, Any]:
        """The evaluation metrics.

        Compute evaluation metrics from the losses on multiple batches.

        Parameters
        ----------
        losses : deque[dict[str, Any]]
            List of dictionaries returned by `self.loss`.

        Returns
        -------
        dict[str, Any]
            Dictionary of evaluation metrics.
        """
        pass

    def checkpoint(self, metrics: dict[str, Any], out: Optional[str]):
        """The checkpointing step.

        Perform checkpointing at the end of each epoch.

        Parameters
        ----------
        metrics : dict[str, float]
            The dictionary of validation metrics.
        out : str
            Output path to save checkpoints. 

        Returns
        -------
        bool
            If this function returns True, training stops.
        """
        self.state["epoch"] = self.state.get("epoch", 0) + 1
        min_loss = self.state.get("min_loss")
        if min_loss is None or min_loss > metrics["loss"]:
            self.state["min_loss"] = metrics["loss"]
            if out is not None:
                self.save(out)
        return False

    @staticmethod
    @abc.abstractmethod
    def postprocess(outputs: Union[Tensor, Iterable[Tensor]], hparams: dict) -> Any:
        """The postprocessing step.

        Transform the outputs into postprocessed predictions. 

        Parameters
        ----------
        outputs : Union[Tensor, Iterable[Tensor]]
            The outputs returned by `self.network`.
        hparams : dict
            The hyperparameters.

        Returns
        -------
        Any
            The postprocessed predictions.
        """
        pass

    def move(self, data: Union[Tensor, Iterable[Tensor]]) -> Union[Tensor, Iterable[Tensor]]:
        """Move data to the current device.

        Parameters
        ----------
        data : Union[Tensor, Iterable[Tensor]]
            The data to move to the current device.

        Returns
        -------
        Union[Tensor, Iterable[Tensor]]
            The data moved to the current device.
        """
        if isinstance(data, Tensor):
            return data.to(self.device)
        elif isinstance(data, list):
            return [self.move(item) for item in data]
        elif isinstance(data, tuple):
            items = (self.move(item) for item in data)
            # Preserve NamedTuple subclasses instead of collapsing them to a plain tuple.
            return type(data)(*items) if hasattr(data, '_fields') else tuple(items)
        elif isinstance(data, dict):
            return {key: self.move(value) for key, value in data.items()}
        else:
            return data

    def detach(self, data: Union[Tensor, Iterable[Tensor]]) -> Union[Tensor, Iterable[Tensor]]:
        """Detach tensors from the current graph.

        Parameters
        ----------
        data : Union[Tensor, Iterable[Tensor]]
            The data to detach from the current graph.

        Returns
        -------
        Union[Tensor, Iterable[Tensor]]
            The data detached from the current graph.
        """
        if isinstance(data, Tensor):
            return data.detach()
        elif isinstance(data, list):
            return [self.detach(item) for item in data]
        elif isinstance(data, tuple):
            items = (self.detach(item) for item in data)
            # Preserve NamedTuple subclasses instead of collapsing them to a plain tuple.
            return type(data)(*items) if hasattr(data, '_fields') else tuple(items)
        elif isinstance(data, dict):
            return {key: self.detach(value) for key, value in data.items()}
        else:
            return data

    def save(self, checkpoint: str) -> None:
        """Save the model to a checkpoint.

        Parameters
        ----------
        checkpoint : str
            The path where to save the checkpoint.
        """
        torch.save({
            'state': self.state,
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
        }, checkpoint)

    def load(self, checkpoint: str) -> None:
        """Load the model from a checkpoint.

        Parameters
        ----------
        checkpoint : str
            The path of the checkpoint.
        """
        state = torch.load(checkpoint, map_location='cpu')
        self.state = state['state']
        self.network.load_state_dict(state['network_state_dict'])
        self.network.to(self.device)
        self.optimizer.load_state_dict(state['optimizer_state_dict'])
        if state['scheduler_state_dict']:
            self.scheduler.load_state_dict(state['scheduler_state_dict'])
