#!python3.14
import lightning as L
import torch.nn.functional as F
from torch import Tensor, nn, optim


# define the LightningModule
class LitAutoEncoder(L.LightningModule):
    """Fully connected autoencoder that reconstructs flattened inputs."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 3,
        hidden_dim_enc: int = 64,
        hidden_dim_dec: int = 64,
        lr: float = 1e-3,
    ) -> None:
        """Build the encoder and decoder and initialize their weights.

        Args:
            in_features: Number of features of a flattened input.
            hidden_dim: Dimension of the latent representation.
            hidden_dim_enc: Number of hidden units in the encoder.
            hidden_dim_dec: Number of hidden units in the decoder.
            lr: Learning rate of the Adam optimizer.
        """
        super().__init__()
        self.save_hyperparameters()

        # Keep the learning rate as a typed attribute for the optimizer
        self.lr: float = lr

        # Flatten (batch_size, *input_shape) into (batch_size, in_features)
        self.flatten: nn.Flatten = nn.Flatten()

        self.encoder: nn.Sequential = nn.Sequential(
            nn.Linear(in_features, hidden_dim_enc),
            nn.ReLU(),
            nn.Linear(hidden_dim_enc, hidden_dim),
        )
        self.decoder: nn.Sequential = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim_dec),
            nn.ReLU(),
            nn.Linear(hidden_dim_dec, in_features),
        )

        # Recursively initialize weights of all submodules
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Initialize weights of a single module.

        Args:
            module: Module passed by nn.Module.apply.
        """

        # Initialize linear layers: He init for weights, zeros for biases
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def training_step(
        self, batch: tuple[Tensor, Tensor], batch_idx: int
    ) -> Tensor:
        """Compute the reconstruction loss for one training batch.

        Args:
            batch: Pair of inputs (batch_size, *input_shape) and labels
                (batch_size,). Inputs are flattened inside the model.
                The labels are not used.
            batch_idx: Index of the batch in the epoch.

        Returns:
            Mean squared error between the reconstruction and the input.
        """
        # x: (batch_size, *input_shape), dtype=float32
        x: Tensor
        x, _ = batch
        # x: (batch_size, in_features), dtype=float32
        x = self.flatten(x)
        # z: (batch_size, hidden_dim), dtype=float32
        z: Tensor = self.encoder(x)
        # x_hat: (batch_size, in_features), dtype=float32
        x_hat: Tensor = self.decoder(z)
        # loss: (), dtype=float32
        loss: Tensor = F.mse_loss(x_hat, x)
        # Logging to TensorBoard (if installed) by default
        self.log("train_loss", loss)
        return loss

    def validation_step(
        self, batch: tuple[Tensor, Tensor], batch_idx: int
    ) -> None:
        """Compute and log the reconstruction loss for one validation batch.

        The loss is logged as "val_loss".

        Args:
            batch: Pair of inputs (batch_size, *input_shape) and labels
                (batch_size,). Inputs are flattened inside the model.
                The labels are not used.
            batch_idx: Index of the batch in the epoch.
        """
        # x: (batch_size, *input_shape), dtype=float32
        x: Tensor
        x, _ = batch
        # x: (batch_size, in_features), dtype=float32
        x = self.flatten(x)
        # z: (batch_size, hidden_dim), dtype=float32
        z: Tensor = self.encoder(x)
        # x_hat: (batch_size, in_features), dtype=float32
        x_hat: Tensor = self.decoder(z)
        # val_loss: (), dtype=float32
        val_loss: Tensor = F.mse_loss(x_hat, x)
        self.log("val_loss", val_loss)

    def test_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> None:
        """Compute and log the reconstruction loss for one test batch.

        The loss is logged as "test_loss".

        Args:
            batch: Pair of inputs (batch_size, *input_shape) and labels
                (batch_size,). Inputs are flattened inside the model.
                The labels are not used.
            batch_idx: Index of the batch in the epoch.
        """
        # x: (batch_size, *input_shape), dtype=float32
        x: Tensor
        x, _ = batch
        # x: (batch_size, in_features), dtype=float32
        x = self.flatten(x)
        # z: (batch_size, hidden_dim), dtype=float32
        z: Tensor = self.encoder(x)
        # x_hat: (batch_size, in_features), dtype=float32
        x_hat: Tensor = self.decoder(z)
        # test_loss: (), dtype=float32
        test_loss: Tensor = F.mse_loss(x_hat, x)
        self.log("test_loss", test_loss)

    def configure_optimizers(self) -> optim.Optimizer:
        """Create the optimizer for training.

        Returns:
            Adam optimizer using the learning rate in self.lr.
        """
        optimizer: optim.Optimizer = optim.Adam(self.parameters(), lr=self.lr)
        return optimizer
