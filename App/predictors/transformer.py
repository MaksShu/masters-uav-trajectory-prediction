import torch
import torch.nn as nn
import numpy as np


class TransformerTrajectoryPredictor(nn.Module):
    def __init__(
        self,
        input_len=30,
        pred_len=60,
        hidden_size=128,
        num_layers=3,
        num_heads=4,
        dropout=0.2,
    ):
        super().__init__()
        self.input_len = input_len
        self.pred_len = pred_len

        self.input_proj = nn.Linear(2, hidden_size)

        self.pos_encoding = self._build_positional_encoding(input_len, hidden_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 2,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.decoder = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, pred_len * 2),
        )

    def _build_positional_encoding(self, length, dim):
        """Builds sinusoidal positional encoding matrix [length, dim]."""
        positions = torch.arange(length, dtype=torch.float).unsqueeze(1)
        dimensions = torch.arange(dim, dtype=torch.float).unsqueeze(0)
        angle_rates = 1 / torch.pow(10000, (2 * (dimensions // 2)) / dim)
        angle_rads = positions * angle_rates
        pos_encoding = torch.zeros(length, dim)
        pos_encoding[:, 0::2] = torch.sin(angle_rads[:, 0::2])
        pos_encoding[:, 1::2] = torch.cos(angle_rads[:, 1::2])
        return pos_encoding.unsqueeze(0)

    def forward(self, x):
        batch_size = x.size(0)

        x = self.input_proj(x)

        x = x + self.pos_encoding[:, : self.input_len, :].to(x.device)

        memory = self.encoder(x)

        context = memory.mean(dim=1)

        decoded = self.decoder(context)
        return decoded.view(batch_size, self.pred_len, 2)


class TransformerPredictor:
    """Lazy checkpoint adapter preserving the baseline state-dict architecture."""

    def __init__(
        self, model_path, device="auto", input_len=30, pred_len=60, model_hz=30.0
    ):
        from pathlib import Path
        from App.predictors.device import select_device

        self.path = Path(model_path)
        self.device = torch.device(select_device(device))
        self.input_len, self.pred_len = input_len, pred_len
        self.model = None
        self.model_hz = model_hz
        self.representation = "absolute"

    def _load(self):
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        try:
            checkpoint = torch.load(self.path, map_location="cpu", weights_only=True)
        except Exception:
            checkpoint = torch.load(self.path, map_location="cpu", weights_only=False)
        metadata = checkpoint.get("config") or {}
        input_len = metadata.get("input_len", metadata.get("L", self.input_len))
        pred_len = metadata.get("pred_len", metadata.get("H", self.pred_len))
        if input_len != self.input_len or pred_len != self.pred_len:
            raise ValueError("Checkpoint sequence lengths differ from configuration")
        if metadata.get("model_hz", 30.0) != self.model_hz:
            raise ValueError("Checkpoint sampling rate differs from configuration")
        if metadata.get("model") == "multiscale_v19" or "v19_kind" in metadata:
            from experiments.kaggle.models_v19 import MultiscaleForecast

            model = MultiscaleForecast(metadata)
            self.representation = "multiscale_v19"
        else:
            model = TransformerTrajectoryPredictor(self.input_len, self.pred_len)
            self.representation = metadata.get("representation", "absolute")
        model.load_state_dict(checkpoint["model_state_dict"])
        self.model = model.to(self.device).eval()

    def predict(self, input_traj, width, height):
        return self.predict_batch(np.asarray(input_traj)[None], width, height)[0]

    def predict_batch(self, histories, width, height):
        values = np.asarray(histories, dtype=np.float32)
        if (
            values.ndim != 3
            or values.shape[1:] != (self.input_len, 2)
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid normalized trajectory histories")
        if not len(values):
            return np.empty((0, self.pred_len, 2))
        if self.model is None:
            self._load()
        with torch.inference_mode():
            encoded = self._encode_histories(values)
            tensor = torch.as_tensor(encoded, device=self.device)
            output = self.model(tensor).cpu().numpy()
        if self.representation == "relative":
            output = output + values[:, -1:]
        elif self.representation == "velocity":
            output = output.cumsum(axis=1) + values[:, -1:]
        return output * np.asarray([width, height])

    def _encode_histories(self, values):
        if self.representation == "relative":
            encoded = values - values[:, -1:]
        elif self.representation == "velocity":
            encoded = np.diff(values, axis=1, prepend=values[:, :1])
        elif self.representation in ("absolute", "multiscale_v19"):
            encoded = values
        else:
            raise ValueError("Unknown checkpoint representation")

        return encoded
