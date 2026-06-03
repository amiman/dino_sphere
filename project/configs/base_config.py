from dataclasses import dataclass

from project.dino_autoencoder.dc_ae.dc_ae import DecoderConfig, EncoderConfig


@dataclass
class ModelConfig:
    embed_dim: int = 384
    output_channels: int = 3
    use_dino_features: bool = False
    use_dcae: bool = True

    encoder_cfg: EncoderConfig = None
    decoder_cfg: DecoderConfig = None

    def __post_init__(self):
        if self.encoder_cfg is None:
            self.encoder_cfg = EncoderConfig(in_channels=3, latent_channels=128, width_list=(128, 256, 256, 256, 256), depth_list=(2, 2, 2, 2, 2))
        if self.decoder_cfg is None:
            self.decoder_cfg = DecoderConfig(in_channels=3, latent_channels=128, width_list=(128, 256, 256, 256, 256), depth_list=(2, 2, 2, 2, 2))

@dataclass
class TrainingConfig:
    lr: float = 1e-4
    epochs: int = 100
    batch_size: int = 16
    

@dataclass
class ExperimentConfig:
    model: ModelConfig
    training: TrainingConfig
