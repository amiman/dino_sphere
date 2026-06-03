from project.dino_autoencoder.dc_ae.dc_ae import (
        DCAE,
        DCAEConfig,
        DecoderConfig,
        EncoderConfig,
)
from project.dino_autoencoder.dino_extractor import DinoExtractor


def init_autoencoder(model_weights: str = None, device: str = 'cuda', embed_dim: int = 384):

        dino_extractor = DinoExtractor(device=device)
        encoder_cfg = EncoderConfig(in_channels=3, latent_channels=128, width_list=(128, 256, 256, 256, 256), depth_list=(2, 2, 2, 2, 2))
        decoder_cfg = DecoderConfig(in_channels=3, latent_channels=128, width_list=(128, 256, 256, 256, 256), depth_list=(2, 2, 2, 2, 2))
        dcae = DCAE(
            cfg=DCAEConfig(
                in_channels=3,
                latent_channels=embed_dim,
                encoder=encoder_cfg,
                decoder=decoder_cfg,
                pretrained_path=model_weights
            )
        )

        return dcae, dino_extractor
