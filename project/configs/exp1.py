from project.configs.base_config import ExperimentConfig, ModelConfig, TrainingConfig

DinoAndDCAE = ExperimentConfig(
    model=ModelConfig(use_dino_features=True, use_dcae=True),
    training=TrainingConfig())