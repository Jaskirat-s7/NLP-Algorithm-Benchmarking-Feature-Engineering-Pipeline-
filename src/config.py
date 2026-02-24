import os
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class ProjectConfig:
    # Paths
    base_dir: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir: str = os.path.join(base_dir, "data")
    model_dir: str = os.path.join(base_dir, "saved_models")
    
    # Dataset config
    dataset_name: str = "ag_news"
    text_column: str = "text"
    label_column: str = "label"
    
    # Feature engineering config
    min_word_count: int = 5
    max_word_count: int = 512
    
    # Training config
    batch_size: int = 32
    learning_rate: float = 2e-5
    epochs: int = 3
    weight_decay: float = 0.01
    
    # Track experimentation
    wandb_project: str = "nlp-benchmarking-pipeline"
    
    def __post_init__(self):
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)

config = ProjectConfig()
