import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Any
import time

class TextDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 256):
        self.encodings = tokenizer(texts, truncation=True, padding=True, max_length=max_length)
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

class TransformerWrapper:
    def __init__(self, model_name: str, num_labels: int = 4):
        print(f"Initializing {model_name}...")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        self.model_name = model_name
        
        # Auto classes map strings like 'bert-base-uncased' 'distilbert-base-uncased' 'roberta-base'
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=num_labels
        ).to(self.device)
        
    def prepare_dataloader(self, texts: List[str], labels: List[int], batch_size: int, shuffle: bool = True) -> DataLoader:
        dataset = TextDataset(texts, labels, self.tokenizer)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
        
    def measure_inference_latency(self, test_loader: DataLoader, num_batches: int = 10) -> float:
        """Measures the latency in milliseconds per sample."""
        self.model.eval()
        latencies = []
        
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                if i >= num_batches: break
                
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                # Warmup
                if i == 0:
                    for _ in range(5):
                        _ = self.model(input_ids, attention_mask=attention_mask)
                
                # Setup sync if cuda
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                start_time = time.time()
                _ = self.model(input_ids, attention_mask=attention_mask)
                
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                    
                end_time = time.time()
                
                # batch_size items processed in (end - start)
                batch_latency_ms = (end_time - start_time) * 1000
                latency_per_sample = batch_latency_ms / input_ids.size(0)
                latencies.append(latency_per_sample)
                
        # Return average latency per sample
        return sum(latencies) / len(latencies) if latencies else 0.0

    def get_parameter_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
