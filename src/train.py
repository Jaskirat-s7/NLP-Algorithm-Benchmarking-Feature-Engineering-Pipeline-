import argparse
import wandb
import torch
import time
from tqdm import tqdm
from transformers import AdamW, get_linear_schedule_with_warmup
from src.config import config
from src.data_processing import DataProcessor
from src.models.baseline_model import BaselineModel
from src.models.transformer_model import TransformerWrapper
from src.evaluate import calculate_classification_metrics, profile_compute_cost

def train_baseline(samples: int = None):
    """Trains and evaluates the TF-IDF + Logistic Regression baseline."""
    wandb.init(project=config.wandb_project, name="baseline-tfidf-lr", config={
        "model": "tfidf-lr",
        "dataset": config.dataset_name,
        "samples": samples
    })
    
    processor = DataProcessor()
    train_df, test_df = processor.prepare_pipeline()
    
    if samples:
        train_df = train_df.sample(min(samples, len(train_df)), random_state=42)
        test_df = test_df.sample(min(samples, len(test_df)), random_state=42)
        
    X_train, y_train = train_df[config.text_column].tolist(), train_df[config.label_column].tolist()
    X_test, y_test = test_df[config.text_column].tolist(), test_df[config.label_column].tolist()
    
    model = BaselineModel()
    
    # Profile training
    profile = profile_compute_cost(model.train, X_train, y_train)
    training_time = profile['execution_time_s']
    
    # Evaluate
    metrics = model.evaluate(X_test, y_test)
    
    print(f"\\n--- Baseline Results ---")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Inference Latency: {metrics['latency_ms_per_sample']:.4f} ms/sample")
    print(f"Training Time: {training_time:.2f} s")
    print(f"Memory Used (MB): {profile['memory_used_mb']:.2f}")
    
    wandb.log({
        "accuracy": metrics['accuracy'],
        "latency_ms_per_sample": metrics['latency_ms_per_sample'],
        "training_time_s": training_time,
        "memory_used_mb": profile['memory_used_mb']
    })
    wandb.finish()

def train_transformer(model_name: str, samples: int = None):
    """Trains and evaluates a HuggingFace Transformer model."""
    run_name = f"{model_name.split('/')[-1]}-run"
    wandb.init(project=config.wandb_project, name=run_name, config={
        "model": model_name,
        "learning_rate": config.learning_rate,
        "batch_size": config.batch_size,
        "epochs": config.epochs,
        "dataset": config.dataset_name,
        "samples": samples
    })
    
    processor = DataProcessor()
    train_df, test_df = processor.prepare_pipeline()
    
    if samples:
        train_df = train_df.sample(min(samples, len(train_df)), random_state=42)
        test_df = test_df.sample(min(samples, len(test_df)), random_state=42)
        
    num_labels = len(train_df[config.label_column].unique())
    wrapper = TransformerWrapper(model_name, num_labels=num_labels)
    
    train_loader = wrapper.prepare_dataloader(
        train_df[config.text_column].tolist(), 
        train_df[config.label_column].tolist(), 
        config.batch_size
    )
    
    test_loader = wrapper.prepare_dataloader(
        test_df[config.text_column].tolist(), 
        test_df[config.label_column].tolist(), 
        config.batch_size,
        shuffle=False
    )
    
    optimizer = AdamW(wrapper.model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    total_steps = len(train_loader) * config.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    
    print(f"\\nStarting training for {model_name}...")
    start_train_time = time.time()
    
    wrapper.model.train()
    for epoch in range(config.epochs):
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.epochs}")
        
        for batch in progress_bar:
            batch = {k: v.to(wrapper.device) for k, v in batch.items()}
            
            optimizer.zero_grad()
            outputs = wrapper.model(**batch)
            loss = outputs.loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper.model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
            
            wandb.log({"train_loss": loss.item()})
            
    training_time = time.time() - start_train_time
    
    # Evaluation
    print("\\nEvaluating model...")
    wrapper.model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            labels = batch['labels'].numpy()
            batch = {k: v.to(wrapper.device) for k, v in batch.items() if k != 'labels'}
            outputs = wrapper.model(**batch)
            
            logits = outputs.logits.detach().cpu().numpy()
            preds = np.argmax(logits, axis=1)
            
            all_preds.extend(preds)
            all_labels.extend(labels)
            
    metrics = calculate_classification_metrics(all_labels, all_preds)
    latency_per_sample = wrapper.measure_inference_latency(test_loader)
    param_count = wrapper.get_parameter_count()
    
    print(f"\\n--- {model_name} Results ---")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 Score: {metrics['f1']:.4f}")
    print(f"Inference Latency: {latency_per_sample:.4f} ms/sample")
    print(f"Training Time: {training_time:.2f} s")
    print(f"Parameter Count: {param_count:,}")
    
    wandb.log({
        "accuracy": metrics['accuracy'],
        "f1": metrics['f1'],
        "latency_ms_per_sample": latency_per_sample,
        "training_time_s": training_time,
        "parameter_count": param_count
    })
    
    wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NLP Benchmarking Pipeline")
    parser.add_argument("--model", type=str, required=True, choices=["baseline", "bert", "distilbert", "roberta"], 
                        help="Model to train and benchmark")
    parser.add_argument("--samples", type=int, default=None, 
                        help="Number of samples to use (for quick testing)")
    
    args = parser.parse_args()
    
    model_mapping = {
        "bert": "bert-base-uncased",
        "distilbert": "distilbert-base-uncased",
        "roberta": "roberta-base"
    }
    
    if args.model == "baseline":
        train_baseline(samples=args.samples)
    else:
        train_transformer(model_mapping[args.model], samples=args.samples)
