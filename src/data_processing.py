import re
import pandas as pd
from datasets import load_dataset
from src.config import config
from typing import Tuple

class DataProcessor:
    def __init__(self):
        self.config = config
        
    def load_raw_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Loads dataset from HuggingFace and converts to Pandas DataFrame."""
        print(f"Loading {self.config.dataset_name} dataset...")
        dataset = load_dataset(self.config.dataset_name)
        train_df = pd.DataFrame(dataset['train'])
        test_df = pd.DataFrame(dataset['test'])
        return train_df, test_df
        
    def clean_text(self, text: str) -> str:
        """Token-aware preprocessing: lowercasing, space normalization, special char removal."""
        text = str(text).lower()
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        # Remove special characters but keep punctuation that might be useful for sentiment/context
        text = re.sub(r'[^a-z0-9\s.,!?]', '', text)
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text
        
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Domain-specific feature engineering."""
        # Calculate word counts
        df['word_count'] = df[self.config.text_column].apply(lambda x: len(str(x).split()))
        # Calculate text length
        df['char_length'] = df[self.config.text_column].apply(lambda x: len(str(x)))
        return df
        
    def filter_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Quality filtering and deduplication."""
        initial_len = len(df)
        
        # Deduplication
        df = df.drop_duplicates(subset=[self.config.text_column])
        
        # Quality filtering based on word count
        df = df[df['word_count'] >= self.config.min_word_count]
        df = df[df['word_count'] <= self.config.max_word_count]
        
        # Remove NaN or empty texts
        df = df.dropna(subset=[self.config.text_column])
        df = df[df[self.config.text_column].str.strip() != '']
        
        final_len = len(df)
        print(f"Filtered {initial_len - final_len} samples. Remaining: {final_len}")
        return df

    def prepare_pipeline(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Executes the full data preparation pipeline."""
        train_df, test_df = self.load_raw_data()
        
        print("Processing training data...")
        train_df[self.config.text_column] = train_df[self.config.text_column].apply(self.clean_text)
        train_df = self.engineer_features(train_df)
        train_df = self.filter_data(train_df)
        
        print("Processing testing data...")
        test_df[self.config.text_column] = test_df[self.config.text_column].apply(self.clean_text)
        test_df = self.engineer_features(test_df)
        test_df = self.filter_data(test_df)
        
        # Ensure we have a large enough dataset for benchmarking requirements
        print(f"Total modeling samples: {len(train_df) + len(test_df)}")
        return train_df, test_df

if __name__ == "__main__":
    processor = DataProcessor()
    train_df, test_df = processor.prepare_pipeline()
    print("Data processing complete. Ready for ML.")
