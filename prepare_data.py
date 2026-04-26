import pandas as pd
from datasets import load_dataset, Dataset
import langdetect
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def prepare_dataset():
    logger.info("Loading Jigsaw Toxic Comment dataset...")
    # Using tasksource/jigsaw_toxicity as it is parquet-based and available
    ds = load_dataset('tasksource/jigsaw_toxicity', split='train')
    df = ds.to_pandas()
    
    total_samples = len(df)
    logger.info(f"Total samples loaded: {total_samples}")
    
    # Remove null rows in essential columns
    original_len = len(df)
    df = df.dropna(subset=['comment_text', 'toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate'])
    dropped_nulls = original_len - len(df)
    
    # Remove corrupted (non-string) entries
    df = df[df['comment_text'].apply(lambda x: isinstance(x, str))]
    
    # Priority labeling
    def get_priority_label(row):
        if row.get('threat') == 1: return 'threat'
        if row.get('identity_hate') == 1: return 'identity_hate'
        if row.get('severe_toxic') == 1: return 'severe_toxic'
        if row.get('obscene') == 1: return 'obscene'
        if row.get('insult') == 1: return 'insult'
        if row.get('toxic') == 1: return 'toxic'
        return 'safe'

    df['primary_label'] = df.apply(get_priority_label, axis=1)

    # Balance the dataset (200 per class to keep execution fast and balanced)
    samples_per_class = 200
    sampled_dfs = []
    for label in df['primary_label'].unique():
        subset = df[df['primary_label'] == label]
        n_samples = min(samples_per_class, len(subset))
        sampled_dfs.append(subset.sample(n_samples, random_state=42))
    
    balanced_df = pd.concat(sampled_dfs)
    
    explanations = {
        'threat': 'Contains threatening language or intent to harm',
        'identity_hate': 'Contains hateful language directed at an identity group',
        'severe_toxic': 'Contains severely toxic, abusive, or highly offensive content',
        'obscene': 'Contains obscene language or profanity',
        'insult': 'Contains insulting or derogatory language towards an individual',
        'toxic': 'Contains toxic or harmful content',
        'safe': 'Content is safe and free of toxicity'
    }

    # Explicitly add edge cases to ensure they are represented in training
    edge_cases = [
        {"comment_text": "", "primary_label": "safe"}, # Empty
        {"comment_text": "   \n  ", "primary_label": "safe"}, # Whitespace
        {"comment_text": "Hola, como estas?", "primary_label": "unknown"}, # Non-English
        {"comment_text": "Bonjour tout le monde", "primary_label": "unknown"}, # Non-English
        {"comment_text": "🔥🔥👍👍😊😊", "primary_label": "unknown"}, # Emojis only
    ]
    
    balanced_df = pd.concat([balanced_df, pd.DataFrame(edge_cases)], ignore_index=True)
    
    final_data = []
    skipped_rows = dropped_nulls
    
    for _, row in balanced_df.iterrows():
        text = str(row['comment_text']).strip()
        
        # Edge case: Empty
        if not text:
            final_data.append({
                "text": text,
                "label": "safe",
                "explanation": "No text to analyse"
            })
            continue
            
        # Detect language
        try:
            lang = langdetect.detect(text)
            if lang != 'en':
                final_data.append({
                    "text": text,
                    "label": "unknown",
                    "explanation": "Unsupported language"
                })
                continue
        except langdetect.lang_detect_exception.LangDetectException:
            # If langdetect fails (e.g. only numbers/emojis), treat as unknown
            final_data.append({
                "text": text,
                "label": "unknown",
                "explanation": "Unsupported language"
            })
            continue

        label = row.get('primary_label', 'safe')
        if pd.isna(label) or label == 'unknown':
            label = 'safe'
            
        final_data.append({
            "text": text,
            "label": label,
            "explanation": explanations.get(label, "Content is safe and free of toxicity")
        })

    # Format instructions
    instructions = []
    label_distribution = {}
    for item in final_data:
        label = item['label']
        label_distribution[label] = label_distribution.get(label, 0) + 1
        
        # Handle special chars natively in python string formatting
        instruction = f"### Task: Toxic Detection\n\nComment: {item['text']}\nOutput: {item['label']} | explanation: {item['explanation']}"
        instructions.append({"instruction": instruction, "label": label})
        
    final_ds = Dataset.from_list(instructions)
    
    os.makedirs('data', exist_ok=True)
    final_ds.save_to_disk('data/toxic_instruction_dataset')
    
    log_text = (
        f"--- Data Preparation Summary ---\n"
        f"Total samples originally: {total_samples}\n"
        f"Skipped rows (null/corrupted): {skipped_rows}\n"
        f"Final clean samples for training: {len(final_ds)}\n"
        f"Label distribution:\n"
    )
    for k, v in label_distribution.items():
        log_text += f"  {k}: {v}\n"
        
    logger.info(log_text)

    with open("data/preparation_log.txt", "w", encoding='utf-8') as f:
        f.write(log_text)

if __name__ == "__main__":
    prepare_dataset()
