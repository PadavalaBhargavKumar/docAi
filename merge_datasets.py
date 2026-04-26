import pandas as pd
from datasets import load_from_disk
import random
import logging
import json
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def merge_datasets():
    # Load Toxic Dataset
    try:
        toxic_ds = load_from_disk('data/toxic_instruction_dataset')
        toxic_df = toxic_ds.to_pandas()
    except Exception as e:
        logger.error(f"Failed to load toxic dataset: {e}")
        return
        
    # Load QA Dataset
    try:
        qa_ds = load_from_disk('data/doc_qa_hf_dataset')
        qa_df = qa_ds.to_pandas()
    except Exception as e:
        logger.error(f"Failed to load QA dataset: {e}")
        return

    skipped = 0

    # Process QA
    qa_instructions = []
    for _, row in qa_df.iterrows():
        doc = str(row.get('doc', '')).strip()
        q = str(row.get('q', '')).strip()
        a = str(row.get('a', '')).strip()
        
        if not doc or not q or not a or doc == 'None' or q == 'None' or a == 'None':
            skipped += 1
            continue
            
        instruction = f"### Task: Document QA\n\nDocument: {doc}\nQuestion: {q}\nAnswer: {a}"
        qa_instructions.append({"text": instruction, "task": "Document QA"})
        
    # Process Toxic
    toxic_instructions = []
    for _, row in toxic_df.iterrows():
        inst = str(row.get('instruction', '')).strip()
        if not inst or inst == 'None':
            skipped += 1
            continue
        toxic_instructions.append({"text": inst, "task": "Toxic Detection"})

    # Deduplicate entries based on text
    qa_unique = {item['text']: item for item in qa_instructions}.values()
    toxic_unique = {item['text']: item for item in toxic_instructions}.values()
    
    qa_list = list(qa_unique)
    toxic_list = list(toxic_unique)
    
    duplicates_removed = (len(qa_instructions) - len(qa_list)) + (len(toxic_instructions) - len(toxic_list))

    # Balance datasets
    min_size = min(len(qa_list), len(toxic_list))
    
    if min_size < 50:
        logger.warning(f"Dataset size is very small: {min_size} per task (<50)! This may impact fine-tuning quality.")
        
    random.seed(42)
    qa_sampled = random.sample(qa_list, min_size)
    toxic_sampled = random.sample(toxic_list, min_size)
    
    final_data = qa_sampled + toxic_sampled
    
    # Shuffle
    random.shuffle(final_data)
    
    os.makedirs('data', exist_ok=True)
    with open('data/unified_instruction_dataset.jsonl', 'w', encoding='utf-8') as f:
        for item in final_data:
            # We only save the final formatted string
            f.write(json.dumps({"text": item["text"]}) + "\n")
            
    # Logging
    log_msg = (
        f"--- Dataset Merge Summary ---\n"
        f"Total unified dataset size: {len(final_data)}\n"
        f"Distribution:\n"
        f"  Document QA: {len(qa_sampled)}\n"
        f"  Toxic Detection: {len(toxic_sampled)}\n"
        f"Skipped/incomplete entries: {skipped}\n"
        f"Duplicate entries removed: {duplicates_removed}\n"
    )
    logger.info(log_msg)
    
    with open('data/merge_log.txt', 'w', encoding='utf-8') as f:
        f.write(log_msg)

if __name__ == '__main__':
    merge_datasets()
