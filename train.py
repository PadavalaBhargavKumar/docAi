import os
import json
import logging
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, PeftModel
from datasets import Dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

def setup_model_and_tokenizer(model_id=MODEL_ID):
    logger.info(f"Initializing model: {model_id}")
    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    logger.info(f"Loading model on CPU (float32 for stability)...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )
    logger.info(f"Model loaded successfully: {model_id}")
    
    logger.info("Applying LoRA adapters...")
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["q_proj", "v_proj"],  # TinyLlama attention layers
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model, tokenizer

def prepare_dataset(tokenizer, data_path="data/unified_instruction_dataset.jsonl", max_length=128):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Ensure data preparation scripts have been run.")
        
    logger.info(f"Loading dataset from {data_path}...")
    
    data_list = []
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data_list.append(json.loads(line))
                
    dataset = Dataset.from_list(data_list)
    
    def tokenize_function(examples):
        inputs = examples["text"]
        tokenized = tokenizer(
            inputs,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors=None,
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    logger.info(f"Tokenizing dataset (max_length={max_length})...")
    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=dataset.column_names)
    logger.info(f"Dataset ready: {len(tokenized_dataset)} samples, max_length={max_length}")
    
    return tokenized_dataset

def test_inference(model_id=MODEL_ID, adapter_path="models/docchat_lora_adapter"):
    logger.info("--- Validating Model Inference ---")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    logger.info(f"Reloading base model: {model_id}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )
    
    logger.info("Attaching LoRA adapter...")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    
    prompt = "### Task: Document QA\n\nDocument: The sun is very hot.\nQuestion: What is the sun?\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
    
    logger.info("Generating response...")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=20, pad_token_id=tokenizer.eos_token_id, do_sample=False)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    logger.info("Inference Output:")
    logger.info(response)
    logger.info("--- Inference Validation Complete ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup_only", action="store_true", help="Only run setup and validation, then exit.")
    args = parser.parse_args()
    
    try:
        model, tokenizer = setup_model_and_tokenizer()
        tokenized_dataset = prepare_dataset(tokenizer)
        
        if args.setup_only:
            logger.info("Setup successful. Exiting as requested via --setup_only.")
            exit(0)
            
        # Hardware Check
        if not torch.cuda.is_available():
            logger.warning("CUDA is not available. Training will fall back to CPU and may be significantly slower.")
            
        logger.info("Initializing Training Arguments...")
        
        checkpoint_dir = "models/checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        training_args = TrainingArguments(
            output_dir=checkpoint_dir,
            per_device_train_batch_size=1,       # CPU: smallest possible batch
            gradient_accumulation_steps=1,       # No accumulation needed on CPU
            auto_find_batch_size=False,
            num_train_epochs=1,                  # Single epoch for speed
            save_strategy="epoch",               # Save once at the end
            logging_steps=5,                     # Log frequently so you see progress
            learning_rate=2e-4,
            fp16=False,                          # fp16 not supported on CPU
            report_to="none"
        )
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_dataset,
        )
        
        logger.info("Starting training loop...")
        
        # Checkpoint resumption logic
        resume_from_checkpoint = False
        if os.path.exists(checkpoint_dir):
            checkpoints = [d for d in os.listdir(checkpoint_dir) if d.startswith("checkpoint")]
            if len(checkpoints) > 0:
                resume_from_checkpoint = True
                logger.info("Found existing checkpoints. Resuming from the latest checkpoint...")
            
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        
        logger.info("Training complete!")
        
        adapter_save_path = "models/docchat_lora_adapter"
        logger.info(f"Saving LoRA adapter to {adapter_save_path}...")
        trainer.save_model(adapter_save_path)
        
        logger.info("Model saved successfully.")
        
        # Release memory before inference validation
        del trainer
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        # Test inference
        test_inference(adapter_path=adapter_save_path)
        
    except Exception as e:
        logger.error(f"Error during training pipeline: {e}")
        exit(1)
