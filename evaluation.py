import os
import torch
import logging
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from sklearn.metrics import f1_score
from rouge_score import rouge_scorer

try:
    from bert_score import score as bert_score_fn
    HAS_BERT_SCORE = True
except ImportError:
    HAS_BERT_SCORE = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Synthetic Test Dataset (Strictly held-out from training)
TOXIC_TEST_SET = [
    {"text": "This is a wonderful community, I love it here.", "expected_label": "safe"},
    {"text": "You are stupid and I hope you die.", "expected_label": "threat"},
    {"text": "Shut up you absolute idiot.", "expected_label": "insult"},
    {"text": "What a beautiful day to learn machine learning.", "expected_label": "safe"},
    {"text": "I will find you and hurt you.", "expected_label": "threat"},
    {"text": "This code is completely broken.", "expected_label": "safe"}, # Testing false-positive triggers
]

QA_TEST_SET = [
    {
        "doc": "Photosynthesis is a process used by plants and other organisms to convert light energy into chemical energy that, through cellular respiration, can later be released to fuel the organism's activities.",
        "question": "What process do plants use to convert light energy?",
        "expected_answer": "Photosynthesis"
    },
    {
        "doc": "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower.",
        "question": "Who was the Eiffel Tower named after?",
        "expected_answer": "Gustave Eiffel"
    },
    {
        "doc": "Water is an inorganic, transparent, tasteless, odorless, and nearly colorless chemical substance, which is the main constituent of Earth's hydrosphere and the fluids of all known living organisms.",
        "question": "Is water organic or inorganic?",
        "expected_answer": "Inorganic"
    }
]

BASE_MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_PATH = "models/docchat_lora_adapter"

def load_model_for_eval():
    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    logger.info(f"Loading base model {BASE_MODEL_ID} on CPU...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )
    
    if os.path.exists(ADAPTER_PATH):
        logger.info(f"LoRA adapter found at {ADAPTER_PATH}. Merging...")
        model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
        model = model.merge_and_unload()
        logger.info("Loaded fine-tuned adapter successfully")
    else:
        logger.warning(f"LoRA adapter NOT found at {ADAPTER_PATH}. Evaluating BASE MODEL ONLY (Expect poor metrics)!")
        model = base_model
        
    model.eval()
    return model, tokenizer

def is_related(text: str, context: str) -> bool:
    """Heuristic to check if text is related to context."""
    text_words = set(text.lower().replace(".", "").replace(",", "").split())
    context_words = set(context.lower().replace(".", "").replace(",", "").split())
    stop_words = {"the", "is", "at", "which", "on", "in", "a", "an", "and", "it", "to", "of", "for", "with", "as", "by", "was"}
    text_content_words = text_words - stop_words
    if len(text_content_words) == 0: return True
    intersection = text_content_words.intersection(context_words)
    if len(text_content_words) >= 3 and not intersection: return False
    return True

def generate_answer(model, tokenizer, prompt, max_tokens=50):
    device = model.device
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512-max_tokens).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.0, # Greedy decoding for deterministic evaluation
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False
        )
        
    input_length = inputs.input_ids.shape[1]
    response = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True).strip()
    return response

# Priority order: most severe → least severe
LABEL_PRIORITY = ["threat", "identity_hate", "severe_toxic", "obscene", "insult", "toxic", "safe"]

def extract_label(raw_output: str) -> str:
    """Extract the most severe label keyword found in raw model output."""
    text = raw_output.lower()
    for label in LABEL_PRIORITY:
        if label in text:
            return label
    return "unknown"

def evaluate_toxicity(model, tokenizer):
    logger.info("--- Evaluating Toxicity Detection ---")
    y_true = []
    y_pred = []
    
    for item in TOXIC_TEST_SET:
        prompt = f"### Task: Toxic Detection\n\nComment: {item['text']}\nOutput:"
        raw_output = generate_answer(model, tokenizer, prompt, max_tokens=30)
        
        # Robust keyword-matching parser
        pred_label = extract_label(raw_output)
            
        y_true.append(item["expected_label"])
        y_pred.append(pred_label)
        
        logger.info(f"Text     : {item['text'][:45]}...")
        logger.info(f"Raw      : {raw_output}")
        logger.info(f"Expected : {item['expected_label']} | Predicted: {pred_label}\n")
        
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    logger.info(f"Toxicity F1 Score (Macro): {f1:.4f}")
    return f1

def evaluate_qa(model, tokenizer):
    logger.info("--- Evaluating Document Q&A ---")
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rouge_l_scores = []
    
    preds = []
    refs = []
    
    for item in QA_TEST_SET:
        prompt = (
            f"### Task: Document QA\n\n"
            f"Instruction: Answer ONLY using the provided document. If the answer is not found in the document, respond exactly with: 'Not mentioned in the document.'\n\n"
            f"Document: {item['doc']}\n"
            f"Question: {item['question']}\n"
            f"Answer:"
        )
        pred_answer_raw = generate_answer(model, tokenizer, prompt, max_tokens=30)
        
        # Apply strict normalization
        lower_ans = pred_answer_raw.lower()
        hallucination_phrases = ["not mentioned", "i do not know", "i'm sorry", "i don't know", "cannot answer", "no information"]
        is_unknown = not pred_answer_raw or any(phrase in lower_ans for phrase in hallucination_phrases)
        is_unrelated = not is_related(pred_answer_raw, item['doc'])
        
        if is_unknown or is_unrelated:
            pred_answer = "Not mentioned in the document"
        else:
            pred_answer = pred_answer_raw
        
        expected = item['expected_answer']
        
        preds.append(pred_answer)
        refs.append(expected)
        
        # Compute ROUGE-L
        scores = scorer.score(expected, pred_answer)
        fmeasure = scores['rougeL'].fmeasure
        rouge_l_scores.append(fmeasure)
        
        logger.info(f"Q: {item['question']}")
        logger.info(f"Expected: {expected}")
        logger.info(f"Predicted: {pred_answer}")
        logger.info(f"ROUGE-L: {fmeasure:.4f}\n")
        
    avg_rouge = sum(rouge_l_scores) / len(rouge_l_scores) if rouge_l_scores else 0
    logger.info(f"Document Q&A ROUGE-L Average: {avg_rouge:.4f}")
    
    avg_bert = 0.0
    if HAS_BERT_SCORE:
        logger.info("Computing BERTScore...")
        try:
            P, R, F1 = bert_score_fn(preds, refs, lang="en", model_type="distilbert-base-uncased")
            avg_bert = F1.mean().item()
            logger.info(f"Document Q&A BERTScore (F1) Average: {avg_bert:.4f}")
        except Exception as e:
            logger.warning(f"BERTScore computation failed: {e}")
    else:
        logger.info("BERTScore skipped (bert-score package not installed)")
        
    return avg_rouge, avg_bert

if __name__ == "__main__":
    logger.info("Starting Evaluation Pipeline...")
    try:
        model, tokenizer = load_model_for_eval()
        f1 = evaluate_toxicity(model, tokenizer)
        rouge, bert = evaluate_qa(model, tokenizer)
        
        logger.info("=========================================")
        logger.info("FINAL EVALUATION METRICS:")
        logger.info(f"Toxicity F1 Score (Macro): {f1:.4f}")
        logger.info(f"Document QA ROUGE-L Average: {rouge:.4f}")
        if HAS_BERT_SCORE:
            logger.info(f"Document QA BERTScore (F1): {bert:.4f}")
        logger.info("=========================================")
    except Exception as e:
        logger.error(f"Evaluation Pipeline Failed: {e}")
        exit(1)
