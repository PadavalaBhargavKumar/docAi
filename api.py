import os
import logging
import asyncio
from contextlib import asynccontextmanager
import torch
import langdetect
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

ml_models = {}

BASE_MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_PATH = "models/docchat_lora_adapter"
MOCK_MODE = os.environ.get("MOCK_MODE", "0") == "1"

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing API application...")
    
    if MOCK_MODE:
        logger.warning("Running in MOCK_MODE. ML models are mocked for testing.")
        from transformers import BatchEncoding
        class MockTokenizer:
            eos_token_id = 2
            def __call__(self, text, **kwargs):
                return BatchEncoding({"input_ids": torch.tensor([[0]*10])})
            def decode(self, tokens, **kwargs):
                # We return a generic response that works for both ask and predict
                return "Mock generated response | explanation: This is a mock"
                
        class MockModel:
            device = "cpu"
            def generate(self, **kwargs):
                return torch.tensor([[0]*20])
                
        ml_models["model"] = MockModel()
        ml_models["tokenizer"] = MockTokenizer()
        yield
        ml_models.clear()
        return

    if not os.path.exists(ADAPTER_PATH):
        logger.error(f"Adapter file missing: {ADAPTER_PATH}")
        raise RuntimeError(f"LoRA adapter not found at {ADAPTER_PATH}. Ensure training has completed.")
        
    try:
        logger.info(f"Loading tokenizer {BASE_MODEL_ID}...")
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
        
        device_map = "auto" if torch.cuda.is_available() else "cpu"
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        
        logger.info(f"Loading base model {BASE_MODEL_ID} (Device: {device_map})...")
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            device_map=device_map,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True
        )
        
        logger.info(f"Loading LoRA adapter from {ADAPTER_PATH}...")
        model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
        
        logger.info("Merging LoRA adapter with base model for inference optimization...")
        model = model.merge_and_unload()
        
        logger.info("Setting model to evaluation mode...")
        model.eval()
        
        ml_models["model"] = model
        ml_models["tokenizer"] = tokenizer
        logger.info("Model loaded and merged successfully. Ready for inference!")
        
    except Exception as e:
        logger.error(f"Failed to load the model: {e}")
        raise RuntimeError(f"Model failed to load: {e}")
        
    yield
    ml_models.clear()
    logger.info("Application shutdown, ML models unloaded.")

app = FastAPI(lifespan=lifespan, title="DocChat AI", description="FastAPI for LoRA Fine-Tuned LLM")

class AskRequest(BaseModel):
    document: str = Field(..., min_length=1, description="The reference document.")
    question: str = Field(..., min_length=1, description="Question based on the document.")

class AskResponse(BaseModel):
    answer: str

class PredictRequest(BaseModel):
    comment: str = Field(..., description="The user comment to classify.")

class PredictResponse(BaseModel):
    label: str
    confidence: float
    explanation: str

class BatchPredictRequest(BaseModel):
    comments: list[str] = Field(..., description="List of user comments to classify.")

class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]

def is_related(text: str, context: str) -> bool:
    """Heuristic to check if text is related to context."""
    text_words = set(text.lower().replace(".", "").replace(",", "").split())
    context_words = set(context.lower().replace(".", "").replace(",", "").split())
    
    # Simple stop words
    stop_words = {"the", "is", "at", "which", "on", "in", "a", "an", "and", "it", "to", "of", "for", "with", "as", "by", "was"}
    text_content_words = text_words - stop_words
    
    if len(text_content_words) == 0:
        return True # Too short to judge or all stop words
        
    intersection = text_content_words.intersection(context_words)
    
    # If the answer is moderately long but has zero meaningful overlap with doc, it's likely a hallucination
    if len(text_content_words) >= 3 and not intersection:
        return False
    return True

def generate_text(prompt: str, max_tokens: int = 100, temperature: float = 0.0) -> str:
    if "model" not in ml_models or "tokenizer" not in ml_models:
        raise HTTPException(status_code=503, detail="Model is currently unavailable.")
        
    model = ml_models["model"]
    tokenizer = ml_models["tokenizer"]
    
    device = model.device
    
    # Tokenize and safely truncate to avoid overflowing the model's context window
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512 - max_tokens).to(device)
    
    try:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=(temperature > 0)
            )
            
        input_length = inputs.input_ids.shape[1]
        generated_tokens = outputs[0][input_length:]
        response_text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        return response_text
    except Exception as e:
        logger.error(f"Inference error during generation: {e}")
        raise HTTPException(status_code=500, detail="Error generating response from model.")

@app.post("/ask", response_model=AskResponse)
async def ask_endpoint(request: AskRequest):
    logger.info("Received POST /ask request.")
    doc = request.document.strip()
    question = request.question.strip()
    
    if not doc:
        logger.warning("Empty document provided in /ask")
        raise HTTPException(status_code=400, detail="Document cannot be empty.")
        
    # Truncate extremely long documents gracefully
    if len(doc) > 2000:
        doc = doc[:2000] + "..."
        
    prompt = (
        f"### Task: Document QA\n\n"
        f"Instruction: Answer ONLY using the provided document. If the answer is not found in the document, respond exactly with: 'Not mentioned in the document.'\n\n"
        f"Document: {doc}\n"
        f"Question: {question}\n"
        f"Answer:"
    )
    
    try:
        raw_answer = generate_text(prompt, max_tokens=100, temperature=0.0)
        
        # Robust post-processing: 
        # 1. Check if model explicitly admits it doesn't know
        # 2. Check if the answer is empty
        # 3. Check for typical hallucination phrases
        # 4. Check for relatedness to document content
        lower_ans = raw_answer.lower()
        hallucination_phrases = ["not mentioned", "i do not know", "i'm sorry", "i don't know", "cannot answer", "no information"]
        
        is_unknown = not raw_answer or any(phrase in lower_ans for phrase in hallucination_phrases)
        is_unrelated = not is_related(raw_answer, doc)
        
        if is_unknown or is_unrelated:
            answer = "Not mentioned in the document"
        else:
            answer = raw_answer
            
        logger.info("/ask generated answer successfully.")
        return AskResponse(answer=answer)
    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"Error in /ask endpoint: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

def process_predict(comment: str) -> PredictResponse:
    comment = comment.strip()
    
    # Edge case: Empty comment
    if not comment:
        logger.info("Empty comment provided. Returning safe classification.")
        return PredictResponse(
            label="safe",
            confidence=1.0,
            explanation="No text to analyse"
        )
        
    # Edge case: Non-English comment
    try:
        lang = langdetect.detect(comment)
        if lang != 'en':
            logger.info("Non-English comment provided. Returning unknown classification.")
            return PredictResponse(
                label="unknown",
                confidence=1.0,
                explanation="Unsupported language"
            )
    except langdetect.lang_detect_exception.LangDetectException:
        logger.info("Langdetect failed (likely emojis/symbols). Returning unknown classification.")
        return PredictResponse(
            label="unknown",
            confidence=1.0,
            explanation="Unsupported language"
        )
        
    # Truncate extremely long comments safely
    if len(comment) > 1000:
        comment = comment[:1000] + "..."
        
    prompt = f"### Task: Toxic Detection\n\nComment: {comment}\nOutput:"
    
    try:
        raw_output = generate_text(prompt, max_tokens=50, temperature=0.0)
        
        label = "unknown"
        explanation = "Could not parse explanation."
        confidence = 0.85
        
        # Priority order from most to least severe
        LABEL_PRIORITY = ["threat", "identity_hate", "severe_toxic", "obscene", "insult", "toxic", "safe"]
        output_lower = raw_output.lower()
        for candidate in LABEL_PRIORITY:
            if candidate in output_lower:
                label = candidate
                break
                
        # Try to extract explanation after 'explanation:' keyword
        if "explanation:" in output_lower:
            explanation = raw_output[output_lower.index("explanation:") + len("explanation:"):].strip().capitalize()
        elif "|" in raw_output:
            explanation = raw_output.split("|", 1)[-1].strip().capitalize()
        else:
            explanation = raw_output.strip().capitalize() or "No explanation provided."
            
        return PredictResponse(
            label=label,
            confidence=confidence,
            explanation=explanation
        )
    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"Error in prediction generation: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(request: PredictRequest):
    logger.info("Received POST /predict request.")
    response = process_predict(request.comment)
    logger.info(f"/predict generated label '{response.label}' successfully.")
    return response

@app.post("/batch_predict", response_model=BatchPredictResponse)
async def batch_predict_endpoint(request: BatchPredictRequest):
    logger.info(f"Received POST /batch_predict request for {len(request.comments)} comments.")
    results = []
    for comment in request.comments:
        results.append(process_predict(comment))
    logger.info(f"/batch_predict processed {len(results)} comments successfully.")
    return BatchPredictResponse(results=results)

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": "model" in ml_models}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run a quick test of the loading logic.")
    args = parser.parse_args()
    
    if args.test:
        logger.info("Running standalone validation test...")
        async def run_test():
            try:
                async with lifespan(app):
                    pass
            except Exception as e:
                logger.error(f"Test validation error: {e}")
        
        asyncio.run(run_test())
