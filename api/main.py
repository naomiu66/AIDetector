import os
import spacy
import torch
import json
from dotenv import load_dotenv
import logging
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from api.model.BiLSTM import BiLSTM
from api.services.tokenizer import Tokenizer
from api.services.inference import inference
from api.dto.modelRequest import ModelRequest
from api.dto.modelResponse import ModelResponse

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    
    load_dotenv()
    
    root_path = os.getcwd()
    env = os.getenv("ENVIRONMENT")
    repo = os.getenv("MODEL_REPO_NAME")
    spacy_model = os.getenv("SPACY_MODEL")

    nlp = spacy.load(spacy_model)

    if env == "DEV":
        base_path = os.path.join(root_path, "models")

        model_path = os.path.join(base_path, "model.pt")
        model_config_path = os.path.join(base_path, "model_config.json")
        config_path = os.path.join(base_path, "config.json")
        vocab_path = os.path.join(base_path, "vocab.json")
    else:
        from huggingface_hub import hf_hub_download
        
        model_path = hf_hub_download(repo_id=repo, filename="model.pt")
        model_config_path = hf_hub_download(repo_id=repo, filename="model_config.json")
        config_path = hf_hub_download(repo_id=repo, filename="config.json")
        vocab_path = hf_hub_download(repo_id=repo, filename="vocab.json")
        
    with open(model_config_path, "r", encoding="utf-8") as f:
        model_config = json.load(f)
        
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
        
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)   
         
    model = BiLSTM(
        model_config["vocab_size"],
        model_config["num_hidden"],
        model_config["num_layers"],
        model_config["num_classes"]
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    
    tokenizer = Tokenizer(
        config["max_len"],
        config["pad_value"],
        vocab,
        config["vocab_size"],
        nlp
    )
    
    app.state.model = model
    app.state.tokenizer = tokenizer
    
    yield

app = FastAPI (
    lifespan=lifespan,
    title="AI text detection service API",
    description="Service for classify AI or Human text",
    version="1.0.0"
)

@app.post("/predict", response_model=ModelResponse)
async def predict(req: ModelRequest):
    model = app.state.model 
    tokenizer = app.state.tokenizer
    
    logger.debug(req.text)
    
    try:
        processed_data = tokenizer.process(req.text)
        output = inference(model, processed_data)
    except Exception:
        logger.exception(msg="Model inference failed")
        raise HTTPException(status_code=500, detail="Model inference failed")
    
    return ModelResponse(label=output["label"], confidence=output["confidence"])