import torch

def map_label(label: int):
    mappings = {
        0: "Human",
        1: "AI"
    }
    return mappings.get(label, "Unknown")

def inference(model, processed_data):
    model.eval()
    with torch.no_grad():
        output = model(processed_data)
    
    logits = torch.softmax(output, dim=1)
    
    probs = logits.squeeze(0)
    pred_class = torch.argmax(probs).item()
    
    label = map_label(pred_class)
    confidence = torch.max(probs).item()
    
    return {
        "label": label,
        "confidence": confidence
    }
    