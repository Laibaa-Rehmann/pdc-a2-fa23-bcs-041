import io, json, os
import torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
classes = [l.strip() for l in open(os.path.join(BASE, "classes.txt")) if l.strip()]
metrics = json.load(open(os.path.join(BASE, "metrics.json")))

model = models.resnet50(weights=None)
model.fc = nn.Linear(2048, len(classes))
model.load_state_dict(torch.load(os.path.join(BASE, "model.pt"), map_location="cpu"))
model.eval()

tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = FastAPI()

@app.get("/accuracy")
def accuracy():
    return metrics

@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await image.read()))
        img.draft("RGB", (320, 320))   # same as training/eval pipeline
        x = tf(img.convert("RGB")).unsqueeze(0)
    except Exception:
        raise HTTPException(status_code=400, detail="invalid image")
    with torch.no_grad():
        p = torch.softmax(model(x)[0], dim=0)
    i = int(p.argmax())
    return {"label": classes[i], "confidence": round(float(p[i]), 4)}
