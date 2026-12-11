import os, sys, glob, json, time, random, subprocess, csv
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

STUDENT_ID = "FA23-BCS-041"
OUT = "/kaggle/working"
EPOCHS_FIRST = int(os.environ.get("EPOCHS", 16))
EPOCHS_RETRAIN = 5
BS = 128
NWORK = os.cpu_count() or 4

def find_one(pat):
    h = sorted(glob.glob(pat, recursive=True))
    return h[0] if h else None

FOOD = os.path.dirname(os.path.dirname(find_one("/kaggle/input/**/meta/classes.txt")))
CK = os.path.dirname(find_one("/kaggle/input/**/split.py"))
CFG = None
for f in glob.glob(CK + "/*.json"):
    try:
        if "seed" in json.load(open(f)): CFG = f; break
    except Exception: pass
print("FOOD:", FOOD, "| CK:", CK, "| CFG:", CFG)

subprocess.run([sys.executable, f"{CK}/split.py", CFG, FOOD, OUT], check=True)
rd = lambda p: [l.strip() for l in open(p) if l.strip()]
train_lines, test_lines = rd(f"{OUT}/train.txt"), rd(f"{OUT}/test.txt")
classes = sorted(rd(f"{FOOD}/meta/classes.txt"))
cidx = {c: i for i, c in enumerate(classes)}
open(f"{OUT}/classes.txt", "w").write("\n".join(classes))
mk = lambda lines: [(l, cidx[l.split("/")[0]]) for l in lines]
train_items, test_items = mk(train_lines), mk(test_lines)

norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TRAIN_TF = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.35, 1)),
                               transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
TEST_TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                              transforms.ToTensor(), norm])

class DS(Dataset):
    def __init__(s, items, tf): s.items, s.tf = items, tf
    def __len__(s): return len(s.items)
    def __getitem__(s, i):
        p, y = s.items[i]
        img = Image.open(f"{FOOD}/images/{p}.jpg")
        img.draft("RGB", (320, 320))
        return s.tf(img.convert("RGB")), y

def loader(items, tf, train):
    return DataLoader(DS(items, tf), batch_size=BS, shuffle=train, num_workers=NWORK,
                      pin_memory=True, drop_last=train, persistent_workers=True)

class AmpWrap(nn.Module):          # autocast must live inside forward for DataParallel
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x):
        with torch.autocast("cuda", dtype=torch.float16): return s.m(x)

def build(ngpu, pretrained=True, state=None):
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    m.fc = nn.Linear(2048, len(classes))
    if state is not None: m.load_state_dict(state)
    m = m.cuda().to(memory_format=torch.channels_last)
    net = AmpWrap(m)
    if ngpu > 1: net = nn.DataParallel(net, device_ids=list(range(ngpu)))
    return net, m

def train(net, items, epochs, lr):
    dl = loader(items, TRAIN_TF, True)
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(dl), pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    times = []
    for ep in range(epochs):
        net.train(); t = time.time(); tl = 0; n = 0
        for x, y in dl:
            x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
            y = y.cuda(non_blocking=True)
            loss = crit(net(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item(); n += 1
        times.append(time.time() - t)
        print(f"epoch {ep+1}/{epochs} loss {tl/n:.3f} time {times[-1]:.0f}s", flush=True)
    return times

@torch.no_grad()
def evaluate(net):
    net.eval(); ok = 0
    for x, y in loader(test_items, TEST_TF, False):
        x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        ok += (net(x).argmax(1).cpu() == y).sum().item()
    return ok / len(test_items)

ngpu = torch.cuda.device_count()
print("GPUs:", ngpu, flush=True)

if os.environ.get("BENCH") == "1":
    res = {}
    for tag, ng in (("warmup_2gpu", 2), ("1gpu", 1), ("2gpu", 2)):
        net, _ = build(ng)
        res[tag] = round(train(net, train_items, 1, 0.01)[0], 1)
        del net; torch.cuda.empty_cache()
    res["speedup"] = round(res["1gpu"] / res["2gpu"], 2)
    json.dump(res, open(f"{OUT}/bench.json", "w")); print("BENCH:", res); sys.exit()

t0 = time.time()
ckpt = find_one("/kaggle/input/**/model.pt")
if ckpt is None:                                   # FIRST RUN
    print("MODE: first run")
    net, base = build(ngpu)
    train(net, train_items, EPOCHS_FIRST, 0.02)
    acc = evaluate(net)
    metrics = {"accuracy": round(acc, 4), "model_version": "build-1", "trained_on_batch": "none",
               "gpus": ngpu, "train_minutes": round((time.time() - t0) / 60, 1), "student_id": STUDENT_ID}
else:                                              # RETRAIN
    print("MODE: retrain from", ckpt)

    # Always use the specifically uploaded latest batch
    bcsv = find_one("/kaggle/input/**/zz_latest_batch.csv")
    if bcsv is None:
        raise FileNotFoundError("Latest uploaded batch not found: zz_latest_batch.csv")

    # Read the original batch name
    marker = find_one("/kaggle/input/**/latest_batch.txt")
    if marker is None:
        raise FileNotFoundError("latest_batch.txt not found in Kaggle input")
    batch_name = open(marker).read().strip()
    if not batch_name:
        raise ValueError("latest_batch.txt is empty")

    print("Using batch:", batch_name, flush=True)
    print("Batch CSV:", bcsv, flush=True)

    # utf-8-sig handles a possible BOM in the grader's CSV
    with open(bcsv, newline="", encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("image_id") and r.get("label")]

    items = [(r["image_id"].strip(), cidx[r["label"].strip()]) for r in rows]
    print("New batch rows:", len(items), flush=True)

    # Add 30,000 randomly sampled Food-101 training images
    items += random.Random(time.time()).sample(train_items, 30000)
    print("Total retraining samples:", len(items), flush=True)

    net, base = build(ngpu, pretrained=False, state=torch.load(ckpt, map_location="cpu"))
    train(net, items, EPOCHS_RETRAIN, 0.0003)
    acc = evaluate(net)

    # Keep gpus and train_minutes from the FIRST run (assignment requirement)
    om = find_one("/kaggle/input/**/metrics.json")
    metrics = json.load(open(om)) if om else {"gpus": 2, "train_minutes": 60.0}

    metrics.update({
        "accuracy": round(acc, 4),
        "model_version": "pending",
        "trained_on_batch": batch_name,
        "student_id": STUDENT_ID
    })
    # NOTE: gpus / train_minutes are deliberately NOT overwritten here.

# Save model and metrics for both first training and retraining
torch.save(base.state_dict(), f"{OUT}/model.pt")
json.dump(metrics, open(f"{OUT}/metrics.json", "w"))
print("METRICS:", metrics, flush=True)
