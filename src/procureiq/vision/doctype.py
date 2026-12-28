"""Decide whether an image is a quotation, purchase order or invoice."""
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision.transforms import v2

from .image import load_image

CLASSES = ("quotation", "purchase_order", "invoice")
SIZE = (512, 384)  # height, width; large enough for headings to stay visible
TITLES = {"quotation": r"^quotation$", "purchase_order": r"^purchase\s*order$", "invoice": r"^(sales\s*|tax\s*)?invoice$"}


def type_from_text(lines) -> str | None:
    """Baseline without a model: look for the printed heading. None if it is missing or unclear."""
    found = {kind for kind, pattern in TITLES.items() for line in lines
             if re.match(pattern, line.text.strip(), re.IGNORECASE)}
    return found.pop() if len(found) == 1 else None


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """Greyscale in three channels, so the model cannot rely on a supplier's colours."""
    gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), SIZE[::-1], interpolation=cv2.INTER_AREA)
    return torch.from_numpy(gray).expand(3, -1, -1).clone()


NORMALISE = v2.Compose([v2.ToDtype(torch.float32, scale=True),
                        v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
AUGMENT = v2.Compose([v2.RandomAffine(degrees=3, translate=(0.03, 0.03), scale=(0.93, 1.05), fill=255),
                      v2.ColorJitter(brightness=0.15, contrast=0.2)])


def build_model(pretrained: bool = True) -> nn.Module:
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(CLASSES))
    return model


class DocumentClassifier:
    def __init__(self, model: nn.Module, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> "DocumentClassifier":
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(saved["classes"]) != CLASSES or tuple(saved["size"]) != SIZE:
            raise ValueError(f"{path} was trained with different settings. Train it again.")
        model = build_model(pretrained=False)
        model.load_state_dict(saved["weights"])
        return cls(model, device)

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"weights": self.model.state_dict(), "classes": list(CLASSES), "size": list(SIZE)}, path)

    @torch.inference_mode()
    def probabilities(self, tensors: torch.Tensor, batch: int = 32) -> torch.Tensor:
        self.model.eval()
        return torch.cat([self.model(NORMALISE(part.to(self.device))).softmax(1).cpu() for part in tensors.split(batch)])

    def predict(self, image: np.ndarray | Path | str) -> tuple[str, float]:
        """Return (document type, confidence)."""
        if not isinstance(image, np.ndarray):
            image = load_image(image)
        p = self.probabilities(to_tensor(image)[None])[0]
        return CLASSES[int(p.argmax())], float(p.max())


def load_tensors(documents) -> tuple[torch.Tensor, torch.Tensor]:
    documents = list(documents)
    images = torch.stack([to_tensor(load_image(d.image_path)) for d in documents])
    return images, torch.tensor([CLASSES.index(d.document_type) for d in documents])


def train(train_docs, validation_docs, epochs: int = 10, seed: int = 0, log=print) -> DocumentClassifier:
    """Fine-tune, keeping the epoch with the lowest validation loss."""
    torch.manual_seed(seed)
    x, y = load_tensors(train_docs)
    vx, vy = load_tensors(validation_docs)
    classifier = DocumentClassifier(build_model())
    model, device = classifier.model, classifier.device
    counts = torch.bincount(y, minlength=len(CLASSES)).float()
    loss_fn = nn.CrossEntropyLoss(weight=(len(y) / (len(CLASSES) * counts)).to(device))
    batch = 32
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 1e-3, total_steps=epochs * -(-len(y) // batch))
    best, best_weights = float("inf"), None
    for epoch in range(1, epochs + 1):
        model.train()
        for index in torch.randperm(len(y)).split(batch):
            images = torch.stack([AUGMENT(image) for image in x[index].to(device)])
            loss = loss_fn(model(NORMALISE(images)), y[index].to(device))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
        p = classifier.probabilities(vx)
        validation_loss = float(nn.functional.nll_loss(p.clamp_min(1e-9).log(), vy))
        log(f"epoch {epoch}: validation loss {validation_loss:.4f}, accuracy {(p.argmax(1) == vy).float().mean():.3f}")
        if validation_loss < best:
            best, best_weights = validation_loss, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_weights)
    model.eval()
    return classifier
