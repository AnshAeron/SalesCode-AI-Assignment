import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from src.config import DEVICE, MODEL_DIR
from src.model import build_model


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
def load_model():

    model = build_model()

    weights_path = MODEL_DIR / "best_model.pth"

    model.load_state_dict(
        torch.load(
            weights_path,
            map_location=DEVICE
        )
    )

    model.eval()

    return model
def predict(image_path):

    model = load_model()

    image = Image.open(image_path).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        logits = model(image)

        probabilities = F.softmax(logits, dim=1)

        screen_probability = probabilities[0, 1].item()

    print(f"{screen_probability:.4f}")
if __name__ == "__main__":

    if len(sys.argv) != 2:
        sys.exit(1)

    image_path = Path(sys.argv[1])

    if not image_path.exists():
        sys.exit(1)

    predict(image_path)