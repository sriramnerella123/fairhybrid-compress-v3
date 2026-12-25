import sys
import torch
from PIL import Image
from torchvision import transforms

MODEL_PATH = "artifacts/B7a_e2_s123_confirm.pt"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

def predict(image_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.eval()

    img = Image.open(image_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logit = model(x).view(-1).item()
        prob_ge30 = torch.sigmoid(torch.tensor(logit)).item()

    label = "Age >= 30" if prob_ge30 >= 0.5 else "Age < 30"
    print(f"Image: {image_path}")
    print(f"Prediction: {label} (P(age >= 30) = {prob_ge30:.3f}, logit = {logit:.3f})")

if __name__ == "__main__":
    predict(sys.argv[1])