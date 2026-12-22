import torch
import torchvision.transforms as transforms
from torch.nn.functional import softmax
from PIL import Image
from main import TrashClassifierCNN

def load_model():
    model_loc = TrashClassifierCNN()
    model_loc.load_state_dict(torch.load("Trash_CNN.pth", map_location=torch.device("cuda" if torch.cuda.is_available() else "cpu")))
    model_loc.eval()
    return model_loc
classes = [ 'стекло', 'металл', 'бумага', 'пластик']
img_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
    #,transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
])

model = load_model()

def load_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image_tensor = img_transforms(image).unsqueeze(0)
    return image_tensor

def predict_image(img_path, model_def):
    with torch.no_grad():
        outputs = model_def(load_image(img_path))
        predicted_index = torch.argmax(outputs).item()
    return f"{classes[int(predicted_index)]}"

if __name__ == "__main__":
    print(predict_image("carton.png", model))