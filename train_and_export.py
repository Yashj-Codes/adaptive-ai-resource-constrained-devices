import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from mobilenet_lite import MobileNetLite, adjust_model_size
from torch.quantization import prepare_qat, convert

# Dummy dataset for illustration
class DummyDataset(torch.utils.data.Dataset):
    def __init__(self, num_samples=1000, num_classes=10):
        self.data = torch.randn(num_samples, 3, 32, 32)
        self.targets = torch.randint(0, num_classes, (num_samples,))
    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]
    def __len__(self):
        return len(self.data)

def get_device_resources():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    else:
        import psutil
        mem_gb = psutil.virtual_memory().total / 1e9
    return device, mem_gb

def train_model(model, train_loader, val_loader, device, epochs=10, lr=0.01, grad_clip=1.0):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1}: Val Acc = {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
    return model

def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
    return correct / total

def adaptive_batch_size(memory_gb, device_type):
    if device_type == 'cuda':
        if memory_gb > 8:
            return 128
        elif memory_gb > 4:
            return 64
        else:
            return 32
    else:
        if memory_gb > 4:
            return 64
        else:
            return 16

def quantization_aware_training(model, train_loader, val_loader, device):
    model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
    model = prepare_qat(model)
    model.to(device)
    model = train_model(model, train_loader, val_loader, device, epochs=5)
    model.eval()
    model = convert(model)
    return model

def export_model(model, example_input, export_path_prefix):
    # Export to TorchScript
    traced = torch.jit.trace(model, example_input)
    traced.save(f"{export_path_prefix}_torchscript.pt")
    # Export to ONNX
    torch.onnx.export(model, example_input, f"{export_path_prefix}.onnx", input_names=['input'], output_names=['output'], opset_version=12)

if __name__ == "__main__":
    device, mem_gb = get_device_resources()
    width_mult, num_layers, dtype = adjust_model_size(mem_gb, device)
    batch_size = adaptive_batch_size(mem_gb, device)
    model = MobileNetLite(num_classes=10, width_mult=width_mult, num_layers=num_layers, quantize=True).to(device)
    model = model.to(dtype)
    train_set = DummyDataset(num_samples=1000)
    val_set = DummyDataset(num_samples=200)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size)
    # QAT
    model = quantization_aware_training(model, train_loader, val_loader, device)
    # Export
    example_input = torch.randn(1, 3, 32, 32).to(device)
    export_model(model, example_input, "mobilenet_lite")
