import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as T
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# BLOCK 1: PRUNABLE LAYER
# =============================================================================
class MaskedLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        
        # Neutral initialization
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))
        
        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(self.weight, mode='fan_in', nonlinearity='relu')
        nn.init.zeros_(self.bias)

    def forward(self, x):
        
        gates = torch.sigmoid(20 * self.gate_scores)
        
        masked_weights = self.weight * gates
        return F.linear(x, masked_weights, self.bias)

    def get_sparsity_penalty(self):
        # normalized L1
        return torch.sigmoid(20 * self.gate_scores).mean()


# =============================================================================
# BLOCK 2: NETWORK
# =============================================================================
class SelfPruningClassifier(nn.Module):
    def __init__(self, layer_dims=[3072, 512, 256, 10]):
        super().__init__()
        self.layers = nn.ModuleList()
        
        for i in range(len(layer_dims) - 1):
            self.layers.append(MaskedLinear(layer_dims[i], layer_dims[i+1]))
            
    def forward(self, x):
        x = x.view(x.size(0), -1)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x

    def total_regularization(self):
        return sum(l.get_sparsity_penalty() for l in self.layers)


# =============================================================================
# BLOCK 3: DATA
# =============================================================================
def load_cifar_data(batch_size=128):
    stats = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    transform = T.Compose([T.ToTensor(), T.Normalize(*stats)])
    
    train_set = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    test_set = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    
    return (
        torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True),
        torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False)
    )


# =============================================================================
# BLOCK 4: EVALUATION
# =============================================================================
def check_model_state(model, loader, device):
    model.eval()
    correct, total = 0, 0
    all_gates = []
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    for layer in model.layers:
        all_gates.extend(
            torch.sigmoid(20 * layer.gate_scores).detach().cpu().numpy().flatten()
        )
    
    acc = 100 * correct / total
    gates_array = np.array(all_gates)
    
  
    sparsity_lvl = (np.sum(gates_array < 0.1) / len(gates_array)) * 100

    print("Gate stats → Min:", gates_array.min(), "Max:", gates_array.max())

    return acc, sparsity_lvl, gates_array


# =============================================================================
# BLOCK 5: TRAINING
# =============================================================================
def run_training(lam, num_epochs=15):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = load_cifar_data()
    
    model = SelfPruningClassifier().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    print(f"\n[Training Session] Lambda: {lam}")
    
    for epoch in range(num_epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False)
        
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            preds = model(images)
            
            ce_loss = criterion(preds, labels)
            reg_loss = lam * model.total_regularization()
            loss = ce_loss + reg_loss
            
            loss.backward()
            optimizer.step()

            pbar.set_postfix(ce_loss=f"{ce_loss.item():.3f}", reg=f"{reg_loss.item():.3f}")

    return check_model_state(model, test_loader, device)


if __name__ == "__main__":
    configs = [1e-2, 5e-2, 1e-1] 
    final_results = []
    best_gates = None

    for l in configs:
        acc, spar, gates = run_training(l)
        final_results.append((l, acc, spar))
        best_gates = gates   

    print("\n" + "="*45)
    print(f"{'Lambda':<10} | {'Test Accuracy':<15} | {'Sparsity (%)':<10}")
    print("-" * 45)
    for l, a, s in final_results:
        print(f"{l:<10.1e} | {a:<15.2f} | {s:<10.2f}")

    # Plot
    plt.figure(figsize=(10, 6))
    plt.hist(best_gates, bins=50, alpha=0.7, edgecolor='black')
    plt.title('Gate Value Distribution')
    plt.xlabel('Gate Value')
    plt.ylabel('Count (Log Scale)')
    plt.yscale('log')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.savefig('final_gate_distribution.png')

    print("\n[Output] Plot saved as 'final_gate_distribution.png'")