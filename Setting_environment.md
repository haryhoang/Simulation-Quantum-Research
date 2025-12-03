# Simulation-Quantum-Research
# --- CÀI ĐẶT THƯ VIỆN ---
!pip install pennylane --quiet
import pennylane as qml
from pennylane import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import time

# --- DATA LOADER (WBCD) ---
def load_data_wbcd(n_features=None, add_noise=0.0):
    """
    Tải dữ liệu WBCD.
    n_features: Số lượng đặc trưng muốn giữ lại (Dùng PCA). Nếu None thì lấy hết.
    add_noise: Mức độ nhiễu Gaussian thêm vào (dùng cho bài test Noise).
    """
    data = load_breast_cancer()
    X, y = data.data, data.target
    
    # Giảm chiều dữ liệu (QUAN TRỌNG CHO SCALABILITY)
    if n_features is not None and n_features < X.shape[1]:
        pca = PCA(n_components=n_features)
        X = pca.fit_transform(X)
    
    # Thêm nhiễu (QUAN TRỌNG CHO ROBUSTNESS)
    if add_noise > 0:
        noise = np.random.normal(0, add_noise, X.shape)
        X = X + noise

    # Chuẩn hóa về [0, pi]
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    X = scaler.fit_transform(X)
    
    # Chia train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    return torch.tensor(X_train, dtype=torch.float32), \
           torch.tensor(X_test, dtype=torch.float32), \
           torch.tensor(y_train, dtype=torch.long), \
           torch.tensor(y_test, dtype=torch.long)

# --- MÔ HÌNH CỔ ĐIỂN (ANN) ---
class ClassicalANN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 2),
            nn.Softmax(dim=1)
        )
    def forward(self, x): return self.net(x)

# --- MÔ HÌNH LƯỢNG TỬ (HQNN) ---
class HybridQNN(nn.Module):
    def __init__(self, input_dim, n_qubits):
        super().__init__()
        self.n_qubits = n_qubits
        self.pre_net = nn.Linear(input_dim, n_qubits) # Nén về số qubit
        
        dev = qml.device("default.qubit", wires=n_qubits)
        @qml.qnode(dev, interface="torch")
        def circuit(inputs, weights):
            qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
            qml.templates.BasicEntanglerLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(wires=i)) for i in range(n_qubits)]
            
        weight_shapes = {"weights": (2, n_qubits)} # 2 lớp lượng tử
        self.q_layer = qml.qnn.TorchLayer(circuit, weight_shapes)
        self.post_net = nn.Linear(n_qubits, 2)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = torch.sigmoid(self.pre_net(x)) * np.pi 
        x = self.q_layer(x)
        x = self.post_net(x)
        return self.softmax(x)

# --- HÀM HUẤN LUYỆN ---
def train_and_eval(model, X_train, y_train, X_test, y_test, epochs=20):
    optimizer = optim.Adam(model.parameters(), lr=0.02)
    criterion = nn.CrossEntropyLoss()
    
    # Train
    start_train = time.perf_counter()
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_train), y_train)
        loss.backward()
        optimizer.step()
    train_time = time.perf_counter() - start_train
    
    # Eval
    start_infer = time.perf_counter()
    model.eval()
    with torch.no_grad():
        y_pred_prob = model(X_test)
        y_pred = torch.argmax(y_pred_prob, dim=1)
    infer_time = (time.perf_counter() - start_infer) / len(X_test) * 1000 # ms/sample
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred, average='weighted') # Quan trọng cho y tế
    cm = confusion_matrix(y_test, y_pred)
    
    return acc, rec, train_time, infer_time, cm

print("✅ Đã cài đặt xong môi trường!")

