#Thực nghiêm Benchmark
results_general = []
noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4] # Mức độ nhiễu
feature_steps = [4, 8, 12, 16] # Số lượng đặc trưng (PCA)
n_runs = 3 # Số lần chạy lặp lại để tính sai số (Error Bars)

print("🚀 Bắt đầu chạy thực nghiệm toàn diện...")

# --- 1. GENERAL COMPARISON & NOISE ROBUSTNESS ---
# Cố định số feature = 8 (Điểm ngọt giả định) để so sánh sâu
FIXED_DIM = 8 

robustness_data = {'Noise': [], 'Model': [], 'Accuracy': []}
best_cms = {} # Lưu lại Confusion Matrix tốt nhất

for noise in noise_levels:
    print(f"  ... Đang chạy mức nhiễu: {noise}")
    # Load dữ liệu sạch để train, dữ liệu nhiễu để test (Mô phỏng thực tế)
    X_tr_clean, _, y_tr, _ = load_data_wbcd(n_features=FIXED_DIM, add_noise=0.0)
    _, X_te_noisy, _, y_te = load_data_wbcd(n_features=FIXED_DIM, add_noise=noise)
    
    for run in range(n_runs):
        # Classical
        c_model = ClassicalANN(FIXED_DIM)
        c_acc, c_rec, c_train, c_inf, c_cm = train_and_eval(c_model, X_tr_clean, y_tr, X_te_noisy, y_te)
        robustness_data['Noise'].append(noise)
        robustness_data['Model'].append('Classical')
        robustness_data['Accuracy'].append(c_acc)
        
        # Hybrid
        h_model = HybridQNN(FIXED_DIM, n_qubits=FIXED_DIM)
        h_acc, h_rec, h_train, h_inf, h_cm = train_and_eval(h_model, X_tr_clean, y_tr, X_te_noisy, y_te)
        robustness_data['Noise'].append(noise)
        robustness_data['Model'].append('Hybrid')
        robustness_data['Accuracy'].append(h_acc)
        
        # Lưu số liệu tổng quát khi không có nhiễu (Noise=0)
        if noise == 0.0:
            results_general.append(['Classical', c_acc, c_rec, c_train, c_inf])
            results_general.append(['Hybrid', h_acc, h_rec, h_train, h_inf])
            # Lưu Confusion Matrix của lần chạy cuối cùng làm mẫu
            best_cms['Classical'] = c_cm
            best_cms['Hybrid'] = h_cm

# --- 2. SCALABILITY (COST ANALYSIS) ---
scalability_data = {'Features': [], 'Model': [], 'Time_ms': [], 'Accuracy': []}

print("  ... Đang chạy Scalability Test...")
for dim in feature_steps:
    X_tr, X_te, y_tr, y_te = load_data_wbcd(n_features=dim)
    
    # Chỉ chạy 1 lần mỗi dim để tiết kiệm thời gian
    # Hybrid
    h_model = HybridQNN(dim, n_qubits=min(dim, 10)) # Limit qubit
    h_acc, _, _, h_inf, _ = train_and_eval(h_model, X_tr, y_tr, X_te, y_te, epochs=5)
    scalability_data['Features'].append(dim)
    scalability_data['Model'].append('Hybrid')
    scalability_data['Time_ms'].append(h_inf)
    scalability_data['Accuracy'].append(h_acc)
    
    # Classical
    c_model = ClassicalANN(dim)
    c_acc, _, _, c_inf, _ = train_and_eval(c_model, X_tr, y_tr, X_te, y_te, epochs=5)
    scalability_data['Features'].append(dim)
    scalability_data['Model'].append('Classical')
    scalability_data['Time_ms'].append(c_inf)
    scalability_data['Accuracy'].append(c_acc)

