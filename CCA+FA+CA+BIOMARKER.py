import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import scipy.io
import os
import warnings
warnings.filterwarnings("ignore", message="enable_nested_tensor is True.*")
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')  # 设置为交互式后端
plt.rcParams['font.family'] = ['SimHei']  # 设置中文字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号
import seaborn as sns

def compute_biomarker_importance_and_save_weighted(U_weighted, V1_weighted, V2_weighted, top_k=50, save_dir="biomarker_results"):
    """
    使用注意力加权后的投影矩阵计算特征重要性并保存Top-K标志物索引
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    U_np = U_weighted.detach().cpu().numpy()
    V1_np = V1_weighted.detach().cpu().numpy()
    V2_np = V2_weighted.detach().cpu().numpy()

    importance_mrna = np.abs(U_np).mean(axis=1)
    importance_mirna = np.abs(V1_np).mean(axis=1)
    importance_methy = np.abs(V2_np).mean(axis=1)

    top_mrna_idx = np.argsort(importance_mrna)[::-1][:top_k]
    top_mirna_idx = np.argsort(importance_mirna)[::-1][:top_k]
    top_methy_idx = np.argsort(importance_methy)[::-1][:top_k]

    np.savetxt(os.path.join(save_dir, "top_mrna_idx.txt"), top_mrna_idx, fmt="%d")
    np.savetxt(os.path.join(save_dir, "top_mirna_idx.txt"), top_mirna_idx, fmt="%d")
    np.savetxt(os.path.join(save_dir, "top_methy_idx.txt"), top_methy_idx, fmt="%d")

    print(f"[Saved] Top-{top_k} biomarkers saved in {save_dir}")

def plot_matrix_heatmap(matrix, title, save_path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(matrix, cmap="coolwarm", cbar=True)
    plt.title(title)
    plt.xlabel("Output dim")
    plt.ylabel("Input dim")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def save_all_heatmaps(U, V1, V2, Uw, V1w, V2w, fold_index):
    out_dir = f"visualization_heatmaps/{cancer_type}/fold_{fold_index}"
    os.makedirs(out_dir, exist_ok=True)
    U_np = U.detach().cpu().numpy()
    V1_np = V1.detach().cpu().numpy()
    V2_np = V2.detach().cpu().numpy()
    Uw_np = Uw.detach().cpu().numpy()
    V1w_np = V1w.detach().cpu().numpy()
    V2w_np = V2w.detach().cpu().numpy()

    plot_matrix_heatmap(U_np, f'U (Original) - Fold {fold_index}', f"{out_dir}/U_original.png")
    plot_matrix_heatmap(Uw_np, f'U_weighted - Fold {fold_index}', f"{out_dir}/U_weighted.png")

    plot_matrix_heatmap(V1_np, f'V1 (Original) - Fold {fold_index}', f"{out_dir}/V1_original.png")
    plot_matrix_heatmap(V1w_np, f'V1_weighted - Fold {fold_index}', f"{out_dir}/V1_weighted.png")

    plot_matrix_heatmap(V2_np, f'V2 (Original) - Fold {fold_index}', f"{out_dir}/V2_original.png")
    plot_matrix_heatmap(V2w_np, f'V2_weighted - Fold {fold_index}', f"{out_dir}/V2_weighted.png")

    # print(f"[Saved] Heatmaps for fold {fold_index} saved in {out_dir}")
# ========== Feature Attention 模块 ==========
class FeatureAttention(nn.Module):
    def __init__(self, out_dim):
        super(FeatureAttention, self).__init__()
        self.attn = nn.Sequential(
            nn.Linear(out_dim, 64),
            nn.Tanh(),
            nn.Linear(64, out_dim),
            nn.Sigmoid()
        )

    def forward(self, proj_matrix):
        # proj_matrix: [input_dim, output_dim]
        proj_weight = self.attn(proj_matrix)  # shape: [input_dim, output_dim]
        return proj_matrix * proj_weight  # 按照 output_dim 加权

# ========== 模型定义 ==========
class AttentionMLPClassifier(nn.Module):
    def __init__(self, U, V1, V2, num_classes, proj_dim=128, num_heads=4):
        super(AttentionMLPClassifier, self).__init__()
        self.U = nn.Parameter(torch.tensor(U, dtype=torch.float32))
        self.V1 = nn.Parameter(torch.tensor(V1, dtype=torch.float32))
        self.V2 = nn.Parameter(torch.tensor(V2, dtype=torch.float32))

        self.attn_U = FeatureAttention(U.shape[1])
        self.attn_V1 = FeatureAttention(V1.shape[1])
        self.attn_V2 = FeatureAttention(V2.shape[1])

        self.linear_proj = nn.Linear(U.shape[1], proj_dim)

        # Cross Attention（Q=mrna, K/V=mirna+methy）
        self.cross_attn = nn.MultiheadAttention(embed_dim=proj_dim, num_heads=num_heads, batch_first=True)

        self.classifier = nn.Sequential(
            nn.Linear(proj_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, mrna_raw, mirna_raw, methy_raw):
        # 特征注意力加权
        U_weighted = self.attn_U(self.U)
        V1_weighted = self.attn_V1(self.V1)
        V2_weighted = self.attn_V2(self.V2)

        # 特征投影
        mrna_proj = torch.matmul(mrna_raw, U_weighted)
        mirna_proj = torch.matmul(mirna_raw, V1_weighted)
        methy_proj = torch.matmul(methy_raw, V2_weighted)

        # 统一维度
        mrna_proj = self.linear_proj(mrna_proj).unsqueeze(1)  # [B, 1, D]
        mirna_proj = self.linear_proj(mirna_proj).unsqueeze(1)  # [B, 1, D]
        methy_proj = self.linear_proj(methy_proj).unsqueeze(1)  # [B, 1, D]

        # Cross Attention: Q=mrna, K/V=mirna + methylation
        kv = torch.cat([mirna_proj, methy_proj], dim=1)  # [B, 2, D]
        x_attn, _ = self.cross_attn(query=mrna_proj, key=kv, value=kv)  # [B, 1, D]

        x = mrna_proj + x_attn  # 残差连接
        fused = x.squeeze(1)  # [B, D]

        return self.classifier(fused), U_weighted, V1_weighted, V2_weighted


# ========== 训练与评估流程 ==========
precision_list, recall_list, accuracy_list, f1_list = [], [], [], []
cancer_type = "LGG"  # 或 STAD、BRCA
indexs = [2,3,6,7,8,9]
for index in range(10):
# for index in indexs:
    # === 加载数据 ===
    U_V = scipy.io.loadmat(f'E:/ZhangGJ/pythonProject/venv/data/MY_{cancer_type}_data/momlin_out/results_data_index_{index}.mat')
    U, V1, V2 = U_V['U_mean'], U_V['V1_mean'], U_V['V2_mean']
    indices_train = pd.read_csv(f'E:/ZhangGJ/pythonProject/venv/data/MY_{cancer_type}_data/indices_for_matlab_{index}.csv', header=None).values.flatten()
    indices_test = pd.read_csv(f'E:/ZhangGJ/pythonProject/venv/data/MY_{cancer_type}_data/indices_for_python_{index}.csv', header=None).values.flatten()

    methylation = pd.read_csv(f'E:/ZhangGJ/pythonProject/venv/data/MY_{cancer_type}_data/X_1.csv', header=None)
    microRNA = pd.read_csv(f'E:/ZhangGJ/pythonProject/venv/data/MY_{cancer_type}_data/X_2.csv', header=None)
    mrna = pd.read_csv(f'E:/ZhangGJ/pythonProject/venv/data/MY_{cancer_type}_data/X_3.csv', header=None)
    label = pd.read_csv(f'E:/ZhangGJ/pythonProject/venv/data/MY_{cancer_type}_data/label.csv', header=None)

    mrna_train, mrna_test = mrna.iloc[indices_train], mrna.iloc[indices_test]
    mirna_train, mirna_test = microRNA.iloc[indices_train], microRNA.iloc[indices_test]
    methy_train, methy_test = methylation.iloc[indices_train], methylation.iloc[indices_test]
    y_train = label.iloc[indices_train].values.flatten() - 1
    y_test = label.iloc[indices_test].values.flatten() - 1

    # === 标准化 ===
    scaler_mrna = StandardScaler()
    scaler_mirna = StandardScaler()
    scaler_methy = StandardScaler()

    mrna_train = scaler_mrna.fit_transform(mrna_train)
    mirna_train = scaler_mirna.fit_transform(mirna_train)
    methy_train = scaler_methy.fit_transform(methy_train)
    mrna_test = scaler_mrna.transform(mrna_test)
    mirna_test = scaler_mirna.transform(mirna_test)
    methy_test = scaler_methy.transform(methy_test)

    # === 转为 Tensor ===
    mrna_tensor = torch.tensor(mrna_train, dtype=torch.float32)
    mirna_tensor = torch.tensor(mirna_train, dtype=torch.float32)
    methy_tensor = torch.tensor(methy_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)

    mrna_test_tensor = torch.tensor(mrna_test, dtype=torch.float32)
    mirna_test_tensor = torch.tensor(mirna_test, dtype=torch.float32)
    methy_test_tensor = torch.tensor(methy_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)

    # === 初始化模型 ===
    model = AttentionMLPClassifier(
        U=U,
        V1=V1,
        V2=V2,
        num_classes=len(np.unique(y_train))
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    dataset = torch.utils.data.TensorDataset(mrna_tensor, mirna_tensor, methy_tensor, y_train_tensor)
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

    # === 模型训练 ===
    for epoch in range(50):
        model.train()
        for mrna_b, mirna_b, methy_b, label_b in loader:
            optimizer.zero_grad()
            outputs, U_weighted, V1_weighted, V2_weighted = model(mrna_b, mirna_b, methy_b)
            loss = criterion(outputs, label_b)
            loss.backward()
            optimizer.step()

    # === 模型评估 ===
    model.eval()
    with torch.no_grad():
        outputs, U_weighted, V1_weighted, V2_weighted = model(mrna_test_tensor, mirna_test_tensor, methy_test_tensor)
        y_pred = outputs.argmax(dim=1).cpu().numpy()

    precision = precision_score(y_test, y_pred, average='macro')
    recall = recall_score(y_test, y_pred, average='macro')
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')

    precision_list.append(precision)
    recall_list.append(recall)
    accuracy_list.append(accuracy)
    f1_list.append(f1)

    print(f'Fold {index} | Acc: {accuracy:.4f} | F1: {f1:.4f} | P: {precision:.4f} | R: {recall:.4f}')
    # save_all_heatmaps(model.U, model.V1, model.V2, U_weighted, V1_weighted, V2_weighted, index)
    compute_biomarker_importance_and_save_weighted(
        U_weighted, V1_weighted, V2_weighted,
        top_k=50,
        save_dir=f"biomarker_results/{cancer_type}/fold_{index}"

    )
# === 最终结果汇总 ===
print('\n[Summary]')
print(f'Avg Accuracy: {np.mean(accuracy_list):.4f} ± {np.std(accuracy_list):.4f}')
print(f'Avg Precision: {np.mean(precision_list):.4f} ± {np.std(precision_list):.4f}')
print(f'Avg Recall: {np.mean(recall_list):.4f} ± {np.std(recall_list):.4f}')
print(f'Avg F1 Score: {np.mean(f1_list):.4f} ± {np.std(f1_list):.4f}')
