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
# === 模型定义 ===
class FeatureAttention(nn.Module):
    def __init__(self, feature_dim, class_num):
        super(FeatureAttention, self).__init__()
        self.attn = nn.Sequential(
            nn.Linear(class_num, 32), nn.Tanh(), nn.Linear(32, 1)
        )
        self.softmax = nn.Softmax(dim=0)

    def forward(self, projection_matrix):
        weights = self.attn(projection_matrix).squeeze(-1)
        alpha = self.softmax(weights)
        projection_weighted = projection_matrix * alpha.unsqueeze(1)
        return projection_weighted, alpha

class ModalLevelAttentionBlock(nn.Module):
    def __init__(self, class_num, num_heads=4):
        super(ModalLevelAttentionBlock, self).__init__()
        self.attn = nn.MultiheadAttention(embed_dim=class_num, num_heads=num_heads, batch_first=True)

    def forward(self, x):
        attn_out, attn_weights = self.attn(x, x, x)
        return attn_out, attn_weights

class CCAAttentionFusionBlock(nn.Module):
    def __init__(self, class_num, num_heads=4):
        super(CCAAttentionFusionBlock, self).__init__()
        self.modal_attn = ModalLevelAttentionBlock(class_num, num_heads)

    def forward(self, mrna_proj, mirna_proj, methy_proj):
        x_modal = torch.stack([mrna_proj, mirna_proj, methy_proj], dim=1)
        attn_out, attn_weights = self.modal_attn(x_modal)
        x_fused = attn_out.reshape(attn_out.shape[0], -1)
        return x_fused, attn_weights

class MLPClassifierWith5TokenTransformer(nn.Module):
    def __init__(self, class_num, num_classes, raw_dim, U, V1, V2, proj_dim=128, num_heads=4):
        super().__init__()
        self.U = U
        self.V1 = V1
        self.V2 = V2

        self.attn_U = FeatureAttention(U.shape[0], class_num)
        self.attn_V1 = FeatureAttention(V1.shape[0], class_num)
        self.attn_V2 = FeatureAttention(V2.shape[0], class_num)
        self.fusion_attn_block = CCAAttentionFusionBlock(class_num, num_heads)

        self.modal_proj = nn.Linear(class_num, proj_dim)
        self.projected_expand = nn.Sequential(
            nn.Linear(proj_dim, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2)
        )
        self.fused_expand = nn.Sequential(
            nn.Linear(class_num * 3, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2)
        )
        self.raw_reduce = nn.Sequential(
            nn.Linear(raw_dim, 512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.2)
        )

        self.position_embed = nn.Parameter(torch.randn(1, 5, 128))

        encoder_layer = nn.TransformerEncoderLayer(d_model=128, nhead=num_heads, batch_first=True, norm_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)

        self.classifier = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, mrna_raw, mirna_raw, methy_raw, raw_modalities):
        U_weighted, alpha_U = self.attn_U(self.U)
        V1_weighted, alpha_V1 = self.attn_V1(self.V1)
        V2_weighted, alpha_V2 = self.attn_V2(self.V2)

        mrna_proj = torch.matmul(mrna_raw, U_weighted)
        mirna_proj = torch.matmul(mirna_raw, V1_weighted)
        methy_proj = torch.matmul(methy_raw, V2_weighted)

        x_fused, attn_modal = self.fusion_attn_block(mrna_proj, mirna_proj, methy_proj)



        mrna_token = self.projected_expand(self.modal_proj(mrna_proj)).unsqueeze(1)
        mirna_token = self.projected_expand(self.modal_proj(mirna_proj)).unsqueeze(1)
        methy_token = self.projected_expand(self.modal_proj(methy_proj)).unsqueeze(1)
        fused_token = self.fused_expand(x_fused).unsqueeze(1)
        raw_token = self.raw_reduce(raw_modalities).unsqueeze(1)

        tokens = torch.cat([mrna_token, mirna_token, methy_token, fused_token, raw_token], dim=1)
        # tokens += self.position_embed  # 加入位置编码
        encoded = self.transformer_encoder(tokens)
        # x = encoded.mean(dim=1)
        x = encoded[:, 3, :]  # shape [batch, 128]
        x = self.classifier(x)

        return x, alpha_U, alpha_V1, alpha_V2, attn_modal
def compute_biomarker_importance_and_save(alpha, U, V1, V2, class_num, top_k=50, save_dir="biomarker_results"):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    alpha_U = alpha[0].detach().cpu().numpy().reshape(-1, 1)
    alpha_V1 = alpha[1].detach().cpu().numpy().reshape(-1, 1)
    alpha_V2 = alpha[2].detach().cpu().numpy().reshape(-1, 1)

    importance_mrna = np.abs(U) * alpha_U
    importance_mirna = np.abs(V1) * alpha_V1
    importance_methy = np.abs(V2) * alpha_V2

    importance_mrna = importance_mrna.mean(axis=1)
    importance_mirna = importance_mirna.mean(axis=1)
    importance_methy = importance_methy.mean(axis=1)

    top_mrna_idx = np.argsort(importance_mrna.flatten())[::-1][:top_k]
    top_mirna_idx = np.argsort(importance_mirna.flatten())[::-1][:top_k]
    top_methy_idx = np.argsort(importance_methy.flatten())[::-1][:top_k]

    np.savetxt(os.path.join(save_dir, "top_mrna_idx.txt"), top_mrna_idx, fmt="%d")
    np.savetxt(os.path.join(save_dir, "top_mirna_idx.txt"), top_mirna_idx, fmt="%d")
    np.savetxt(os.path.join(save_dir, "top_methy_idx.txt"), top_methy_idx, fmt="%d")
    print(f"[Saved] Top-k biomarkers saved in {save_dir}")

# ========== 训练主控流程 ==========
precision_list, recall_list, accuracy_list, f1_list = [], [], [], []

for index in range(10):
    U_V = scipy.io.loadmat(f'E:/ZhangGJ/pythonProject/venv/data/MY_LGG_data/momlin_out/results_data_index_{index}.mat')
    U, V1, V2 = U_V['U_mean'], U_V['V1_mean'], U_V['V2_mean']
    indices_train = pd.read_csv(f'E:/ZhangGJ/pythonProject/venv/data/MY_LGG_data/indices_for_matlab_{index}.csv', header=None).values.flatten()
    indices_test = pd.read_csv(f'E:/ZhangGJ/pythonProject/venv/data/MY_LGG_data/indices_for_python_{index}.csv', header=None).values.flatten()

    methylation = pd.read_csv('E:/ZhangGJ/pythonProject/venv/data/MY_LGG_data/X_1.csv', header=None)
    microRNA = pd.read_csv('E:/ZhangGJ/pythonProject/venv/data/MY_LGG_data/X_2.csv', header=None)
    mrna = pd.read_csv('E:/ZhangGJ/pythonProject/venv/data/MY_LGG_data/X_3.csv', header=None)
    label = pd.read_csv('E:/ZhangGJ/pythonProject/venv/data/MY_LGG_data/label.csv', header=None)

    mrna_train, mrna_test = mrna.iloc[indices_train], mrna.iloc[indices_test]
    mirna_train, mirna_test = microRNA.iloc[indices_train], microRNA.iloc[indices_test]
    methy_train, methy_test = methylation.iloc[indices_train], methylation.iloc[indices_test]
    y_train = label.iloc[indices_train].values.flatten() - 1
    y_test = label.iloc[indices_test].values.flatten() - 1

    X_train_raw = np.concatenate([mrna_train, mirna_train, methy_train], axis=1)
    X_test_raw = np.concatenate([mrna_test, mirna_test, methy_test], axis=1)

    scaler_mrna = StandardScaler()
    scaler_mirna = StandardScaler()
    scaler_methy = StandardScaler()
    scaler_raw = StandardScaler()

    mrna_train = scaler_mrna.fit_transform(mrna_train)
    mirna_train = scaler_mirna.fit_transform(mirna_train)
    methy_train = scaler_methy.fit_transform(methy_train)
    mrna_test = scaler_mrna.transform(mrna_test)
    mirna_test = scaler_mirna.transform(mirna_test)
    methy_test = scaler_methy.transform(methy_test)

    X_train_raw = scaler_raw.fit_transform(X_train_raw)
    X_test_raw = scaler_raw.transform(X_test_raw)

    mrna_tensor = torch.tensor(mrna_train, dtype=torch.float32)
    mirna_tensor = torch.tensor(mirna_train, dtype=torch.float32)
    methy_tensor = torch.tensor(methy_train, dtype=torch.float32)
    raw_tensor = torch.tensor(X_train_raw, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)

    mrna_test_tensor = torch.tensor(mrna_test, dtype=torch.float32)
    mirna_test_tensor = torch.tensor(mirna_test, dtype=torch.float32)
    methy_test_tensor = torch.tensor(methy_test, dtype=torch.float32)
    raw_test_tensor = torch.tensor(X_test_raw, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)

    model = MLPClassifierWith5TokenTransformer(
        class_num=U.shape[1],
        num_classes=len(np.unique(y_train)),
        raw_dim=raw_tensor.shape[1],
        U=torch.tensor(U, dtype=torch.float32),
        V1=torch.tensor(V1, dtype=torch.float32),
        V2=torch.tensor(V2, dtype=torch.float32)
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    dataset = torch.utils.data.TensorDataset(mrna_tensor, mirna_tensor, methy_tensor, raw_tensor, y_train_tensor)
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

    for epoch in range(50):
        model.train()
        for mrna_b, mirna_b, methy_b, raw_b, label_b in loader:
            optimizer.zero_grad()
            outputs, _, _, _, _ = model(mrna_b, mirna_b, methy_b, raw_b)
            loss = criterion(outputs, label_b)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        outputs, alpha_U, alpha_V1, alpha_V2, attn_modal = model(
            mrna_test_tensor, mirna_test_tensor, methy_test_tensor, raw_test_tensor)
        y_pred = outputs.argmax(dim=1).cpu().numpy()

    precision = precision_score(y_test, y_pred, average='macro')
    recall = recall_score(y_test, y_pred, average='macro')
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')

    precision_list.append(precision)
    recall_list.append(recall)
    accuracy_list.append(accuracy)
    f1_list.append(f1)

    compute_biomarker_importance_and_save(
        (alpha_U, alpha_V1, alpha_V2), U, V1, V2, class_num=U.shape[1], top_k=50,
        save_dir=f"biomarker_results/fold_{index}"
    )

    print(f'Fold {index} | Acc: {accuracy:.4f} | F1: {f1:.4f} | P: {precision:.4f} | R: {recall:.4f}')

print('\n[Summary]')
print(f'Avg Accuracy: {np.mean(accuracy_list):.4f} ± {np.std(accuracy_list):.4f}')
print(f'Avg Precision: {np.mean(precision_list):.4f} ± {np.std(precision_list):.4f}')
print(f'Avg Recall: {np.mean(recall_list):.4f} ± {np.std(recall_list):.4f}')
print(f'Avg F1 Score: {np.mean(f1_list):.4f} ± {np.std(f1_list):.4f}')
