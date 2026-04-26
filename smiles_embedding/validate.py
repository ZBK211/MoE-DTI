import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

from rdkit import Chem
from rdkit.Chem import Descriptors


def calculate_rdkit_properties(smiles_list):
    """使用 RDKit 根据 SMILES 计算真实的化学属性作为标签"""
    print("正在使用 RDKit 计算分子的真实属性 (LogP, MW, TPSA)...")
    properties = {'LogP': [], 'MW': [], 'TPSA': []}
    valid_indices = []

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            properties['LogP'].append(Descriptors.MolLogP(mol))
            properties['MW'].append(Descriptors.MolWt(mol))
            properties['TPSA'].append(Descriptors.TPSA(mol))
            valid_indices.append(i)
        else:
            print(f"警告: 无法解析的 SMILES - {smi}")

    return pd.DataFrame(properties), valid_indices


def evaluate_quantitatively(X, y, property_name):
    """定量评估：使用 5-折交叉验证计算 R²"""
    print(f"\n>>> 正在定量评估属性: {property_name}")

    # 定义模型：线性探测(Ridge) 和 非线性探测(Random Forest)
    models = {
        "Linear Probing (Ridge)": Ridge(alpha=1.0),
        "Non-linear (RandomForest)": RandomForestRegressor(n_estimators=100, random_state=42)
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    for model_name, model in models.items():
        # 计算 R² 分数
        r2_scores = cross_val_score(model, X, y, cv=cv, scoring='r2', n_jobs=-1)
        mean_r2 = np.mean(r2_scores)
        std_r2 = np.std(r2_scores)
        print(f"  - {model_name:25s}: R² = {mean_r2:.4f} (+/- {std_r2:.4f})")


def evaluate_visually(X, properties_df, save_path="embedding_visualization.png"):
    """可视化评估：使用 t-SNE 降维并根据化学属性上色（已加入防离群点截断）"""
    print("\n>>> 正在进行 t-SNE 降维可视化计算 (这可能需要几十秒)...")

    # 如果维度太高，先用 PCA 降到 50 维以加速 t-SNE 并去噪
    if X.shape[1] > 50:
        X_pca = PCA(n_components=50).fit_transform(X)
    else:
        X_pca = X

    # t-SNE 降维到 2 维
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca', learning_rate='auto')
    X_2d = tsne.fit_transform(X_pca)

    # 绘制可视化图 (1行3列)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    props_to_plot = ['LogP', 'MW', 'TPSA']
    cmaps = ['viridis', 'plasma', 'coolwarm']

    for i, (prop, cmap) in enumerate(zip(props_to_plot, cmaps)):
        ax = axes[i]
        vals = properties_df[prop].values

        # ==============================================================================
        # 核心修改：调色板截断，防止少数超大离群分子拉崩整个颜色的映射
        # 计算 5% 和 95% 的分位数，只有在这个区间的数值才会展现出颜色渐变
        # ==============================================================================
        vmin = np.percentile(vals, 5)
        vmax = np.percentile(vals, 95)

        # 传入 vmin 和 vmax，超出这个范围的值会直接显示为 cmap 的端点颜色
        scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=vals,
                             cmap=cmap, alpha=0.7, s=20, edgecolors='none',
                             vmin=vmin, vmax=vmax)

        ax.set_title(f't-SNE colored by {prop}', fontsize=14)
        ax.set_xticks([])
        ax.set_yticks([])

        # 添加颜色条，并在颜色条上注明我们做了截断
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label(f"{prop} (P5={vmin:.1f}, P95={vmax:.1f})")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"可视化图像已保存至: {os.path.abspath(save_path)}")


if __name__ == "__main__":
    # 1. 加载提取的特征
    npz_path = "mol_embeddings.npz"
    csv_path = "../data/id_smile.csv"

    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"找不到 {npz_path}，请先运行上一步的代码提取特征。")

    data = np.load(npz_path, allow_pickle=True)

    # 加载原始 CSV 建立 ID -> SMILES 的映射
    df = pd.read_csv(csv_path)
    # 假设 CSV 中列名为 'pdbid' 和 'smiles'
    id_to_smiles = dict(zip(df['pdbid'].astype(str), df['SMILES']))

    embeddings_list = []
    smiles_list = []
    found_ids = []

    print(f"正在从 {npz_path} 提取并整合特征向量...")

    # 遍历 .npz 中所有的键 (即分子的 ID)
    for m_id in data.files:
        if m_id in id_to_smiles:
            embeddings_list.append(data[m_id])
            smiles_list.append(id_to_smiles[m_id])
            found_ids.append(m_id)

    embeddings = np.array(embeddings_list)
    smiles = np.array(smiles_list)

    print(f"成功整合 {len(embeddings)} 个样本，特征维度: {embeddings.shape[1]}")

    # 2. 计算真实的标签 (作为真理值)
    props_df, valid_idx = calculate_rdkit_properties(smiles)

    # 过滤掉无法解析的垃圾分子对应的特征
    embeddings_valid = embeddings[valid_idx]

    # 3. 定量评估 (Quantitative)
    for prop in ['LogP', 'MW', 'TPSA']:
        y = props_df[prop].values
        evaluate_quantitatively(embeddings_valid, y, prop)

    # 4. 可视化评估 (Qualitative/Visual)
    evaluate_visually(embeddings_valid, props_df, save_path="embedding_visualization.png")