import os
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch
from rdkit import Chem
from rdkit.Chem import Draw
from torch_geometric.data import Data

# 导入项目核心模块
from moe_model.model import build_model
from protein_embedding.protein_encoder import ProteinEncoder
from protein_embedding.protein_graph import pdb_to_residue_graph
from smiles_embedding.dataset_aug import ATOM_LIST, BOND_LIST, BONDDIR_LIST, CHIRALITY_LIST
from smiles_embedding.gcnencoder import GCNEncoder


# ==========================================
# 0. 辅助工具函数
# ==========================================

def smiles_to_graph(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    x = []
    for atom in mol.GetAtoms():
        atom_num = atom.GetAtomicNum()
        atom_idx = ATOM_LIST.index(atom_num) if atom_num in ATOM_LIST else len(ATOM_LIST)

        chiral_tag = atom.GetChiralTag()
        chiral_idx = CHIRALITY_LIST.index(chiral_tag) if chiral_tag in CHIRALITY_LIST else len(CHIRALITY_LIST) - 1
        x.append([atom_idx, chiral_idx])

    x = torch.tensor(x, dtype=torch.long)

    edge_index, edge_attr = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bond_type = bond.GetBondType()
        bond_idx = BOND_LIST.index(bond_type) if bond_type in BOND_LIST else len(BOND_LIST)

        bond_dir = bond.GetBondDir()
        dir_idx = BONDDIR_LIST.index(bond_dir) if bond_dir in BONDDIR_LIST else len(BONDDIR_LIST)

        edge_index.extend([[i, j], [j, i]])
        edge_attr.extend([[bond_idx, dir_idx], [bond_idx, dir_idx]])

    if len(edge_index) > 0:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 2), dtype=torch.long)

    batch = torch.zeros(x.size(0), dtype=torch.long)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, batch=batch)


def _iter_tensors(obj, path="root"):
    """递归遍历嵌套输出，收集所有 tensor。"""
    if torch.is_tensor(obj):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _iter_tensors(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _iter_tensors(v, f"{path}[{i}]")


def extract_prediction_output(outputs):
    """
    自动判断模型输出中的“主预测值”。

    优先级：
    1) 字段名包含 affinity/pred/score/logit/output 的 tensor
    2) 标量 tensor
    3) 形状为 [B, 1] / [1, 1] 的 tensor
    4) 第一个可用 tensor
    """
    named_tensors = list(_iter_tensors(outputs))
    if not named_tensors:
        raise ValueError(f"模型输出中没有可解析的 tensor，实际类型: {type(outputs)}")

    preferred_keywords = ("affinity", "pred", "predict", "score", "logit", "output", "y")
    for path, tensor in named_tensors:
        path_lower = path.lower()
        if any(key in path_lower for key in preferred_keywords):
            return tensor, path

    scalar_candidates = [(path, tensor) for path, tensor in named_tensors if tensor.numel() == 1]
    if scalar_candidates:
        return scalar_candidates[0][1], scalar_candidates[0][0]

    one_col_candidates = [
        (path, tensor)
        for path, tensor in named_tensors
        if tensor.dim() >= 2 and tensor.shape[-1] == 1
    ]
    if one_col_candidates:
        one_col_candidates.sort(key=lambda x: (x[1].numel(), x[1].dim()))
        return one_col_candidates[0][1], one_col_candidates[0][0]

    named_tensors.sort(key=lambda x: (x[1].numel(), x[1].dim()))
    return named_tensors[0][1], named_tensors[0][0]


def tensor_to_scalar(t: torch.Tensor) -> float:
    """将预测 tensor 变成一个标量 float。"""
    if t is None:
        raise ValueError("tensor 为空")
    if t.numel() == 0:
        raise ValueError("tensor 为空张量")
    return float(t.detach().view(-1)[0].item())


# ==========================================
# 0.1 蛋白质三维结构可视化模块
# ==========================================

STANDARD_AMINO_ACIDS = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS",
    "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP",
    "TYR", "VAL", "SEC", "PYL",
}
WATER_RESNAMES = {"HOH", "WAT", "H2O"}


def _safe_pdb_text_from_bytes(pdb_bytes: bytes) -> str:
    """将上传的 PDB 字节安全解码为文本。"""
    return pdb_bytes.decode("utf-8", errors="ignore")


def _parse_pdb_atoms_for_viz(pdb_text: str):
    """
    解析 PDB 中的原子，区分蛋白与配体原子。

    返回:
        protein_atoms: list[dict]
        ligand_atoms: list[dict]
        ligand_names: set[str]
    """
    protein_atoms = []
    ligand_atoms = []
    ligand_names = set()

    for line in pdb_text.splitlines():
        record = line[:6].strip()
        if record not in {"ATOM", "HETATM"}:
            continue

        if len(line) < 54:
            continue

        resname = line[17:20].strip()
        chain = line[21].strip() or "A"
        resi_raw = line[22:26].strip()
        icode = line[26].strip()
        atom_name = line[12:16].strip()
        element = line[76:78].strip() if len(line) >= 78 else atom_name[:1].strip()

        try:
            x = float(line[30:38].strip())
            y = float(line[38:46].strip())
            z = float(line[46:54].strip())
        except ValueError:
            continue

        resi = resi_raw + icode if icode else resi_raw

        atom = {
            "record": record,
            "resname": resname,
            "chain": chain,
            "resi": resi,
            "atom_name": atom_name,
            "element": element,
            "x": x,
            "y": y,
            "z": z,
        }

        is_protein_atom = (record == "ATOM") or (record == "HETATM" and resname in STANDARD_AMINO_ACIDS)
        if is_protein_atom:
            protein_atoms.append(atom)
        else:
            if resname not in WATER_RESNAMES:
                ligand_atoms.append(atom)
                ligand_names.add(resname)

    return protein_atoms, ligand_atoms, ligand_names


def detect_binding_pocket_residues(pdb_text: str, cutoff: float = 4.5):
    """
    基于几何距离识别潜在口袋残基。
    规则：任一蛋白原子与任一配体原子距离 <= cutoff Å，则该残基记为口袋残基。
    """
    protein_atoms, ligand_atoms, ligand_names = _parse_pdb_atoms_for_viz(pdb_text)

    pocket_residues = set()
    if not protein_atoms or not ligand_atoms:
        return {
            "protein_atoms": protein_atoms,
            "ligand_atoms": ligand_atoms,
            "ligand_names": ligand_names,
            "pocket_residues": pocket_residues,
        }

    cutoff2 = cutoff * cutoff
    for p in protein_atoms:
        px, py, pz = p["x"], p["y"], p["z"]
        for l in ligand_atoms:
            dx = px - l["x"]
            dy = py - l["y"]
            dz = pz - l["z"]
            if dx * dx + dy * dy + dz * dz <= cutoff2:
                pocket_residues.add((p["chain"], p["resi"], p["resname"]))
                break

    return {
        "protein_atoms": protein_atoms,
        "ligand_atoms": ligand_atoms,
        "ligand_names": ligand_names,
        "pocket_residues": pocket_residues,
    }


def build_protein_viewer_html(pdb_text: str, cutoff: float = 4.5, height: int = 560) -> str:
    """
    生成可嵌入 Streamlit 的 3D 蛋白可视化 HTML。
    逻辑：
      - cartoon 显示蛋白
      - stick 显示配体/异源原子
      - 高亮显示配体周围口袋残基
    """
    info = detect_binding_pocket_residues(pdb_text, cutoff=cutoff)
    ligand_names = sorted(info["ligand_names"])
    pocket_residues = sorted(info["pocket_residues"])

    ligand_summary = "、".join(ligand_names) if ligand_names else "未检测到明显配体"
    pocket_count = len(pocket_residues)

    pocket_selectors = []
    for chain, resi, resname in pocket_residues:
        pocket_selectors.append({"chain": chain, "resi": str(resi), "resn": resname})

    import json as _json
    selectors_json = _json.dumps(pocket_selectors, ensure_ascii=False)
    ligand_json = _json.dumps(ligand_summary, ensure_ascii=False)

    return f"""
<div style="width:100%; border:1px solid #e6e6e6; border-radius:12px; overflow:hidden; background:#fff;">
  <div style="padding:10px 14px; font-size:14px; line-height:1.5; background:#fafafa; border-bottom:1px solid #eee;">
    <b>蛋白三维结构预览</b> &nbsp;|&nbsp; 配体: {ligand_json} &nbsp;|&nbsp; 口袋残基数: {pocket_count}
    <div style="color:#666; font-size:12px; margin-top:4px;">
      识别逻辑：蛋白原子与配体原子距离 ≤ {cutoff:.1f} Å 视为口袋区域。
    </div>
  </div>
  <div id="protein_viewer" style="width:100%; height:{height}px; position:relative;"></div>
</div>

<script src="https://cdn.jsdelivr.net/npm/3dmol@2.0.4/build/3Dmol-min.js"></script>
<script>
(function() {{
  const container = document.getElementById("protein_viewer");
  if (!window.$3Dmol) {{
    container.innerHTML = "<div style='padding:16px;color:#b00;'>3Dmol.js 加载失败，请检查浏览器网络或 CDN 访问。</div>";
    return;
  }}

  const viewer = $3Dmol.createViewer(container, {{ backgroundColor: "white" }});
  const pdbText = {_json.dumps(pdb_text)};
  viewer.addModel(pdbText, "pdb");

  // 蛋白主体
  viewer.setStyle({{}}, {{ cartoon: {{ color: "spectrum" }} }});

  // 异源原子 / 配体
  viewer.addStyle({{ hetflag: true }}, {{
    stick: {{ radius: 0.22 }},
    sphere: {{ scale: 0.25 }}
  }});

  // 高亮口袋残基
  const pocketSelectors = {selectors_json};
  pocketSelectors.forEach(sel => {{
    viewer.addStyle(sel, {{
      stick: {{ radius: 0.3, colorscheme: "yellowCarbon" }},
      sphere: {{ scale: 0.35, colorscheme: "yellowCarbon" }}
    }});
  }});

  if (pocketSelectors.length > 0) {{
    viewer.addLabel("Pocket", {{
      position: {{ x: 0, y: 0, z: 0 }},
      backgroundColor: "white",
      fontColor: "black"
    }});
  }}

  viewer.zoomTo();
  viewer.render();
}})();
</script>
"""


def render_protein_structure_preview(uploaded_pdb, cutoff: float = 4.5):
    """在 Streamlit 页面里展示蛋白三维结构。"""
    if uploaded_pdb is None:
        return
    pdb_text = _safe_pdb_text_from_bytes(uploaded_pdb.getvalue())
    if not pdb_text.strip():
        st.warning("PDB 文件为空，无法进行结构可视化。")
        return
    html = build_protein_viewer_html(pdb_text, cutoff=cutoff)
    components.html(html, height=620, scrolling=False)


# ==========================================
# 1. 页面配置
# ==========================================
st.set_page_config(page_title="DTI-MoE 预测系统", page_icon="🧬", layout="wide")
st.title("🧬 DTI-MoE: 基于3D结构与ESM2表征学习的预测系统")


# ==========================================
# 2. 资源加载
# ==========================================

@st.cache_data
def load_esm2_features(file_path):
    """
    加载并缓存 ESM2 特征。
    通过转换为字典解决 UnserializableReturnValueError。
    """
    if os.path.exists(file_path):
        with np.load(file_path, allow_pickle=True) as data:
            return {key: data[key] for key in data.files}
    return None


@st.cache_resource
def load_models(checkpoint_head="KIBA"):
    def _first_existing(paths):
        for p in paths:
            if os.path.exists(p):
                return p
        return None

    def _latest_molclr_checkpoint():
        root = Path("smiles_embedding/ckpt_molclr")
        candidates = sorted(root.glob("*/checkpoints/model_final.pth"))
        if not candidates:
            return None
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return str(candidates[0])

    def _checkpoint_input_dim(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        key_candidates = [
            "base.drug_encoder.encoder.0.weight",
            "drug_encoder.encoder.0.weight",
        ]
        for key in key_candidates:
            if key in state_dict:
                return int(state_dict[key].shape[1])
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    drug_feat_dim = 256

    prot_encoder = ProteinEncoder(
        in_dim=28,
        hidden_dim=256,
        proj_dim=128,
        num_layers=3,
        num_rbfs=16,
        dropout=0.1,
    ).to(device)

    drug_encoder = GCNEncoder(
        num_layer=5,
        emb_dim=300,
        feat_dim=drug_feat_dim,
        out_dim=128,
        drop_ratio=0.2,
        pool="mean",
    ).to(device)
    dti_model, _ = build_model(drug_dim=drug_feat_dim, prot_dim=1536)
    dti_model = dti_model.to(device)

    try:
        joint_candidates = [
            "results/Joint_Apr14_09-12-12/checkpoints/best_model.pth",
            "results/Joint_final/best_model.pth",
        ]
        compatible_joint_candidates = []
        for path in joint_candidates:
            if os.path.exists(path):
                in_dim = _checkpoint_input_dim(path)
                if in_dim == drug_feat_dim:
                    compatible_joint_candidates.append(path)

        checkpoint_path = _first_existing(compatible_joint_candidates) or _first_existing(joint_candidates)
        if checkpoint_path is None:
            raise FileNotFoundError("Cannot find Joint best_model checkpoint under results/.")

        joint_in_dim = _checkpoint_input_dim(checkpoint_path)
        if joint_in_dim != drug_feat_dim:
            raise RuntimeError(
                f"Selected checkpoint expects drug_dim={joint_in_dim}, "
                f"but current drug encoder outputs {drug_feat_dim}. Please use a compatible checkpoint."
            )

        if joint_in_dim != drug_feat_dim:
            dti_model, _ = build_model(drug_dim=joint_in_dim, prot_dim=1536)
            dti_model = dti_model.to(device)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        raw_state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint

        new_state_dict = {}
        target_head = str(checkpoint_head)

        for k, v in raw_state_dict.items():
            name = k.replace("base.", "")
            if f"regression_heads.{target_head}" in name:
                name = name.replace(f"regression_heads.{target_head}", "regression_head")
            elif "regression_heads." in name:
                continue
            new_state_dict[name] = v

        missing, unexpected = dti_model.load_state_dict(new_state_dict, strict=False)
        if missing:
            st.sidebar.info(f"模型加载：缺失参数 {len(missing)} 个（通常可接受，取决于 checkpoint 结构）")
        if unexpected:
            st.sidebar.info(f"模型加载：多余参数 {len(unexpected)} 个")

        drug_ckpt = _first_existing([
            _latest_molclr_checkpoint(),
            "results/molclr/model_final.pth",
            "smiles_embedding/ckpt_molclr/Apr14_00-32-47/checkpoints/model_final.pth",
        ])
        if drug_ckpt is None:
            raise FileNotFoundError("Cannot find MolCLR model_final checkpoint.")
        drug_encoder.load_state_dict(torch.load(drug_ckpt, map_location=device))
        prot_encoder.load_state_dict(torch.load("protein_embedding/protein_encoder_pretrained.pt", map_location=device))
    except Exception as e:
        st.warning(f"部分权重加载提示: {e}")

    prot_encoder.eval()
    drug_encoder.eval()
    dti_model.eval()
    return prot_encoder, drug_encoder, dti_model, device


# ==========================================
# 3. 核心推理逻辑
# ==========================================

def predict_affinity(
    smiles,
    pdb_file_path,
    protein_id,
    esm2_db,
    prot_encoder,
    drug_encoder,
    dti_model,
    device,
):
    try:
        with torch.no_grad():
            prot_data = pdb_to_residue_graph(pdb_path=pdb_file_path, chain_id="A", spatial_cutoff=10.0)
            prot_data = prot_data.to(device)
            prot_out = prot_encoder(prot_data)
            g_3d = prot_out["g_p"]

            if esm2_db is not None and protein_id in esm2_db:
                esm2_feat = torch.from_numpy(esm2_db[protein_id]).float().to(device)
                if esm2_feat.dim() == 1:
                    esm2_feat = esm2_feat.unsqueeze(0)
            else:
                return None, {"error": f"未在特征库中找到 ID 为 {protein_id} 的 ESM2 特征。"}

            fused_prot_emb = torch.cat([g_3d, esm2_feat], dim=-1)

            drug_data = smiles_to_graph(smiles)
            if drug_data is None:
                return None, {"error": "无效的 SMILES。"}
            drug_data = drug_data.to(device)
            drug_out = drug_encoder(drug_data)
            drug_emb = drug_out[0] if isinstance(drug_out, tuple) else drug_out
            if drug_emb.dim() == 1:
                drug_emb = drug_emb.unsqueeze(0)

            outputs = dti_model(drug_emb, fused_prot_emb)
            selected_tensor, selected_path = extract_prediction_output(outputs)
            raw_score = tensor_to_scalar(selected_tensor)

            return {
                "raw_score": raw_score,
                "selected_path": selected_path,
                "outputs_type": type(outputs).__name__,
            }, {"ok": True}

    except Exception as e:
        return None, {"error": f"模型推理失败: {str(e)}"}


# ==========================================
# 4. UI 交互界面
# ==========================================

esm2_db = load_esm2_features("data/esm2_embeddings.npz")

with st.sidebar:
    st.header("显示设置")
    show_structure_preview = st.checkbox("显示蛋白三维结构预览", value=True)
    pocket_cutoff = st.slider("口袋识别距离阈值 (Å)", min_value=3.0, max_value=8.0, value=4.5, step=0.5)

    checkpoint_head = st.text_input(
        "checkpoint 头名称",
        value="KIBA",
        help="用于加载模型里对应的 regression head。若你的 checkpoint 不是 KIBA，可改成对应名称。",
    )

prot_encoder, drug_encoder, dti_model, device = load_models(checkpoint_head=checkpoint_head)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("🧪 药物分子")
    smiles_input = st.text_input("输入 SMILES 字符串:", placeholder="例如: CC1=C...")
    if smiles_input:
        mol = Chem.MolFromSmiles(smiles_input)
        if mol:
            st.image(Draw.MolToImage(mol), caption="2D 分子结构", width=300)

with col2:
    st.subheader("🧬 靶标蛋白")
    uploaded_pdb = st.file_uploader("上传 PDB 文件", type=["pdb"])
    protein_id_input = st.text_input("输入蛋白质 ID (需匹配 ESM2 库):", placeholder="例如: P12345")

    if show_structure_preview and uploaded_pdb is not None:
        st.markdown("#### 🔍 蛋白三维结构可视化")
        render_protein_structure_preview(uploaded_pdb, cutoff=pocket_cutoff)

st.divider()

if st.button("🚀 开始融合预测", type="primary", use_container_width=True):
    if not (smiles_input and uploaded_pdb and protein_id_input):
        st.error("请完整提供 SMILES、PDB 文件和蛋白质 ID！")
    elif esm2_db is None:
        st.error("未能加载 ESM2 特征库，请检查 data/esm2_embeddings.npz。")
    else:
        with st.spinner("正在提取 3D 几何特征并融合 ESM2 向量..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdb") as tmp:
                tmp.write(uploaded_pdb.getvalue())
                tmp_path = tmp.name

            result, meta = predict_affinity(
                smiles_input,
                tmp_path,
                protein_id_input,
                esm2_db,
                prot_encoder,
                drug_encoder,
                dti_model,
                device,
            )

            os.remove(tmp_path)

            if result is not None:
                raw_score = result["raw_score"]
                selected_path = result["selected_path"]
                outputs_type = result["outputs_type"]

                st.success("✅ 预测完成！")

                st.metric(label="预测结合亲和力（模型输出）", value=f"{raw_score:.4f}")
                st.caption(f"自动选择的输出路径：`{selected_path}` | 输出类型：`{outputs_type}`")

                with st.expander("查看更详细的推理信息"):
                    st.write("原始输出值:", raw_score)
                    st.write("自动识别到的输出张量路径:", selected_path)
                    st.write("模型输出类型:", outputs_type)
                    st.write("设备:", str(device))
            else:
                st.error(f"❌ {meta.get('error', '未知错误')}")
