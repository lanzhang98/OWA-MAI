import torch
import torch.nn as nn
import torchvision.models as torchmodels
from torchvision.models import resnet50
import os
import random
import numpy as np
from torch.utils.data import dataset
import pandas as pd
from PIL import Image
from transformers import BertTokenizer, BertModel
import re
import tifffile
from modules.rrt import RRTMILFeat
import torch.nn.functional as F

pretrained_bert = 'path/to/bert_checkpoint.pt'
BERT_BASE_PATH = 'path/to/Bio_ClinicalBERT'

class SequenceConcatFusion(nn.Module):
    def __init__(self, embed_dim=512, num_sequences=3):
        super().__init__()
        self.seq_weights = nn.Parameter(torch.ones(num_sequences))
        self.num_sequences = num_sequences
        self.norm = nn.LayerNorm(embed_dim)
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * num_sequences, embed_dim * 2),
            nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
        )
        self.out_dim = embed_dim // 2

    def forward(self, instances):
        if instances.shape[0] < self.num_sequences:
            pad = torch.zeros(
                self.num_sequences - instances.shape[0],
                instances.shape[1], device=instances.device
            )
            instances = torch.cat([instances, pad], dim=0)
        x = self.norm(instances[:self.num_sequences])
        x = F.normalize(x, dim=1)
        weights = torch.softmax(self.seq_weights, dim=0)
        x = x * weights.unsqueeze(-1)
        x = x.reshape(1, -1)
        out = self.fusion(x)
        return out, torch.ones(instances.shape[0], device=instances.device) / instances.shape[0]

class PatientLevelFusion(nn.Module):
    def __init__(self, embed_dim=512, num_sequences=3):
        super().__init__()
        self.num_sequences = num_sequences
        self.norm = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads=8, dropout=0.1, batch_first=True
        )
        self.attn_norm = nn.LayerNorm(embed_dim)
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * num_sequences, embed_dim * 2),
            nn.LayerNorm(embed_dim * 2),
            nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(), nn.Dropout(0.1),
        )
        self.out_dim = embed_dim

    def forward(self, instances):
        if instances.shape[0] < self.num_sequences:
            pad = torch.zeros(
                self.num_sequences - instances.shape[0],
                instances.shape[1], device=instances.device
            )
            instances = torch.cat([instances, pad], dim=0)

        x = self.norm(instances[:self.num_sequences]).unsqueeze(0)
        attn_out, _ = self.attn(x, x, x)
        x = self.attn_norm(x + attn_out)
        x = x.reshape(1, -1)
        out = self.fusion(x)
        return out, torch.ones(instances.shape[0], device=instances.device) / instances.shape[0]

class BertClassifier(nn.Module):
    def __init__(self, dropout_p=0.5, pretrained_model=BERT_BASE_PATH):
        super(BertClassifier, self).__init__()
        self.bert = BertModel.from_pretrained(pretrained_model)
        self.dropout = nn.Dropout(dropout_p)
        self.linear = nn.Linear(768, 2, bias=True)

    def forward(self, input_id, mask):
        out = self.bert(input_ids=input_id, attention_mask=mask, return_dict=False)[1]
        out = self.dropout(out)
        out = self.linear(out)
        return out

class Stage1SliceEncoder(nn.Module):
    def __init__(self, embed_dim=512, dropout_rate=0.25):
        super().__init__()
        self.embed_dim = embed_dim

        base_resnet = resnet50(weights=None)
        state_dict = torch.load(
            'path/to/resnet50_weights.pth',
            map_location='cpu'
        )
        base_resnet.load_state_dict(state_dict)
        self.visual = nn.Sequential(
            base_resnet.conv1, base_resnet.bn1, base_resnet.relu, base_resnet.maxpool,
            base_resnet.layer1, base_resnet.layer2, base_resnet.layer3,
            base_resnet.layer4, base_resnet.avgpool
        )
        self.feature_mapper = nn.Sequential(
            nn.Flatten(1), nn.Dropout(p=dropout_rate),
            nn.Linear(2048, embed_dim), nn.ReLU(),
        )
        self.classifier = nn.Linear(embed_dim, 2)

    def encode_image(self, image):
        return self.feature_mapper(self.visual(image))

    def forward(self, image):
        features = self.encode_image(image)
        return features, self.classifier(features)

class Stage2SequenceFusion(nn.Module):
    def __init__(self, embed_dim=512, frozen_bert=False, dropout_rate=0.4,
                 stage1_encoders=None, training_mode=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.training_mode = training_mode
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        if stage1_encoders is None:
            raise ValueError("必须提供 stage1_encoders")

        if isinstance(stage1_encoders, dict):
            self.stage1_encoders = nn.ModuleDict({str(k): v for k, v in stage1_encoders.items()})
            self.sequence_ids = sorted(stage1_encoders.keys(), key=lambda x: str(x))
        else:
            self.stage1_encoders = nn.ModuleList(stage1_encoders)
            self.sequence_ids = list(range(len(stage1_encoders)))

        for encoder in self.get_all_encoders():
            encoder.eval()
            for param in encoder.parameters():
                param.requires_grad = False

        rrt_k_map = {'T1': 7, 'T1C': 7, 'T2': 15}
        self.sequence_rrt_mils = nn.ModuleList([
            RRTMILFeat(input_dim=embed_dim, mlp_dim=embed_dim,
                       epeg_k=rrt_k_map.get(str(seq_id), 15), crmsa_k=3)
            for seq_id in self.sequence_ids
        ])
        self.seq_id_to_idx = {str(seq_id): idx for idx, seq_id in enumerate(self.sequence_ids)}

        self.frozen_bert = frozen_bert
        if training_mode:
            if frozen_bert:
                self.bert_classifier = BertClassifier()
                self.bert_classifier.load_state_dict(torch.load(pretrained_bert, weights_only=True))
                for param in self.bert_classifier.parameters():
                    param.requires_grad = False
            else:
                self.bert = BertModel.from_pretrained(BERT_BASE_PATH)
                self.text_classifier = nn.Linear(768, 2)

            self.text_projection = nn.Sequential(
                nn.Linear(768, embed_dim), nn.LayerNorm(embed_dim)
            )

        self.sequence_dropout = nn.Dropout(p=dropout_rate)
        self.sequence_classifier = nn.Linear(embed_dim, 2)

    def get_all_encoders(self):
        if isinstance(self.stage1_encoders, nn.ModuleDict):
            return self.stage1_encoders.values()
        return self.stage1_encoders

    def get_encoder_by_seq_id(self, seq_id):
        seq_id_str = str(seq_id)
        if isinstance(self.stage1_encoders, nn.ModuleDict):
            if seq_id_str in self.stage1_encoders:
                return self.stage1_encoders[seq_id_str]
            return self.stage1_encoders[str(self.sequence_ids[0])]
        idx = int(seq_id_str) if seq_id_str.isdigit() else 0
        return self.stage1_encoders[min(idx, len(self.stage1_encoders) - 1)]

    def get_rrt_mil_by_seq_id(self, seq_id):
        seq_id_str = str(seq_id)
        idx = self.seq_id_to_idx.get(seq_id_str, 0)
        return self.sequence_rrt_mils[idx]

    def encode_text_features(self, text, mask):
        if not self.training_mode:
            return None, None
        if self.frozen_bert:
            with torch.no_grad():
                features = self.bert_classifier.bert(input_ids=text, attention_mask=mask, return_dict=False)[1]
        else:
            features = self.bert(input_ids=text, attention_mask=mask, return_dict=False)[1]
        text_proj = self.text_projection(features)
        return features, text_proj

    def forward(self, slice_images_list, input_ids=None, attention_mask=None, sequence_id=None):
        if sequence_id is None:
            sequence_id = self.sequence_ids[0]

        encoder = self.get_encoder_by_seq_id(sequence_id)
        encoder.eval()
        rrt_mil = self.get_rrt_mil_by_seq_id(sequence_id)

        num_slices = slice_images_list.shape[0]
        slice_features_list = []
        with torch.no_grad():
            for i in range(num_slices):
                feat, _ = encoder(slice_images_list[i:i + 1])
                slice_features_list.append(feat)

        slice_features = torch.stack(slice_features_list, dim=1)
        sequence_vec, _ = rrt_mil(slice_features)

        sequence_vec = self.sequence_dropout(sequence_vec)
        img_logits = self.sequence_classifier(sequence_vec)

        if not self.training_mode or input_ids is None:
            return sequence_vec, None, None, img_logits, None

        text_features, text_proj = self.encode_text_features(input_ids, attention_mask)

        if self.frozen_bert:
            with torch.no_grad():
                txt_logits = self.bert_classifier(input_ids, attention_mask)
        else:
            txt_logits = self.text_classifier(text_features)

        return sequence_vec, text_features, text_proj, img_logits, txt_logits

class Stage2StudentFusion(nn.Module):
    def __init__(self, embed_dim=512, dropout_rate=0.25, stage1_encoders=None):
        super().__init__()
        self.embed_dim = embed_dim

        if stage1_encoders is None:
            raise ValueError("必须提供 stage1_encoders")

        if isinstance(stage1_encoders, dict):
            self.stage1_encoders = nn.ModuleDict({str(k): v for k, v in stage1_encoders.items()})
            self.sequence_ids = sorted(stage1_encoders.keys(), key=lambda x: str(x))
        else:
            self.stage1_encoders = nn.ModuleList(stage1_encoders)
            self.sequence_ids = list(range(len(stage1_encoders)))

        for enc in self._all_encoders():
            enc.eval()
            for p in enc.parameters():
                p.requires_grad = False

        rrt_k_map = {'T1': 7, 'T1C': 7, 'T2': 15}
        self.sequence_rrt_mils = nn.ModuleList([
            RRTMILFeat(input_dim=embed_dim, mlp_dim=embed_dim,
                       epeg_k=rrt_k_map.get(str(seq_id), 15), crmsa_k=3)
            for seq_id in self.sequence_ids
        ])
        self.seq_id_to_idx = {str(sid): i for i, sid in enumerate(self.sequence_ids)}

        self.sequence_dropout = nn.Dropout(p=dropout_rate)
        self.sequence_classifier = nn.Linear(embed_dim, 2)

    def _all_encoders(self):
        if isinstance(self.stage1_encoders, nn.ModuleDict):
            return self.stage1_encoders.values()
        return self.stage1_encoders

    def _get_encoder(self, seq_id):
        sid = str(seq_id)
        if isinstance(self.stage1_encoders, nn.ModuleDict):
            if sid in self.stage1_encoders:
                return self.stage1_encoders[sid]
            else:
                return list(self.stage1_encoders.values())[0]

        idx = int(sid) if sid.isdigit() else 0
        return self.stage1_encoders[min(idx, len(self.stage1_encoders) - 1)]

    def _get_rrt(self, seq_id):
        sid = str(seq_id)
        return self.sequence_rrt_mils[self.seq_id_to_idx.get(sid, 0)]

    def forward(self, slice_images_list, sequence_id=None):
        if sequence_id is None:
            sequence_id = self.sequence_ids[0]

        encoder = self._get_encoder(sequence_id)
        encoder.eval()
        rrt_mil = self._get_rrt(sequence_id)

        num_slices = slice_images_list.shape[0]
        feats = []
        with torch.no_grad():
            for i in range(num_slices):
                f, _ = encoder(slice_images_list[i:i + 1])
                feats.append(f)

        slice_features = torch.stack(feats, dim=1)  # [1, N, D]
        seq_vec, _ = rrt_mil(slice_features)         # [1, D]
        img_logits = self.sequence_classifier(self.sequence_dropout(seq_vec))
        return seq_vec, img_logits

    def init_from_teacher(self, teacher: Stage2SequenceFusion):
        with torch.no_grad():
            for i, t_rrt in enumerate(teacher.sequence_rrt_mils):
                if i < len(self.sequence_rrt_mils):
                    self.sequence_rrt_mils[i].load_state_dict(t_rrt.state_dict())
            self.sequence_classifier.load_state_dict(
                teacher.sequence_classifier.state_dict()
            )

class CrossAttention(nn.Module):
    def __init__(self, text_dim=768, image_dim=512, embed_dim=512, num_heads=8, dropout=0.0):
        super().__init__()
        self.text_proj = nn.Sequential(nn.Linear(text_dim, embed_dim), nn.LayerNorm(embed_dim))
        self.image_proj = nn.Sequential(nn.Linear(image_dim, embed_dim), nn.LayerNorm(embed_dim))
        self.image_to_text_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_i = nn.LayerNorm(embed_dim)

    def forward(self, text_features, image_features):
        if text_features.dim() == 2:
            text_features = text_features.unsqueeze(1)
        if image_features.dim() == 2:
            image_features = image_features.unsqueeze(1)

        text_p = self.text_proj(text_features)
        image_p = self.image_proj(image_features)

        image_enhanced, _ = self.image_to_text_attn(query=image_p, key=text_p, value=text_p)
        image_enhanced = self.norm_i(image_p + image_enhanced)
        return image_enhanced[:, 0, :]

class AttentionBasedMIL(nn.Module):
    def __init__(self, embed_dim=512):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, 128), nn.Tanh(),
            nn.Linear(128, 1), nn.Softmax(dim=0)
        )

    def forward(self, instances):
        weights = self.attention(instances).squeeze(1)  # [N]
        aggregated = torch.sum(instances * weights.unsqueeze(-1), dim=0, keepdim=True)
        return aggregated, weights

class Stage3Teacher(nn.Module):
    """
    Stage 3 Teacher: 图像ABMIL + BERT文本交叉注意力 + 3维临床特征(age/ca125/he4)
    已移除 10 维结构化报告特征
    """
    def __init__(self, embed_dim=512, text_dim=768, frozen_bert=True,
                 clinical_dim=3, clin_embed_dim=128):
        super().__init__()
        self.embed_dim = embed_dim
        self.clin_embed_dim = clin_embed_dim


        self.bert = BertModel.from_pretrained(BERT_BASE_PATH)
        if frozen_bert:
            for p in self.bert.parameters():
                p.requires_grad = False

        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, embed_dim), nn.LayerNorm(embed_dim)
        )

        self.cross_attn = CrossAttention(
            text_dim=embed_dim, image_dim=embed_dim, embed_dim=embed_dim
        )


        self.seq_fusion = AttentionBasedMIL(embed_dim=embed_dim)
        self.dropout = nn.Dropout(p=0.25)


        self.clinical_bn = nn.LayerNorm(clinical_dim)
        self.clinical_mlp = nn.Sequential(
            nn.Linear(clinical_dim, 64),
            nn.ReLU(),
            nn.Dropout(p=0.25),
            nn.Linear(64, clin_embed_dim),
            nn.LayerNorm(clin_embed_dim)
        )

        self.final_classifier = nn.Linear(embed_dim + clin_embed_dim, 2)

    def encode_text(self, input_ids, attention_mask):
        with torch.set_grad_enabled(next(self.bert.parameters()).requires_grad):
            cls_feat = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=False
            )[1]
            return self.text_proj(cls_feat)

    def forward(self, sequence_features, clinical_features, input_ids, attention_mask):
        """
        Args:
            sequence_features: [M, embed_dim]
            clinical_features: [1, 3] age/ca125/he4
            input_ids, attention_mask: BERT 文本输入
        """
        M = sequence_features.shape[0]

        text_feat = self.encode_text(input_ids, attention_mask)
        text_expanded = text_feat.expand(M, -1)
        enhanced_features = self.cross_attn(text_expanded, sequence_features)

        patient_vec, instance_weights = self.seq_fusion(enhanced_features)
        patient_vec = self.dropout(patient_vec)


        if clinical_features is not None:
            if clinical_features.dim() == 1:
                clinical_features = clinical_features.unsqueeze(0)
            cf = self.clinical_bn(clinical_features[:, :3])
            clinical_emb = self.clinical_mlp(cf)
        else:
            clinical_emb = torch.zeros(
                patient_vec.shape[0], self.clin_embed_dim, device=patient_vec.device
            )

        fused = torch.cat([patient_vec, clinical_emb], dim=1)
        patient_logits = self.final_classifier(fused)

        return patient_logits, instance_weights


class Stage3PatientLevel(nn.Module):
    """
    Stage 3 Student: 图像ABMIL + 3维临床特征(age/ca125/he4)
    训练时通过 KD 从 Stage3Teacher 学习；测试时无需文本
    已移除 10 维结构化报告特征
    """
    def __init__(self, embed_dim=512, text_dim=768, training_mode=True,
                 clinical_dim=3, clin_embed_dim=128):
        super().__init__()
        self.embed_dim = embed_dim
        self.clin_embed_dim = clin_embed_dim
        self.training_mode = training_mode
        self.dropout = nn.Dropout(p=0.25)
        self.seq_fusion = AttentionBasedMIL(embed_dim=embed_dim)


        self.clinical_bn = nn.LayerNorm(clinical_dim)
        self.clinical_mlp = nn.Sequential(
            nn.Linear(clinical_dim, 64),
            nn.ReLU(),
            nn.Dropout(p=0.25),
            nn.Linear(64, clin_embed_dim),
            nn.LayerNorm(clin_embed_dim)
        )

        self.final_classifier = nn.Linear(embed_dim + clin_embed_dim, 2)

    def forward(self, sequence_features, clinical_features=None, text_features=None):
        """
        Args:
            sequence_features: [M, embed_dim]
            clinical_features: [1, 3] age/ca125/he4
            text_features: 推理时不使用，接口兼容保留
        """
        patient_vec, instance_weights = self.seq_fusion(sequence_features)
        patient_vec = self.dropout(patient_vec)


        if clinical_features is not None:
            if clinical_features.dim() == 1:
                clinical_features = clinical_features.unsqueeze(0)
            cf = self.clinical_bn(clinical_features)
            clinical_emb = self.clinical_mlp(cf)
        else:
            clinical_emb = torch.zeros(
                patient_vec.shape[0], self.clin_embed_dim, device=patient_vec.device
            )

        fused = torch.cat([patient_vec, clinical_emb], dim=1)
        patient_logits = self.final_classifier(fused)

        return patient_logits, instance_weights

    def init_from_teacher(self, teacher: nn.Module):
        """
        从训练好的 Stage3Teacher 热启动初始化 Student
        """
        try:
            with torch.no_grad():

                if hasattr(self, 'seq_fusion') and hasattr(teacher, 'seq_fusion'):
                    self.seq_fusion.load_state_dict(teacher.seq_fusion.state_dict())


                if hasattr(self, 'clinical_bn') and hasattr(teacher, 'clinical_bn'):
                    self.clinical_bn.load_state_dict(teacher.clinical_bn.state_dict())
                if hasattr(self, 'clinical_mlp') and hasattr(teacher, 'clinical_mlp'):
                    self.clinical_mlp.load_state_dict(teacher.clinical_mlp.state_dict())


                if hasattr(self, 'final_classifier') and hasattr(teacher, 'final_classifier'):
                    self.final_classifier.load_state_dict(teacher.final_classifier.state_dict())

        except Exception as e:
            pass

class ImageDataset(dataset.Dataset):
    def __init__(self, image_root, data_path, transform=None, balance=False,
                 merge=False, binary=False, transform_txt=False, sub_center=None,
                 patient_mode=False, sub_mode=None, text_path=None, stage='stage1',
                 sequence_filter=None, clinical_stats=None
                 ):
        self.image_root = image_root
        self.data_path = data_path
        self.sub_mode = sub_mode
        self.sub_center = sub_center
        self.merge = merge
        self.transform_txt = transform_txt
        self.text_path = text_path
        self.balance = balance
        self.transform = transform
        self.binary = binary
        self.patient_mode = patient_mode
        self.stage = stage
        self.sequence_filter = sequence_filter
        self.clinical_stats = clinical_stats

        data_df = pd.read_excel(data_path)
        required_cols = ['img_path', 'label', 'cc', 'sequence_id']
        assert all(col in data_df.columns for col in required_cols), \
            f"Excel缺少必要列。需要: {required_cols},实际有: {list(data_df.columns)}"

        data_df = data_df.dropna(subset=['img_path', 'label', 'cc', 'sequence_id'])
        data_df['label'] = pd.to_numeric(data_df['label'], errors='coerce')
        data_df = data_df.dropna(subset=['label'])
        data_df['label'] = data_df['label'].astype(int)
        data_df['cc'] = data_df['cc'].astype(str)
        data_df['sequence_id'] = data_df['sequence_id'].astype(str)
        data_df['img_path'] = data_df['img_path'].astype(str)

        self.data_df = data_df
        self.data_list = data_df[['img_path', 'label', 'cc', 'sequence_id']].values.tolist()

        self.has_clinical = all(c in data_df.columns for c in ['age', 'ca125', 'he4'])
        self.clinical_dict = {}
        if self.has_clinical:
            self._build_clinical_dict(data_df)

        pretrained_model = BERT_BASE_PATH
        if text_path is not None:
            self.text_dict = self.read_txt()
            try:
                self.tokenizer = BertTokenizer.from_pretrained(pretrained_model)
            except Exception:
                self.tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
        else:
            self.text_dict = None
            self.tokenizer = None

        if self.sub_mode is not None:
            if isinstance(self.sub_mode, str):
                self.sub_mode = [self.sub_mode]
            self.data_list = [it for it in self.data_list if any(s in it[0] for s in self.sub_mode)]

        if self.sub_center is not None:
            if isinstance(self.sub_center, str):
                self.sub_center = [self.sub_center]
            self.data_list = [it for it in self.data_list
                              if any(s in str(it[2]) for s in self.sub_center)]

        if self.sequence_filter is not None and stage == 'stage1':
            self.data_list = [it for it in self.data_list
                              if str(it[3]) == str(self.sequence_filter)]

        if self.binary:
            self.label_names = ('良性', '恶性')
            for i in range(len(self.data_list)):
                img_path, label, cc, seq_id = self.data_list[i]
                self.data_list[i][1] = 1 if int(label) >= 1 else 0

        if patient_mode:
            if stage == 'stage2':
                self.data_list = self.make_sequence_level()
            elif stage == 'stage3':
                self.patient_dict = self.make_patient_level()
                self.patient_list = list(self.patient_dict.keys())

        if balance and patient_mode:
            if stage == 'stage2':
                self.data_list = self.balance_data()
            elif stage == 'stage3':
                self.balance_patients()


    @staticmethod
    def _split_parts(p):
        p = os.path.normpath(str(p))
        return p.split(os.sep)

    def _build_clinical_dict(self, data_df):
        for _, row in data_df.iterrows():
            try:
                parts = self._split_parts(str(row['img_path']))
                if len(parts) < 3:
                    continue
                pk = (parts[-2], parts[-3])
                if pk in self.clinical_dict:
                    continue
                age, ca125, he4 = row['age'], row['ca125'], row['he4']

                self.clinical_dict[pk] = [
                    float(age) if not pd.isna(age) else np.nan,
                    float(ca125) if not pd.isna(ca125) else np.nan,
                    float(he4) if not pd.isna(he4) else np.nan,
                ]
            except Exception:
                continue

    def _minmax_normalize(self, value, key):
        if self.clinical_stats is None or key not in self.clinical_stats:
            return float(value)
        mn = self.clinical_stats[key]['min']
        mx = self.clinical_stats[key]['max']
        if mx == mn:
            return 0.0
        return float(np.clip((value - mn) / (mx - mn), 0.0, 1.0))

    def _get_clinical_tensor(self, patient_key):


        clinical_keys = ['age', 'ca125', 'he4']
        if self.has_clinical and patient_key in self.clinical_dict:
            cf = self.clinical_dict[patient_key]
            vals = []
            for raw_v, key in zip(cf, clinical_keys):
                if pd.isna(raw_v):
                    vals.append(-1.0)
                elif self.clinical_stats is not None:
                    vals.append(self._minmax_normalize(raw_v, key))
                elif key == 'age':
                    vals.append(raw_v / 100.0)
                else:
                    vals.append(float(np.log1p(max(raw_v, 0.0))))
            return torch.tensor(vals, dtype=torch.float)
        return torch.tensor([-1.0, -1.0, -1.0], dtype=torch.float)

    @staticmethod
    def _to_pil_uint8(image_np: np.ndarray) -> Image.Image:
        arr = image_np.astype(np.float32)
        if np.isnan(arr).any():
            arr = np.nan_to_num(arr, nan=0.0)
        vmin, vmax = float(arr.min()), float(arr.max())
        if vmax > vmin:
            arr = (arr - vmin) / (vmax - vmin) * 255.0
        else:
            arr = np.zeros_like(arr)
        arr = arr.clip(0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        return Image.fromarray(arr)

    def make_sequence_level(self):
        sequence_dict = {}
        for item in self.data_list:
            img_path, label, cc, seq_id = item
            parts = self._split_parts(img_path)
            patient_name = parts[-2]
            category = parts[-3]
            sequence_key = (patient_name, category, seq_id)
            sequence_dict.setdefault(sequence_key, []).append(item)
        return list(sequence_dict.values())

    def make_patient_level(self):
        patient_dict = {}
        for item in self.data_list:
            img_path, label, cc, seq_id = item
            parts = self._split_parts(img_path)
            patient_name = parts[-2]
            category = parts[-3]
            patient_key = (patient_name, category)
            if patient_key not in patient_dict:
                patient_dict[patient_key] = {}
            patient_dict[patient_key].setdefault(seq_id, []).append(item)
        return patient_dict

    def read_txt(self):
        data = pd.read_excel(self.text_path)
        data_dict = {}
        assert 'path' in data.columns and 'text' in data.columns
        for pp, txt in zip(data['path'], data['text']):
            parts = self._split_parts(pp)
            if len(parts) >= 2:
                patient_level_key = f"{parts[-3]}/{parts[-2]}"
                data_dict[patient_level_key] = txt
        return data_dict

    @staticmethod
    def tsf_txt(txt):
        if not isinstance(txt, str):
            txt = str(txt)
        del_p = 0.3
        text_list = re.split(r'[,,:,;,。]', txt)
        text_list = [s for s in text_list if s]
        temp_txt = ''
        for dd in text_list:
            if random.uniform(0, 1) > del_p:
                temp_txt += dd + '。'
        txt = temp_txt if temp_txt else txt
        if random.uniform(0, 1) < 0.3:
            text_list = re.split(r'[,,:,;,。]', txt)
            text_list = [s for s in text_list if s]
            if len(text_list) > 1:
                random.shuffle(text_list)
                txt = ''.join(d + '。' for d in text_list)
        return txt

    def balance_data(self):
        class_dict = {}
        for item in self.data_list:
            label = item[0][1] if (self.patient_mode and self.stage == 'stage2'
                                   and isinstance(item[0], (list, tuple))) else item[1]
            class_dict.setdefault(int(label), []).append(item)
        num = max(len(v) for v in class_dict.values()) if class_dict else 0
        all_list = []
        for items in class_dict.values():
            random.shuffle(items)
            all_list.extend((items * (num // len(items) + 1))[:num])
        return all_list

    def balance_patients(self):
        assert self.stage == 'stage3' and self.patient_mode
        buckets = {}
        for pk in self.patient_list:
            seqs = self.patient_dict[pk]
            if not seqs:
                continue
            first_seq = next(iter(seqs.values()))
            if not first_seq:
                continue
            label = int(first_seq[0][1])
            buckets.setdefault(label, []).append(pk)
        if not buckets:
            return
        target = max(len(v) for v in buckets.values())
        balanced = []
        for lst in buckets.values():
            random.shuffle(lst)
            need = target - len(lst)
            if need > 0 and lst:
                lst = lst + (lst * (need // len(lst) + 1))[:need]
            balanced.extend(lst)
        self.patient_list = balanced

    def statistic(self):
        if self.stage == 'stage3' and self.patient_mode:
            allclasses = {}
            for seqs in getattr(self, 'patient_dict', {}).values():
                if not seqs:
                    continue
                first_seq = next(iter(seqs.values()))
                if not first_seq:
                    continue
                label = int(first_seq[0][1])
                allclasses[label] = allclasses.get(label, 0) + 1
            return allclasses
        if self.stage == 'stage2' and self.patient_mode:
            allclasses = {}
            for seq_items in self.data_list:
                if not seq_items:
                    continue
                label = int(seq_items[0][1])
                allclasses[label] = allclasses.get(label, 0) + 1
            return allclasses
        allclasses = {}
        for item in self.data_list:
            label = int(item[1])
            allclasses[label] = allclasses.get(label, 0) + 1
        return allclasses

    def __len__(self):
        if self.stage == 'stage3' and self.patient_mode:
            return len(getattr(self, 'patient_list', []))
        return len(self.data_list)

    def __getitem__(self, item):
        if self.stage == 'stage1':
            img_path, label_val, cc, seq_id = self.data_list[item]
            full_img_path = os.path.join(self.image_root, img_path)
            if full_img_path.lower().endswith(('.tif', '.tiff')):
                image_np = tifffile.imread(full_img_path)
                if image_np.ndim == 3 and image_np.shape[0] < 5:
                    image_np = image_np.transpose(1, 2, 0)
                image = self._to_pil_uint8(image_np)
            else:
                image = Image.open(full_img_path).convert('RGB')
            if self.transform is not None:
                image = self.transform(image)
            if self.text_path is not None:
                key_parts = self._split_parts(img_path)
                key = os.path.join(*key_parts[:-1]).replace('\\', '/')
                txt = self.text_dict.get(key, '内容缺少')
                if self.transform_txt:
                    txt = self.tsf_txt(txt)
                token = self.tokenizer(txt, padding='max_length', max_length=512,
                                       truncation=True, return_tensors="pt")
                return image, int(label_val), img_path, token
            return image, int(label_val), img_path

        elif self.stage == 'stage2':
            seq_items = self.data_list[item]
            if not seq_items:
                raise ValueError("空序列")
            seq_items = sorted(seq_items,
                               key=lambda x: int(x[0].split('_')[-1].split('.')[0]))

            sequence_id = str(seq_items[0][3])
            images, labels, img_paths = [], [], []
            for dd in seq_items:
                img_path, label_val, cc, seq_id_item = dd
                full_img_path = os.path.join(self.image_root, img_path)
                if full_img_path.lower().endswith(('.tif', '.tiff')):
                    image_np = tifffile.imread(full_img_path)
                    if image_np.ndim == 3 and image_np.shape[0] < 5:
                        image_np = image_np.transpose(1, 2, 0)
                    image = self._to_pil_uint8(image_np)
                else:
                    image = Image.open(full_img_path).convert('RGB')
                if self.transform is not None:
                    image = self.transform(image)
                images.append(image)
                labels.append(int(label_val))
                img_paths.append(img_path)
            images = torch.stack(images)

            if self.text_path is not None:
                parts = self._split_parts(img_paths[0])
                text_key = f"{parts[-3]}/{parts[-2]}"
                txt = self.text_dict.get(text_key, '内容缺少')
                if self.transform_txt:
                    txt = self.tsf_txt(txt)
                token = self.tokenizer(txt, padding='max_length', max_length=512,
                                       truncation=True, return_tensors="pt")
                return images, int(labels[0]), img_paths, token, sequence_id
            return images, int(labels[0]), img_paths, None, sequence_id

        elif self.stage == 'stage3':
            patient_key = self.patient_list[item]
            sequences_data = self.patient_dict[patient_key]
            all_sequence_images = []
            all_sequence_texts = []
            all_sequence_ids = []
            patient_label = None

            patient_text = '内容缺少'
            if self.text_path is not None:
                category, patient_name = patient_key[1], patient_key[0]
                text_key = f"{category}/{patient_name}"
                patient_text = self.text_dict.get(text_key, '内容缺少')

            for seq_id in sorted(sequences_data.keys()):
                seq_items = sequences_data[seq_id]
                if not seq_items:
                    continue


                seq_items = sorted(seq_items,
                                   key=lambda x: int(re.search(r'\d+', os.path.basename(x[0])).group()))
                images = []
                for dd in seq_items:
                    img_path, label_val, cc, _ = dd
                    if patient_label is None:
                        patient_label = int(label_val)
                    full_img_path = os.path.join(self.image_root, img_path)
                    if full_img_path.lower().endswith(('.tif', '.tiff')):
                        image_np = tifffile.imread(full_img_path)
                        if image_np.ndim == 3 and image_np.shape[0] < 5:
                            image_np = image_np.transpose(1, 2, 0)
                        image = self._to_pil_uint8(image_np)
                    else:
                        image = Image.open(full_img_path).convert('RGB')
                    if self.transform is not None:
                        image = self.transform(image)
                    images.append(image)
                if images:
                    all_sequence_images.append(torch.stack(images))
                    all_sequence_ids.append(str(seq_id))
                    if self.text_path is not None:
                        txt_to_use = patient_text
                        if self.transform_txt:
                            txt_to_use = self.tsf_txt(patient_text)
                        all_sequence_texts.append(txt_to_use)

            if not all_sequence_images:
                raise ValueError(f"患者 {patient_key} 没有任何有效序列")

            patient_id = f"{patient_key[1]}_{patient_key[0]}"
            clinical_tensor = self._get_clinical_tensor(patient_key)

            if self.text_path is not None and all_sequence_texts:
                tokens = self.tokenizer(
                    all_sequence_texts, padding='max_length', max_length=512,
                    truncation=True, return_tensors="pt"
                )
                return (all_sequence_images, int(patient_label), patient_id,
                        tokens, all_sequence_ids, clinical_tensor)

            return (all_sequence_images, int(patient_label), patient_id,
                    None, all_sequence_ids, clinical_tensor)
