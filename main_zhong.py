import os


import random
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
import torchvision.transforms as tsf
from collections import Counter
import pandas as pd
from sklearn.metrics import roc_auc_score

from myclip_zhong import (
    Stage1SliceEncoder,
    Stage2SequenceFusion,
    Stage2StudentFusion,
    Stage3PatientLevel,
    Stage3Teacher,
    ImageDataset
)
from eval_zhong import (
    eval_stage1,
    eval_stage2_modified,
    eval_stage2_student,
    eval_stage3_student,
    save_stage3_results
)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, labels):
        ce = F.cross_entropy(logits, labels, reduction='none')
        pt = torch.exp(-ce)
        alpha_t = torch.where(labels == 1,
                              torch.tensor(self.alpha).to(logits.device),
                              torch.tensor(1 - self.alpha).to(logits.device))
        focal_loss = alpha_t * (1 - pt) ** self.gamma * ce
        return focal_loss.mean()


class LabelSmoothingFocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, smoothing=0.1):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smoothing = smoothing

    def forward(self, logits, labels):
        n_classes = logits.size(1)
        smooth_labels = torch.zeros_like(logits).scatter_(
            1, labels.unsqueeze(1), 1.0
        )
        smooth_labels = smooth_labels * (1 - self.smoothing) + \
                        self.smoothing / n_classes

        log_prob = F.log_softmax(logits, dim=1)
        ce = -(smooth_labels * log_prob).sum(dim=1)
        pt = torch.exp(-F.cross_entropy(logits, labels, reduction='none'))
        alpha_t = torch.where(labels == 1,
                              torch.tensor(self.alpha).to(logits.device),
                              torch.tensor(1 - self.alpha).to(logits.device))
        return (alpha_t * (1 - pt) ** self.gamma * ce).mean()


def get_available_sequences(data_path, sub_centers):
    data_df = pd.read_excel(data_path)
    data_df = data_df.dropna(subset=['sequence_id'])
    data_df['sequence_id'] = data_df['sequence_id'].astype(str)
    data_df['cc'] = data_df['cc'].astype(str)
    if sub_centers is not None:
        data_df = data_df[data_df['cc'].isin(sub_centers)]
    unique_seq_ids = sorted(data_df['sequence_id'].unique())
    for seq_id in unique_seq_ids:
        count = len(data_df[data_df['sequence_id'] == seq_id])
    return unique_seq_ids


def compute_clinical_stats(data_path, sub_train):
    """
    从训练集计算 age、CA125、HE4 的 min/max，供 Min-Max 归一化使用。
    """
    df = pd.read_excel(data_path)
    df['cc'] = df['cc'].astype(str)
    train_df = df[df['cc'].isin(sub_train)]

    stats = {}
    for col in ['age', 'ca125', 'he4']:
        if col in train_df.columns:
            vals = pd.to_numeric(train_df[col], errors='coerce').dropna()
            mn, mx = float(vals.min()), float(vals.max())
            stats[col] = {'min': mn, 'max': mx}
        else:
            stats[col] = {'min': 0.0, 'max': 1.0}
    return stats


def collate_fn_stage2(batch):
    images_list, labels_list, paths_list, tokens_list, seq_ids_list = [], [], [], [], []
    for item in batch:
        images, label, paths, tokens, seq_id = item
        images_list.append(images)
        labels_list.append(label)
        paths_list.append(paths)
        tokens_list.append(tokens)
        seq_ids_list.append(seq_id)

    labels = torch.tensor(labels_list)
    if tokens_list[0] is not None:
        tokens_merged = {}
        for key in tokens_list[0].keys():
            tokens_merged[key] = torch.cat([t[key] for t in tokens_list], dim=0)
        tokens = tokens_merged
    else:
        tokens = None

    return images_list, labels, paths_list, tokens, seq_ids_list


def collate_fn_stage3(batch):
    """
    Stage3 batch 整理函数。
    每个样本为6元素元组:
      (all_sequence_images, label, patient_id, tokens, seq_ids, clinical_tensor)
    返回:
      sequences_list, labels, patient_ids_list, tokens, seq_ids_list,
      clinical_features: Tensor [B, 3]  (age, ca125, he4)
    """
    sequences_list, labels_list, patient_ids_list, tokens_list, seq_ids_list, clinical_list = \
        [], [], [], [], [], []

    for sequences, label, patient_id, tokens, seq_ids, clinical in batch:
        sequences_list.append(sequences)
        labels_list.append(label)
        patient_ids_list.append(patient_id)
        tokens_list.append(tokens)
        seq_ids_list.append(seq_ids)
        clinical_list.append(clinical)  # Tensor [3]

    labels = torch.tensor(labels_list)

    if tokens_list[0] is not None:
        tokens_merged = {}
        for key in tokens_list[0].keys():
            token_list = [t[key] for t in tokens_list]
            tokens_merged[key] = token_list[0] if len(batch) == 1 else torch.cat(token_list, dim=0)
        tokens = tokens_merged
    else:
        tokens = None

    clinical_features = torch.stack(clinical_list, dim=0)  # [B, 3]

    return (sequences_list, labels, patient_ids_list,
            tokens, seq_ids_list, clinical_features)


def kd_kl_loss(student_logits, teacher_logits, temperature=4.0):
    s = F.log_softmax(student_logits / temperature, dim=1)
    t = F.softmax(teacher_logits / temperature, dim=1)
    return F.kl_div(s, t, reduction='batchmean') * (temperature ** 2)


def train_stage1_per_sequence(
        image_path, data_path, txt_path,
        sub_train, sub_val,
        train_tsf, val_tsf,
        epoch, batch_size, learning_rate,
        exp_name, result_path, fold,
        available_seq_ids
):
    num_sequences = len(available_seq_ids)

    sequence_models = {}

    for idx, seq_id in enumerate(available_seq_ids):

        slice_train_loader = DataLoader(
            ImageDataset(image_path, data_path, text_path=txt_path,
                         balance=True, transform=train_tsf, merge=True,
                         patient_mode=False, transform_txt=False,
                         sub_center=sub_train, binary=True,
                         stage='stage1', sequence_filter=str(seq_id)),
            batch_size=batch_size, shuffle=True, num_workers=8, drop_last=True
        )

        if len(slice_train_loader.dataset) == 0:
            continue

        model = Stage1SliceEncoder(embed_dim=512).cuda()
        loss_func = LabelSmoothingFocalLoss(alpha=0.75, gamma=2.0, smoothing=0.1).cuda()
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                lr=learning_rate, weight_decay=1e-5)
        scheduler_lr = lr_scheduler.CosineAnnealingLR(optimizer, epoch, eta_min=1e-8)

        fold_model_path_dir = os.path.join(result_path, f'fold_{fold + 1}_stage1_models')
        os.makedirs(fold_model_path_dir, exist_ok=True)
        best_model_path = os.path.join(fold_model_path_dir,
                                       f'{exp_name}_stage1_seq{seq_id}_best.pt')

        for num_epochs in range(epoch):
            model.train()
            epoch_loss = 0.0
            batch_count = 0

            for batch_idx, batch_data in enumerate(slice_train_loader):
                try:
                    if len(batch_data) == 5:
                        images, labels, paths, texts, _ = batch_data
                    elif len(batch_data) == 4:
                        images, labels, paths, texts = batch_data
                    elif len(batch_data) == 3:
                        images, labels, paths = batch_data
                    else:
                        continue
                    images = images.cuda()
                    labels = labels.cuda().long()
                    _, logits = model(images)
                    loss = loss_func(logits, labels)
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    epoch_loss += loss.item()
                    batch_count += 1
                except Exception as e:
                    continue

            if batch_count > 0:
                pass

            scheduler_lr.step()


        torch.save(model.state_dict(), best_model_path)

        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        sequence_models[seq_id] = model

    return sequence_models


def train_stage2_kd(
        stage1_models,
        image_path, data_path, txt_path,
        sub_train, sub_val,
        train_tsf, val_tsf,
        epoch, batch_size, learning_rate,
        exp_name, result_path, fold, clip_index,
        frozen_bert=False,
        kd_temperature=4.0,
        kd_alpha=0.5,
        kd_beta=0.1,
        student_epochs=None,
):
    if student_epochs is None:
        student_epochs = epoch


    for seq_id, m in stage1_models.items():
        m.eval()
        for p in m.parameters():
            p.requires_grad = False

    sequence_train_loader = DataLoader(
        ImageDataset(image_path, data_path, text_path=txt_path,
                     balance=True, transform=train_tsf, merge=True,
                     patient_mode=True, transform_txt=True,
                     sub_center=sub_train, binary=True, stage='stage2'),
        batch_size=batch_size, shuffle=True, num_workers=8,
        collate_fn=collate_fn_stage2
    )

    stage2_teacher = Stage2SequenceFusion(
        embed_dim=512, frozen_bert=frozen_bert,
        stage1_encoders=stage1_models, training_mode=True
    ).cuda()

    loss_func = LabelSmoothingFocalLoss(alpha=0.75, gamma=2.0, smoothing=0.1).cuda()

    text_params, other_params = [], []
    for name, param in stage2_teacher.named_parameters():
        if not param.requires_grad:
            continue
        if 'bert' in name or 'text_classifier' in name or 'text_projection' in name:
            text_params.append(param)
        else:
            other_params.append(param)

    if frozen_bert:
        optimizer_teacher = optim.AdamW(other_params, lr=learning_rate * 0.1, weight_decay=1e-4)
        scheduler_teacher = lr_scheduler.CosineAnnealingLR(optimizer_teacher, T_max=epoch, eta_min=1e-8)
    else:
        optimizer_img = optim.AdamW(other_params, lr=learning_rate * 0.1, weight_decay=1e-4)
        optimizer_txt = optim.AdamW(text_params, lr=1e-6, weight_decay=1e-4)
        scheduler_img = lr_scheduler.CosineAnnealingLR(optimizer_img, T_max=epoch, eta_min=1e-8)
        scheduler_txt = lr_scheduler.CosineAnnealingLR(optimizer_txt, T_max=epoch, eta_min=1e-7)

    teacher_model_path = os.path.join(result_path, f'{exp_name}_stage2_teacher_best.pt')

    for num_epochs in range(epoch):
        stage2_teacher.train()
        epoch_loss, batch_count = 0.0, 0
        epoch_train_preds, epoch_train_labels = [], []

        for batch_idx, batch_data in enumerate(sequence_train_loader):
            try:
                if len(batch_data) != 5:
                    continue
                images_list, labels, paths, texts, seq_ids = batch_data
                labels = labels.cuda().long() if isinstance(labels, torch.Tensor) else \
                    torch.tensor(labels).cuda().long()

                batch_img_logits, batch_seq_vecs, batch_text_proj = [], [], []
                batch_size_real = len(images_list)

                for i in range(batch_size_real):
                    seq_images = images_list[i].cuda()
                    seq_id = seq_ids[i]
                    if texts is None:
                        continue
                    input_ids = texts['input_ids'][i:i + 1].cuda()
                    attention_mask = texts['attention_mask'][i:i + 1].cuda()

                    seq_vec, _, text_proj, img_logits, _ = stage2_teacher(
                        seq_images, input_ids, attention_mask, sequence_id=seq_id
                    )
                    batch_img_logits.append(img_logits)
                    batch_seq_vecs.append(seq_vec)
                    batch_text_proj.append(text_proj)

                if not batch_img_logits:
                    continue

                img_logits = torch.cat(batch_img_logits, dim=0)
                seq_vecs = torch.cat(batch_seq_vecs, dim=0)
                text_proj = torch.cat(batch_text_proj, dim=0) if batch_text_proj[0] is not None else None

                epoch_train_preds.extend(
                    torch.softmax(img_logits, dim=1)[:, 1].detach().cpu().numpy()
                )
                epoch_train_labels.extend(labels.cpu().numpy())

                loss_img = loss_func(img_logits, labels)

                if text_proj is not None:
                    img_norm = F.normalize(seq_vecs, dim=1)
                    txt_norm = F.normalize(text_proj, dim=1)
                    logit_scale = stage2_teacher.logit_scale.exp()
                    clip_logits_per_img = logit_scale * img_norm @ txt_norm.t()
                    clip_logits_per_txt = clip_logits_per_img.t()
                    gt = torch.arange(batch_size_real, dtype=torch.long).cuda()
                    clip_loss_fn = nn.CrossEntropyLoss()
                    loss_clip = (clip_loss_fn(clip_logits_per_img, gt) +
                                 clip_loss_fn(clip_logits_per_txt, gt)) / 2
                    total_loss = loss_img + clip_index * loss_clip
                else:
                    total_loss = loss_img

                if frozen_bert:
                    optimizer_teacher.zero_grad()
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(stage2_teacher.parameters(), max_norm=1.0)
                    optimizer_teacher.step()
                else:
                    optimizer_img.zero_grad()
                    optimizer_txt.zero_grad()
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(stage2_teacher.parameters(), max_norm=1.0)
                    optimizer_img.step()
                    optimizer_txt.step()

                epoch_loss += total_loss.item()
                batch_count += 1

            except Exception as e:
                continue

        if batch_count > 0:
            avg_loss = epoch_loss / batch_count
            train_auc = roc_auc_score(epoch_train_labels, epoch_train_preds) \
                if len(np.unique(epoch_train_labels)) > 1 else 0.0
            lr_info = (f"LR: {optimizer_teacher.param_groups[0]['lr']:.2e}" if frozen_bert
                       else f"Img_LR: {optimizer_img.param_groups[0]['lr']:.2e}")

        if frozen_bert:
            scheduler_teacher.step()
        else:
            scheduler_img.step()
            scheduler_txt.step()


    torch.save(stage2_teacher.state_dict(), teacher_model_path)
    stage2_teacher.eval()
    for p in stage2_teacher.parameters():
        p.requires_grad = False


    stage2_student = Stage2StudentFusion(
        embed_dim=512, stage1_encoders=stage1_models
    ).cuda()
    stage2_student.init_from_teacher(stage2_teacher)

    optimizer_student = optim.AdamW(
        filter(lambda p: p.requires_grad, stage2_student.parameters()),
        lr=learning_rate * 0.1, weight_decay=1e-5
    )
    scheduler_student = lr_scheduler.CosineAnnealingLR(
        optimizer_student, T_max=student_epochs, eta_min=1e-8
    )

    student_model_path = os.path.join(result_path, f'{exp_name}_stage2_student_best.pt')

    for num_epochs in range(student_epochs):
        stage2_student.train()
        epoch_loss, batch_count = 0.0, 0
        epoch_preds, epoch_labels = [], []

        for batch_idx, batch_data in enumerate(sequence_train_loader):
            try:
                images_list, labels, paths, texts, seq_ids = batch_data
                labels = labels.cuda().long() if isinstance(labels, torch.Tensor) else torch.tensor(
                    labels).cuda().long()

                batch_size_real = len(images_list)
                s_logits_list, s_vecs_list = [], []
                t_logits_list, t_vecs_list = [], []

                for i in range(batch_size_real):
                    seq_images = images_list[i].cuda()
                    seq_id = seq_ids[i]

                    s_vec, s_logit = stage2_student(seq_images, sequence_id=seq_id)
                    s_logits_list.append(s_logit)
                    s_vecs_list.append(s_vec)

                    with torch.no_grad():
                        if texts is not None and texts['input_ids'] is not None:
                            input_ids = texts['input_ids'][i:i + 1].cuda()
                            attention_mask = texts['attention_mask'][i:i + 1].cuda()
                            t_vec, _, _, t_logit, _ = stage2_teacher(
                                seq_images, input_ids, attention_mask, sequence_id=seq_id
                            )
                        else:
                            t_vec, _, _, t_logit, _ = stage2_teacher(
                                seq_images, None, None, sequence_id=seq_id
                            )

                    t_logits_list.append(t_logit)
                    t_vecs_list.append(t_vec)

                s_logits = torch.cat(s_logits_list, dim=0)
                t_logits = torch.cat(t_logits_list, dim=0)
                s_vecs = torch.cat(s_vecs_list, dim=0)
                t_vecs = torch.cat(t_vecs_list, dim=0)

                epoch_preds.extend(torch.softmax(s_logits, dim=1)[:, 1].detach().cpu().numpy())
                epoch_labels.extend(labels.cpu().numpy())

                loss_ce = loss_func(s_logits, labels)
                loss_kd = kd_kl_loss(s_logits, t_logits, temperature=kd_temperature)
                loss_feat = F.mse_loss(s_vecs, t_vecs.detach())

                total_loss = ((1 - kd_alpha) * loss_ce +
                              kd_alpha * loss_kd +
                              kd_beta * loss_feat)
                optimizer_student.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(stage2_student.parameters(), max_norm=1.0)
                optimizer_student.step()

                epoch_loss += total_loss.item()
                batch_count += 1

            except Exception as e:
                continue

        if batch_count > 0:
            avg_loss = epoch_loss / batch_count
            train_auc = roc_auc_score(epoch_labels, epoch_preds) \
                if len(np.unique(epoch_labels)) > 1 else 0.0

        scheduler_student.step()


    torch.save(stage2_student.state_dict(), student_model_path)
    stage2_student.eval()
    for p in stage2_student.parameters():
        p.requires_grad = False


    return stage1_models, stage2_teacher, stage2_student


def train_stage3_kd(
        stage1_models, stage2_teacher, stage2_student,
        image_path, data_path, txt_path,
        sub_train, sub_val,
        train_tsf, val_tsf,
        epoch, batch_size, learning_rate,
        exp_name, result_path, fold,
        frozen_bert_teacher=True,
        kd_temperature=4.0,
        kd_gamma=0.5,
        teacher_epochs=None,
        student_epochs=None,
        clinical_stats=None,
):
    """
    Stage 3 知识蒸馏训练流程:
      Phase 1 ─ 训练 Stage3Teacher (图像ABMIL + 文本BERT + 3维临床特征)
      Phase 2 ─ 训练 Stage3Student (图像ABMIL + 3维临床特征, KD 从 Teacher 学习)
    """
    if teacher_epochs is None:
        teacher_epochs = epoch
    if student_epochs is None:
        student_epochs = epoch


    for p in stage2_student.parameters():
        p.requires_grad = False
    stage2_student.eval()
    if stage2_teacher is not None:
        for p in stage2_teacher.parameters():
            p.requires_grad = False


    patient_train_loader_text = DataLoader(
        ImageDataset(image_path, data_path, text_path=txt_path,
                     balance=True, transform=train_tsf, merge=True,
                     patient_mode=True, transform_txt=True,
                     sub_center=sub_train, binary=True, stage='stage3',
                     clinical_stats=clinical_stats),
        batch_size=1, shuffle=True, num_workers=8,
        collate_fn=collate_fn_stage3,
    )

    patient_val_loader = DataLoader(
        ImageDataset(image_path, data_path, text_path=txt_path,
                     balance=False, transform=val_tsf, merge=True,
                     patient_mode=True, transform_txt=False,
                     sub_center=sub_val, binary=True, stage='stage3',
                     clinical_stats=clinical_stats),
        batch_size=1, shuffle=False, num_workers=8,
        collate_fn=collate_fn_stage3
    )

    stage3_result_path = os.path.join(result_path, f'fold_{fold + 1}_stage3_results')
    os.makedirs(stage3_result_path, exist_ok=True)


    stage3_teacher = Stage3Teacher(
        embed_dim=512, text_dim=768, frozen_bert=frozen_bert_teacher,
        clinical_dim=3, clin_embed_dim=128
    ).cuda()

    loss_func = FocalLoss(alpha=0.75, gamma=2.0).cuda()
    optimizer_t3 = optim.AdamW(
        filter(lambda p: p.requires_grad, stage3_teacher.parameters()),
        lr=learning_rate * 0.1, weight_decay=3e-4
    )
    scheduler_t3 = lr_scheduler.CosineAnnealingLR(optimizer_t3, T_max=teacher_epochs, eta_min=1e-8)
    teacher3_model_path = os.path.join(
        stage3_result_path, f'{exp_name}_stage3_teacher_best.pt'
    )
    for num_epochs in range(teacher_epochs):
        stage2_student.eval()
        stage3_teacher.train()

        epoch_loss, batch_count = 0.0, 0
        epoch_preds, epoch_labels = [], []

        for batch_idx, batch_data in enumerate(patient_train_loader_text):
            try:
                if len(batch_data) != 6:
                    continue
                sequences_list, labels, patient_ids, texts, all_seq_ids, clinical_batch = batch_data
                sequences = sequences_list[0]
                seq_ids = all_seq_ids[0]

                labels_tensor = labels.cuda().long() if isinstance(labels, torch.Tensor) else \
                    torch.tensor([labels]).cuda().long()
                if labels_tensor.dim() == 0:
                    labels_tensor = labels_tensor.unsqueeze(0)

                clinical_feat = clinical_batch[0:1].cuda()  # [1, 3]


                sequence_features_list = []
                with torch.no_grad():
                    for seq_idx in range(len(sequences)):
                        seq_images = sequences[seq_idx].cuda()
                        seq_id = seq_ids[seq_idx]
                        seq_vec, _ = stage2_student(seq_images, sequence_id=seq_id)
                        sequence_features_list.append(seq_vec)

                if not sequence_features_list:
                    continue

                sequence_features = torch.cat(sequence_features_list, dim=0)  # [M, D]

                if texts is None:
                    continue
                input_ids = texts['input_ids'][0:1].cuda()
                attention_mask = texts['attention_mask'][0:1].cuda()


                patient_logits, _ = stage3_teacher(
                    sequence_features, clinical_feat, input_ids, attention_mask
                )

                probs = torch.softmax(patient_logits, dim=1)[:, 1]
                epoch_preds.extend(probs.detach().cpu().numpy())
                epoch_labels.extend(labels_tensor.cpu().tolist())

                loss = loss_func(patient_logits, labels_tensor)
                optimizer_t3.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(stage3_teacher.parameters(), max_norm=1.0)
                optimizer_t3.step()

                epoch_loss += loss.item()
                batch_count += 1

            except Exception as e:
                continue

        if batch_count > 0:
            avg_loss = epoch_loss / batch_count
            train_auc = roc_auc_score(epoch_labels, epoch_preds) \
                if len(np.unique(epoch_labels)) > 1 else 0.0

        scheduler_t3.step()

    torch.save(stage3_teacher.state_dict(), teacher3_model_path)
    stage3_teacher.eval()
    for p in stage3_teacher.parameters():
        p.requires_grad = False

    teacher_final_metrics = _eval_stage3_teacher_final(
        stage2_student, stage3_teacher, patient_val_loader, threshold=0.5
    )
    teacher3_best_auc = teacher_final_metrics['AUC']


    train_ds = patient_train_loader_text.dataset
    all_train_labels = []
    for pk in train_ds.patient_list:
        seqs = train_ds.patient_dict.get(pk, {})
        if not seqs:
            continue
        first_seq = next(iter(seqs.values()))
        if first_seq:
            all_train_labels.append(int(first_seq[0][1]))

    label_counts = Counter(all_train_labels)
    n_neg, n_pos = label_counts.get(0, 1), label_counts.get(1, 1)
    pos_weight = n_neg / n_pos
    class_weights = torch.tensor([1.0, pos_weight]).cuda()
    loss_func = nn.CrossEntropyLoss(weight=class_weights)


    stage3_student = Stage3PatientLevel(
        embed_dim=512, text_dim=768,
        clinical_dim=3, clin_embed_dim=128
    ).cuda()

    stage3_student.init_from_teacher(stage3_teacher)

    optimizer_s3 = optim.AdamW(
        filter(lambda p: p.requires_grad, stage3_student.parameters()),
        lr=learning_rate * 0.1, weight_decay=1e-5
    )
    scheduler_s3 = lr_scheduler.CosineAnnealingLR(optimizer_s3, T_max=student_epochs, eta_min=1e-8)

    student3_model_path = os.path.join(
        stage3_result_path, f'{exp_name}_stage3_student_best.pt'
    )

    for num_epochs in range(student_epochs):
        stage2_student.eval()
        stage3_student.train()

        epoch_loss, batch_count = 0.0, 0
        epoch_preds, epoch_labels = [], []

        for batch_idx, batch_data in enumerate(patient_train_loader_text):
            try:
                if len(batch_data) != 6:
                    continue
                sequences_list, labels, patient_ids, texts, all_seq_ids, clinical_batch = batch_data
                sequences = sequences_list[0]
                seq_ids = all_seq_ids[0]

                labels_tensor = labels.cuda().long() if isinstance(labels, torch.Tensor) else \
                    torch.tensor([labels]).cuda().long()
                if labels_tensor.dim() == 0:
                    labels_tensor = labels_tensor.unsqueeze(0)

                clinical_feat = clinical_batch[0:1].cuda()

                sequence_features_list = []
                with torch.no_grad():
                    for seq_idx in range(len(sequences)):
                        seq_images = sequences[seq_idx].cuda()
                        seq_id = seq_ids[seq_idx]
                        seq_vec, _ = stage2_student(seq_images, sequence_id=seq_id)
                        sequence_features_list.append(seq_vec)

                if not sequence_features_list:
                    continue

                sequence_features = torch.cat(sequence_features_list, dim=0)

                s_logits, _ = stage3_student(sequence_features, clinical_feat)

                with torch.no_grad():
                    if texts is not None:
                        input_ids = texts['input_ids'][0:1].cuda()
                        attention_mask = texts['attention_mask'][0:1].cuda()
                        t_logits, _ = stage3_teacher(
                            sequence_features, clinical_feat, input_ids, attention_mask
                        )
                    else:
                        t_logits = s_logits.detach()

                probs = torch.softmax(s_logits, dim=1)[:, 1]
                epoch_preds.extend(probs.detach().cpu().numpy())
                epoch_labels.extend(labels_tensor.cpu().tolist())

                loss_ce = loss_func(s_logits, labels_tensor)
                loss_kd = kd_kl_loss(s_logits, t_logits, temperature=kd_temperature)
                total_loss = (1 - kd_gamma) * loss_ce + kd_gamma * loss_kd

                optimizer_s3.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(stage3_student.parameters(), max_norm=1.0)
                optimizer_s3.step()

                epoch_loss += total_loss.item()
                batch_count += 1

            except Exception as e:
                continue

        if batch_count > 0:
            avg_loss = epoch_loss / batch_count
            train_auc = roc_auc_score(epoch_labels, epoch_preds) \
                if len(np.unique(epoch_labels)) > 1 else 0.0


        scheduler_s3.step()


    torch.save(stage3_student.state_dict(), student3_model_path)
    stage3_student.eval()


    val_metrics, predictions = eval_stage3_student(
        stage2_student, stage3_student, patient_val_loader, threshold=0.5
    )
    save_stage3_results(val_metrics, predictions, fold, stage3_result_path)


    return stage1_models, stage2_student, stage3_student


@torch.no_grad()
def _eval_stage3_teacher_final(stage2_student, stage3_teacher, val_loader, threshold=0.5):
    """
    Stage3 Teacher 最终评估（仅在训练结束后调用一次，不参与训练过程中的模型选择）
    """
    from eval_zhong import _compute_stage3_metrics

    stage2_student.eval()
    stage3_teacher.eval()
    patient_true, patient_scores = [], []

    for batch_data in val_loader:
        if len(batch_data) != 6:
            continue
        sequences_list, labels, patient_ids, texts, all_seq_ids, clinical_batch = batch_data
        sequences = sequences_list[0]
        seq_ids = all_seq_ids[0]
        if texts is None:
            continue
        clinical_feat = clinical_batch[0:1].cuda()

        sequence_features_list = []
        for seq_idx in range(len(sequences)):
            seq_images = sequences[seq_idx].cuda()
            seq_id = seq_ids[seq_idx]
            seq_vec, _ = stage2_student(seq_images, sequence_id=seq_id)
            sequence_features_list.append(seq_vec)
        if not sequence_features_list:
            continue

        sequence_features = torch.cat(sequence_features_list, dim=0)
        input_ids = texts['input_ids'][0:1].cuda()
        attention_mask = texts['attention_mask'][0:1].cuda()

        patient_logits, _ = stage3_teacher(sequence_features, clinical_feat, input_ids, attention_mask)
        probs = torch.softmax(patient_logits, dim=1)
        patient_true.append(int(labels))
        patient_scores.append(probs[0, 1].cpu().item())

    return _compute_stage3_metrics(patient_true, patient_scores, 0.0, len(patient_true), threshold=threshold)


def train_three_stage_kd(
        epoch1=5, epoch2=5, epoch3=5,
        image_size=300, batch_size=32, learning_rate=1e-4,
        image_path='', data_path='', txt_path='',
        result_path='',
        clip_index=2,
        frozen_bert=False,
        s2_kd_temperature=4.0,
        s2_kd_alpha=0.5,
        s2_kd_beta=0.1,
        s3_kd_temperature=4.0,
        s3_kd_gamma=0.5,
):
    IMAGE_SIZE = image_size
    train_tsf = tsf.Compose([
        tsf.RandomRotation(15),
        tsf.RandomCrop(IMAGE_SIZE, pad_if_needed=True),
        tsf.RandomVerticalFlip(), tsf.RandomHorizontalFlip(),
        tsf.ToTensor(),
    ])
    val_tsf = tsf.Compose([
        tsf.CenterCrop(IMAGE_SIZE),
        tsf.ToTensor(),
    ])

    sub_centers = ['1', '2', '3', '4', '5']

    for fold in [4]:

        sub_val = [sub_centers[fold]]
        sub_train = [c for i, c in enumerate(sub_centers) if i != fold]
        exp_name = f'fold_{fold + 1}_three_stage_kd'

        available_seq_ids = get_available_sequences(data_path, sub_train)


        clinical_stats = compute_clinical_stats(data_path, sub_train)


        stage1_models = train_stage1_per_sequence(
            image_path, data_path, txt_path,
            sub_train, sub_val, train_tsf, val_tsf,
            epoch1, batch_size, learning_rate,
            exp_name, result_path, fold, available_seq_ids
        )


        stage1_models, stage2_teacher, stage2_student = train_stage2_kd(
            stage1_models,
            image_path, data_path, txt_path,
            sub_train, sub_val, train_tsf, val_tsf,
            epoch2, batch_size, learning_rate,
            exp_name, result_path, fold, clip_index,
            frozen_bert=frozen_bert,
            kd_temperature=s2_kd_temperature,
            kd_alpha=s2_kd_alpha,
            kd_beta=s2_kd_beta,
        )


        stage1_models, stage2_student, stage3_student = train_stage3_kd(
            stage1_models, stage2_teacher, stage2_student,
            image_path, data_path, txt_path,
            sub_train, sub_val, train_tsf, val_tsf,
            epoch3, batch_size, learning_rate,
            exp_name, result_path, fold,
            frozen_bert_teacher=frozen_bert,
            kd_temperature=s3_kd_temperature,
            kd_gamma=s3_kd_gamma,
            clinical_stats=clinical_stats,
        )


if __name__ == '__main__':
    setup_seed(42)

    result_path = ('path/to/results'
                   )
    os.makedirs(result_path, exist_ok=True)

    train_three_stage_kd(
        epoch1=15,
        epoch2=15,
        epoch3=15,
        image_size=300,
        batch_size=32,
        learning_rate=1e-4,
        image_path='path/to/images',
        data_path='path/to/image_labels.xlsx',
        txt_path='path/to/text_reports.xlsx',
        result_path=result_path,
        clip_index=1,
        frozen_bert=True,
        s2_kd_temperature=4.0,
        s2_kd_alpha=0.5,
        s2_kd_beta=0.1,
        s3_kd_temperature=6.0,
        s3_kd_gamma=0.3,
    )
