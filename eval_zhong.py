import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import os


def eval_stage1(model, val_loader):
    """评估 Stage1 模型在验证集上的性能"""
    model.eval()
    all_labels, all_preds = [], []

    with torch.no_grad():
        for batch_data in val_loader:
            try:
                if len(batch_data) >= 4:
                    images, labels = batch_data[0], batch_data[1]
                elif len(batch_data) == 3:
                    images, labels, _ = batch_data
                else:
                    continue

                images = images.cuda()
                labels = labels.cpu().numpy()
                _, logits = model(images)
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                all_labels.extend(labels)
                all_preds.extend(probs)

            except Exception as e:
                continue

    auc = 0.0
    if len(np.unique(all_labels)) > 1:
        auc = roc_auc_score(all_labels, all_preds)
    else:
        pass

    return {'AUC': auc}


@torch.no_grad()
def eval_stage2_modified(stage2_model, val_loader, is_binary=True):
    """
    Stage2 Teacher 评估: 只使用图像特征进行预测
    batch 格式: 5元素 (images_list, labels, paths, tokens, seq_ids)
    """
    was_training = stage2_model.training
    stage2_model.eval()

    loss_fn = nn.CrossEntropyLoss()
    all_labels, all_preds, all_probs_pos = [], [], []
    running_loss = 0.0
    n_batches = 0
    predictions = []

    for batch_data in val_loader:
        if len(batch_data) not in (5, 6):
            continue
        images_list, labels, paths, tokens, seq_ids = batch_data[:5]

        device = next(stage2_model.parameters()).device
        labels = labels.to(device).long()
        batch_size_real = len(images_list)

        batch_img_logits = []
        for i in range(batch_size_real):
            seq_images = images_list[i].to(device)
            seq_id = seq_ids[i]

            if tokens is not None:
                input_ids = tokens['input_ids'][i:i + 1].to(device)
                attention_mask = tokens['attention_mask'][i:i + 1].to(device)
            else:
                input_ids = attention_mask = None

            _, _, _, img_logits, _ = stage2_model(
                seq_images, input_ids, attention_mask, sequence_id=seq_id
            )
            batch_img_logits.append(img_logits)

        logits = torch.cat(batch_img_logits, dim=0)
        loss = loss_fn(logits, labels)
        running_loss += float(loss.item())
        n_batches += 1

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_labels.extend(labels.detach().cpu().tolist())
        all_preds.extend(preds.detach().cpu().tolist())
        if is_binary:
            all_probs_pos.extend(probs[:, 1].detach().cpu().tolist())
        else:
            all_probs_pos.extend(probs.detach().cpu().tolist())

        for pth, y, pr, pb, sid in zip(
                paths, labels.detach().cpu().tolist(),
                preds.detach().cpu().tolist(),
                probs[:, 1].detach().cpu().tolist(), seq_ids
        ):
            predictions.append({
                "path": pth, "sequence_id": sid,
                "label": int(y), "pred": int(pr), "prob_pos": float(pb)
            })

    if was_training:
        stage2_model.train()

    avg_loss = running_loss / max(n_batches, 1)
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    acc = accuracy_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sen = tp / (tp + fn + 1e-8)
    spe = tn / (tn + fp + 1e-8)

    try:
        auc = roc_auc_score(y_true, np.array(all_probs_pos)) if is_binary else float("nan")
    except ValueError:
        auc = float("nan")

    metrics = {
        "Loss": avg_loss, "AUC": float(auc), "ACC": float(acc),
        "SEN": float(sen), "SPE": float(spe),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }
    return metrics, predictions


@torch.no_grad()
def eval_stage2_student(stage2_student, val_loader, is_binary=True):
    """
    Stage2 Student 评估: 纯图像推理，无需文本
    batch 格式: 5元素
    """
    was_training = stage2_student.training
    stage2_student.eval()

    loss_fn = nn.CrossEntropyLoss()
    all_labels, all_preds, all_probs_pos = [], [], []
    running_loss = 0.0
    n_batches = 0
    predictions = []

    for batch_data in val_loader:
        if len(batch_data) not in (5, 6):
            continue
        images_list, labels, paths, tokens, seq_ids = batch_data[:5]

        device = next(stage2_student.parameters()).device
        labels = labels.to(device).long()
        batch_size_real = len(images_list)

        batch_img_logits = []
        for i in range(batch_size_real):
            seq_images = images_list[i].to(device)
            seq_id = seq_ids[i]

            _, img_logits = stage2_student(seq_images, sequence_id=seq_id)
            batch_img_logits.append(img_logits)

        logits = torch.cat(batch_img_logits, dim=0)
        loss = loss_fn(logits, labels)
        running_loss += float(loss.item())
        n_batches += 1

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_labels.extend(labels.detach().cpu().tolist())
        all_preds.extend(preds.detach().cpu().tolist())
        if is_binary:
            all_probs_pos.extend(probs[:, 1].detach().cpu().tolist())
        else:
            all_probs_pos.extend(probs.detach().cpu().tolist())

        for pth, y, pr, pb, sid in zip(
                paths, labels.detach().cpu().tolist(),
                preds.detach().cpu().tolist(),
                probs[:, 1].detach().cpu().tolist(), seq_ids
        ):
            predictions.append({
                "path": pth, "sequence_id": sid,
                "label": int(y), "pred": int(pr), "prob_pos": float(pb)
            })

    if was_training:
        stage2_student.train()

    avg_loss = running_loss / max(n_batches, 1)
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    acc = accuracy_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sen = tp / (tp + fn + 1e-8)
    spe = tn / (tn + fp + 1e-8)

    try:
        auc = roc_auc_score(y_true, np.array(all_probs_pos)) if is_binary else float("nan")
    except ValueError:
        auc = float("nan")

    metrics = {
        "Loss": avg_loss, "AUC": float(auc), "ACC": float(acc),
        "SEN": float(sen), "SPE": float(spe),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }
    return metrics, predictions


@torch.no_grad()
def eval_stage3_modified(stage2_model, stage3_model, val_loader, is_binary=True):
    """
    Stage3 Teacher 评估
    batch 格式: 6元素 (sequences_list, labels, patient_ids, texts, seq_ids, clinical_batch)
    stage3_model.forward(sequence_features, clinical_feat, input_ids, attention_mask)
    """
    was_training_s2 = stage2_model.training
    was_training_s3 = stage3_model.training
    stage2_model.eval()
    stage3_model.eval()

    loss_fn = nn.CrossEntropyLoss()
    patient_true, patient_scores, predictions = [], [], []
    total_loss, count = 0.0, 0

    for batch_data in val_loader:
        if len(batch_data) != 6:
            continue

        sequences_list, labels, patient_ids, texts, all_seq_ids, clinical_batch = batch_data
        sequences = sequences_list[0]
        seq_ids = all_seq_ids[0]
        labels_tensor = torch.tensor([labels]).cuda()
        clinical_feat = clinical_batch[0:1].cuda()   # [1, 3]

        sequence_features_list = []
        for seq_idx in range(len(sequences)):
            seq_images = sequences[seq_idx].cuda()
            seq_id = seq_ids[seq_idx]
            seq_vec, _, _, _, _ = stage2_model(seq_images, None, None, sequence_id=seq_id)
            sequence_features_list.append(seq_vec)

        if not sequence_features_list:
            continue

        sequence_features = torch.cat(sequence_features_list, dim=0)


        if texts is not None:
            input_ids = texts['input_ids'][0:1].cuda()
            attention_mask = texts['attention_mask'][0:1].cuda()
            patient_logits, instance_weights = stage3_model(
                sequence_features, clinical_feat, input_ids, attention_mask
            )
        else:

            patient_logits, instance_weights = stage3_model(
                sequence_features, clinical_feat, None, None
            )

        loss = loss_fn(patient_logits, labels_tensor)
        total_loss += loss.item()
        count += 1

        probs = torch.softmax(patient_logits, dim=1)
        pred = torch.argmax(probs, dim=1).cpu().item()
        score = probs[0, 1].cpu().item()

        patient_true.append(int(labels))
        patient_scores.append(score)
        predictions.append({
            "Patient": patient_ids if isinstance(patient_ids, str) else patient_ids[0],
            "sequence_ids": seq_ids,
            "y_true": int(labels),
            "y_pred": int(pred),
            "Probability": round(score, 4)
        })

    if was_training_s2:
        stage2_model.train()
    if was_training_s3:
        stage3_model.train()

    return _compute_stage3_metrics(patient_true, patient_scores, total_loss, count), predictions


@torch.no_grad()
def eval_stage3_student(stage2_student, stage3_student, val_loader, is_binary=True, threshold=0.5):
    """
    Stage3 Student 评估: 图像ABMIL + 3维临床特征(age/ca125/he4)，无文本
    threshold: 若传入，则使用该固定阈值计算 ACC/SEN/SPE（不再用当前val_loader自己算ROC阈值）
    """
    was_training_s2 = stage2_student.training
    was_training_s3 = stage3_student.training
    stage2_student.eval()
    stage3_student.eval()

    loss_fn = nn.CrossEntropyLoss()
    patient_true, patient_scores, predictions = [], [], []
    total_loss, count = 0.0, 0

    for batch_data in val_loader:
        if len(batch_data) != 6:
            continue

        sequences_list, labels, patient_ids, texts, all_seq_ids, clinical_batch = batch_data
        sequences = sequences_list[0]
        seq_ids = all_seq_ids[0]
        labels_tensor = torch.tensor([labels]).cuda()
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
        patient_logits, instance_weights = stage3_student(sequence_features, clinical_feat)

        loss = loss_fn(patient_logits, labels_tensor)
        total_loss += loss.item()
        count += 1

        probs = torch.softmax(patient_logits, dim=1)
        score = probs[0, 1].cpu().item()

        patient_true.append(int(labels))
        patient_scores.append(score)
        predictions.append({
            "Patient": patient_ids if isinstance(patient_ids, str) else patient_ids[0],
            "sequence_ids": seq_ids,
            "y_true": int(labels),
            "Probability": round(score, 4)
        })

    if was_training_s2:
        stage2_student.train()
    if was_training_s3:
        stage3_student.train()

    metrics = _compute_stage3_metrics(patient_true, patient_scores, total_loss, count,
                                      threshold=threshold)
    return metrics, predictions


def _compute_stage3_metrics(patient_true, patient_scores, total_loss, count,
                             threshold=0.5):
    avg_loss = total_loss / count if count > 0 else 0.0
    scores_arr = np.array(patient_scores)

    preds = (scores_arr > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(patient_true, preds).ravel()

    acc = accuracy_score(patient_true, preds) if len(patient_true) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    auc = roc_auc_score(patient_true, patient_scores)

    return {
        'Loss': avg_loss, 'AUC': auc, 'ACC': acc,
        'SEN': recall, 'SPE': specificity,
        'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn)
    }


def save_stage3_results(metrics, predictions, fold, result_path):
    """保存 Stage3 的结果到 Excel 文件"""
    os.makedirs(result_path, exist_ok=True)

    metrics_file = os.path.join(result_path, f'fold_{fold + 1}_stage3_metrics.xlsx')
    wb_metrics = Workbook()
    ws_metrics = wb_metrics.active
    ws_metrics.title = 'Metrics'

    header_fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
    header_font = Font(bold=True, color='FFFFFF', size=12)
    center_align = Alignment(horizontal='center', vertical='center')
    border = Border(
        left=Side(style='thin'), right=Side(style='thin'),
        top=Side(style='thin'), bottom=Side(style='thin')
    )

    headers = ['Metric', 'Value']
    for col, header in enumerate(headers, 1):
        cell = ws_metrics.cell(row=1, column=col)
        cell.value = header
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = center_align
        cell.border = border

    metric_names = ['AUC', 'ACC', 'SEN', 'SPE']
    for row, metric_name in enumerate(metric_names, 2):
        ws_metrics.cell(row=row, column=1).value = metric_name
        ws_metrics.cell(row=row, column=2).value = round(metrics[metric_name], 4)
        for col in range(1, 3):
            ws_metrics.cell(row=row, column=col).border = border
            ws_metrics.cell(row=row, column=col).alignment = center_align

    confusion_row = len(metric_names) + 3
    ws_metrics.cell(row=confusion_row, column=1).value = 'Confusion Matrix'
    ws_metrics.cell(row=confusion_row, column=1).font = Font(bold=True, size=11)

    cm_row = confusion_row + 1
    ws_metrics.cell(row=cm_row, column=2).value = 'Pred 0'
    ws_metrics.cell(row=cm_row, column=3).value = 'Pred 1'
    ws_metrics.cell(row=cm_row + 1, column=1).value = 'True 0'
    ws_metrics.cell(row=cm_row + 1, column=2).value = metrics['TN']
    ws_metrics.cell(row=cm_row + 1, column=3).value = metrics['FP']
    ws_metrics.cell(row=cm_row + 2, column=1).value = 'True 1'
    ws_metrics.cell(row=cm_row + 2, column=2).value = metrics['FN']
    ws_metrics.cell(row=cm_row + 2, column=3).value = metrics['TP']

    for row in range(cm_row, cm_row + 3):
        for col in range(1, 4):
            ws_metrics.cell(row=row, column=col).border = border
            ws_metrics.cell(row=row, column=col).alignment = center_align

    ws_metrics.column_dimensions['A'].width = 20
    ws_metrics.column_dimensions['B'].width = 15
    ws_metrics.column_dimensions['C'].width = 15
    wb_metrics.save(metrics_file)

    pred_file = os.path.join(result_path, f'fold_{fold + 1}_stage3_predictions.xlsx')
    pd.DataFrame(predictions).to_excel(pred_file, sheet_name='Predictions', index=False)

    summary_file = os.path.join(result_path, '../stage3_all_folds_summary.xlsx')
    if os.path.exists(summary_file):
        from openpyxl import load_workbook
        wb_summary = load_workbook(summary_file)
        ws_summary = wb_summary.active
        next_row = ws_summary.max_row + 1
    else:
        wb_summary = Workbook()
        ws_summary = wb_summary.active
        ws_summary.title = 'All Folds'
        next_row = 1
        for col, header in enumerate(['Fold', 'AUC', 'ACC', 'SEN', 'SPE', 'TP', 'TN', 'FP', 'FN'], 1):
            cell = ws_summary.cell(row=1, column=col)
            cell.value = header
            cell.fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
            cell.font = Font(bold=True, color='FFFFFF')
            cell.alignment = Alignment(horizontal='center', vertical='center')
        next_row = 2

    ws_summary.cell(row=next_row, column=1).value = fold + 1
    ws_summary.cell(row=next_row, column=2).value = round(metrics['AUC'], 4)
    ws_summary.cell(row=next_row, column=3).value = round(metrics['ACC'], 4)
    ws_summary.cell(row=next_row, column=4).value = round(metrics['SEN'], 4)
    ws_summary.cell(row=next_row, column=5).value = round(metrics['SPE'], 4)
    ws_summary.cell(row=next_row, column=6).value = metrics['TP']
    ws_summary.cell(row=next_row, column=7).value = metrics['TN']
    ws_summary.cell(row=next_row, column=8).value = metrics['FP']
    ws_summary.cell(row=next_row, column=9).value = metrics['FN']

    for col in range(1, 10):
        ws_summary.column_dimensions[get_column_letter(col)].width = 12
    wb_summary.save(summary_file)
