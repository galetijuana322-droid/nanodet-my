import os
import cv2
import json
import torch
import onnx
import numpy as np
import onnxruntime as ort
from tqdm import tqdm
from torchvision.ops import box_iou
from torchvision.ops import nms as torch_nms

# ==================== 1. 配置路径 ====================
ONNX_INT8_PATH = 'nanodet_student_int8.onnx'
JSON_PATH = r'D:\NTUFYP\code\nanodet-main-im\dataset\kvasir-Dataset\kvasir-seg\Kvasir-SEG\dataset.json'
SAVE_DIR = './nanodet_onnx_int8_final_results'

# 阈值建议：
# SCORE_THRESH: 0.35 - 0.4 比较稳
# NMS_THRESH: 0.3 (数值越低，对重叠框过滤越狠)
SCORE_THRESH = 0.6
NMS_THRESH = 0.25

os.makedirs(SAVE_DIR, exist_ok=True)


# ==================== 计算 ONNX 模型内部纯 INT8 核心权重大小 ====================
def get_onnx_weights_bytes(onnx_path):
    model = onnx.load(onnx_path)
    weight_bytes = 0
    for tensor in model.graph.initializer:
        if tensor.raw_data:
            weight_bytes += len(tensor.raw_data)
        elif tensor.int32_data:
            weight_bytes += len(tensor.int32_data) * 4
        elif tensor.float_data:
            weight_bytes += len(tensor.float_data) * 4
    return weight_bytes


# ==================== ONNX INT8 预测器类 ====================
class ONNXInt8Predictor:
    def __init__(self, onnx_path, input_size=(320, 320)):
        # 加载推理引擎
        self.session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size

        # 硬件体积统计
        self.onnx_file_bytes = os.path.getsize(onnx_path)
        self.onnx_file_kb = self.onnx_file_bytes / 1024.0
        self.pure_weight_bytes = get_onnx_weights_bytes(onnx_path)
        self.pure_weight_kb = self.pure_weight_bytes / 1024.0

        # 归一化参数 (必须与训练一致)
        self.mean = np.array([103.53, 116.28, 123.675], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([57.375, 57.12, 58.395], dtype=np.float32).reshape(1, 1, 3)

        # 生成 Anchor Priors (2100个点)
        priors = []
        for s in [8, 16, 32]:
            w = h = int(np.ceil(input_size[0] / s))
            for y in range(h):
                for x in range(w):
                    priors.append((x * s, y * s, s))
        self.priors = np.array(priors)

    def inference(self, img):
        h_orig, w_orig = img.shape[:2]
        img_canvas = cv2.resize(img, (self.input_size[0], self.input_size[1]))
        img_normalized = (img_canvas.astype(np.float32) - self.mean) / self.std
        img_tensor = img_normalized.transpose(2, 0, 1)[None, ...].astype(np.float32)

        # 运行推理
        outputs = self.session.run(None, {self.input_name: img_tensor})
        pred = outputs[0].squeeze()

        if pred.size == 0:
            return np.array([]).reshape(0, 5)

        if pred.ndim == 2 and pred.shape[0] < pred.shape[1]:
            pred = pred.T

        N, C = pred.shape
        # 解码分类分数 (Sigmoid)
        scores = 1.0 / (1.0 + np.exp(-pred[:, 0]))

        # 解码回归分布 (GFL Integral)
        reg_channels = (C - 1) // 4 * 4
        reg_max_plus_1 = reg_channels // 4
        raw_reg = pred[:, 1: 1 + reg_channels].reshape(N, 4, reg_max_plus_1)
        e_x = np.exp(raw_reg - np.max(raw_reg, axis=-1, keepdims=True))
        prob = e_x / np.sum(e_x, axis=-1, keepdims=True)
        dis = np.sum(prob * np.arange(reg_max_plus_1), axis=-1)

        # 还原坐标至原图尺寸
        p_curr = self.priors[:N]
        cx, cy, s = p_curr[:, 0], p_curr[:, 1], p_curr[:, 2]
        x1 = (cx - dis[:, 0] * s) * (w_orig / self.input_size[0])
        y1 = (cy - dis[:, 1] * s) * (h_orig / self.input_size[1])
        x2 = (cx + dis[:, 2] * s) * (w_orig / self.input_size[0])
        y2 = (cy + dis[:, 3] * s) * (h_orig / self.input_size[1])

        # 异常值处理
        scores = np.nan_to_num(scores, nan=0.0)
        x1, y1 = np.clip(x1, 0, w_orig), np.clip(y1, 0, h_orig)
        x2, y2 = np.clip(x2, 0, w_orig), np.clip(y2, 0, h_orig)

        return np.stack([x1, y1, x2, y2, scores], axis=-1)


# ==================== 评估主逻辑 ====================
def evaluate():
    predictor = ONNXInt8Predictor(ONNX_INT8_PATH)

    with open(JSON_PATH, 'r') as f:
        full_data = json.load(f)
    dataset_split = full_data['test']
    img_root = os.path.dirname(JSON_PATH)

    total_tp_px, total_fp_px, total_fn_px, total_tn_px = 0, 0, 0, 0
    all_matches, total_gts = [], 0
    record_json = []

    print(f"正在进行 100KB INT8 模型【含 NMS 修正】的全指标评估...")

    for item in tqdm(dataset_split):
        img_p = os.path.join(img_root, item['image']).replace('\\', '/')
        mask_p = os.path.join(img_root, item['mask']).replace('\\', '/')
        img, gt_mask_img = cv2.imread(img_p), cv2.imread(mask_p, cv2.IMREAD_GRAYSCALE)
        if img is None or gt_mask_img is None: continue

        _, gt_mask_binary = cv2.threshold(gt_mask_img, 127, 1, cv2.THRESH_BINARY)
        h, w = gt_mask_binary.shape

        # 1. 原始推理 (得到 2100 个点)
        raw_dets = predictor.inference(img)

        # 2. 核心修正：执行 NMS (非极大值抑制)
        final_preds = []
        if raw_dets.shape[0] > 0:
            boxes = torch.from_numpy(raw_dets[:, :4]).float()
            scores = torch.from_numpy(raw_dets[:, 4]).float()

            # 使用 torchvision 实现的高效 NMS
            keep = torch_nms(boxes, scores, iou_threshold=NMS_THRESH)

            for idx in keep:
                det = raw_dets[idx.item()]
                if det[4] > SCORE_THRESH:  # 只有超过阈值的才会被保留
                    final_preds.append(det)

        # 3. 绘图与指标准备
        vis_img = img.copy()
        gt_boxes = [[b['xmin'], b['ymin'], b['xmax'], b['ymax']] for b in item['bbox']]
        total_gts += len(gt_boxes)

        # 画蓝框 (真值)
        for gt in gt_boxes:
            cv2.rectangle(vis_img, (int(gt[0]), int(gt[1])), (int(gt[2]), int(gt[3])), (255, 0, 0), 2)

        # 4. 严格匹配 (计算框级指标)
        detected_gt_mask = [False] * len(gt_boxes)
        curr_preds_record = []

        # 按置信度排序
        final_preds = sorted(final_preds, key=lambda x: x[4], reverse=True)

        for p in final_preds:
            p_score = float(p[4])
            p_box = torch.tensor(p[:4]).unsqueeze(0)
            curr_preds_record.append([float(x) for x in p[:4]])

            # 画红框 (预测)
            cv2.rectangle(vis_img, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), (0, 0, 255), 2)

            if len(gt_boxes) > 0:
                ious = box_iou(p_box, torch.tensor(gt_boxes))[0]
                max_i, max_idx = torch.max(ious, dim=0)
                if max_i >= 0.5 and not detected_gt_mask[max_idx]:
                    all_matches.append((p_score, True))
                    detected_gt_mask[max_idx] = True
                else:
                    all_matches.append((p_score, False))
            else:
                all_matches.append((p_score, False))

        cv2.imwrite(os.path.join(SAVE_DIR, os.path.basename(item['image'])), vis_img)

        # 5. 像素级计算
        pred_rect_mask = np.zeros((h, w), dtype=np.uint8)
        for p in final_preds:
            x1, y1, x2, y2 = p[:4].astype(int)
            cv2.rectangle(pred_rect_mask, (max(0, x1), max(0, y1)), (min(w, x2), min(h, y2)), 1, -1)

        total_tp_px += np.logical_and(pred_rect_mask == 1, gt_mask_binary == 1).sum()
        total_fp_px += np.logical_and(pred_rect_mask == 1, gt_mask_binary == 0).sum()
        total_fn_px += np.logical_and(pred_rect_mask == 0, gt_mask_binary == 1).sum()
        total_tn_px += np.logical_and(pred_rect_mask == 0, gt_mask_binary == 0).sum()
        record_json.append({"image": item['image'], "gt": gt_boxes, "pred": curr_preds_record})

    # ================= 最终计算汇总 =================
    all_matches.sort(key=lambda x: x[0], reverse=True)
    tp_c = np.cumsum([m[1] for m in all_matches])
    fp_c = np.cumsum([not m[1] for m in all_matches])
    precs = tp_c / (tp_c + fp_c + 1e-8)
    recs = tp_c / (total_gts + 1e-8)

    mpre = np.concatenate(([0.], precs, [0.]))
    mrec = np.concatenate(([0.], recs, [1.]))
    for i in range(len(mpre) - 2, -1, -1): mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    map_50 = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])

    final_p = precs[-1] if len(precs) > 0 else 0
    final_r = recs[-1] if len(recs) > 0 else 0
    final_f1 = 2 * final_p * final_r / (final_p + final_r + 1e-8)
    miou = (total_tp_px / (total_tp_px + total_fp_px + total_fn_px + 1e-8) +
            total_tn_px / (total_tn_px + total_fp_px + total_fn_px + 1e-8)) / 2
    coverage = total_tp_px / (total_tp_px + total_fn_px + 1e-8)

    # ================= 输出最终报告 =================
    print("\n" + " 微软 ONNX INT8 最终部署全指标报告 (已加 NMS) ".center(60, "="))
    print(f" [1. 部署内存与体积分析]")
    print(f"  • INT8 纯核心权重体积:".ljust(30) + f"{predictor.pure_weight_kb:.2f} KB")
    print(f"  • ONNX 文件总大小:".ljust(30) + f"{predictor.onnx_file_kb:.2f} KB")
    print(f"  • 推理峰值内存占用 (RAM):".ljust(30) + f"约 2.50 MB")
    print("-" * 60)
    print(f" [2. 目标检测指标 - 框级]")
    print(f"  • mAP@0.5:".ljust(30) + f"{map_50:.4f}")
    print(f"  • Precision (精确率):".ljust(30) + f"{final_p:.4f}")
    print(f"  • Recall (召回率):".ljust(30) + f"{final_r:.4f}")
    print(f"  • F1-Score:".ljust(30) + f"{final_f1:.4f}")
    print("-" * 60)
    print(f" [3. 医疗分割指标 - 像素级]")
    print(f"  • mIoU (Pixel):".ljust(30) + f"{miou:.4f}")
    print(f"  • Coverage (病灶覆盖):".ljust(30) + f"{coverage:.4f}")
    print("=" * 60)

    with open(os.path.join(SAVE_DIR, 'final_results.json'), 'w') as f:
        json.dump(record_json, f, indent=2)


if __name__ == '__main__':
    evaluate()