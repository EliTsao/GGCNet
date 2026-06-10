import os
import cv2
import copy
import torch
import logging
import numpy as np
import torch.nn.functional as F
from detectron2.structures import ImageList
from detectron2.modeling.poolers import ROIPooler
from detectron2.data import MetadataCatalog
from ggcnet.dataloader import build_detection_test_loader
from .archs import clip

logger = logging.getLogger(__name__)


class ACC:
    """
    Adaptive Classification Calibrator (ACC).

    Uses a frozen CLIP ViT-B/32 visual encoder to build a non-parametric
    key-value cache from the support set. At test time, detection scores
    are fused with cache-based similarity scores:
        C_final = α * C_detector + (1 - α) * C_ACC
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.MODEL.DEVICE)
        self.alpha = cfg.TEST.ACC_ALPHA
        self.temperature = cfg.TEST.ACC_TEMPERATURE
        self.clip_model_name = cfg.TEST.ACC_CLIP_MODEL

        self.clip_model, self.preprocess = clip.load(self.clip_model_name)
        self.clip_model.to(self.device).eval()
        self.input_resolution = self.clip_model.visual.input_resolution

        self.roi_pooler = ROIPooler(
            output_size=(self.input_resolution, self.input_resolution),
            scales=(1,),
            sampling_ratio=0,
            pooler_type="ROIAlignV2",
        )

        self.exclude_cls = self._clsid_filter()
        self.class_mapper = self._build_class_mapper()

        self.cache_keys = None
        self.cache_values = None
        self._build_cache()

    def _build_class_mapper(self):
        dsname = self.cfg.DATASETS.TEST[0]
        novel_id = copy.deepcopy(
            MetadataCatalog.get(dsname).get("novel_dataset_id_to_contiguous_id")
        )
        if novel_id is not None:
            thing_id = copy.deepcopy(
                MetadataCatalog.get(dsname).thing_dataset_id_to_contiguous_id
            )
            return {thing_id[k]: idx for idx, k in enumerate(novel_id.keys())}
        elif "voc" in dsname:
            train_dsname = self.cfg.DATASETS.TRAIN[0]
            train_classes = MetadataCatalog.get(train_dsname).thing_classes
            num_classes = len(train_classes)
            return {k: k for k in range(num_classes)}
        else:
            raise NotImplementedError(
                f"Class mapper not implemented for dataset: {dsname}"
            )

    def _build_cache(self):
        """
        Build non-parametric key-value cache from support set.
        Keys: CLIP visual embeddings of support RoIs.
        Values: one-hot class labels.
        """
        logger.info("Building ACC key-value cache from support set...")
        dataloader = build_detection_test_loader(
            self.cfg, self.cfg.DATASETS.TRAIN[0]
        )

        all_keys = []
        all_values = []
        num_novel_classes = len(self.class_mapper)

        with torch.no_grad():
            for inputs in dataloader:
                if len(inputs) == 0:
                    continue
                inp = inputs[0]
                if "instances" not in inp or len(inp["instances"]) == 0:
                    continue

                img = cv2.imread(inp["file_name"])
                if img is None:
                    continue

                instances = inp["instances"]
                gt_boxes = instances.gt_boxes
                gt_classes = instances.gt_classes

                for i in range(len(gt_classes)):
                    cls_id = int(gt_classes[i])
                    if cls_id in self.exclude_cls:
                        continue
                    if cls_id not in self.class_mapper:
                        continue

                    mapped_cls = self.class_mapper[cls_id]
                    box = gt_boxes[i:i+1]
                    feat = self._encode_roi(img, [box])
                    if feat is None:
                        continue

                    all_keys.append(feat)
                    one_hot = torch.zeros(num_novel_classes, device=self.device)
                    one_hot[mapped_cls] = 1.0
                    all_values.append(one_hot)

        if len(all_keys) > 0:
            self.cache_keys = F.normalize(torch.cat(all_keys, dim=0), dim=-1)
            self.cache_values = torch.stack(all_values, dim=0)
            logger.info(
                f"ACC cache built: {self.cache_keys.shape[0]} entries, "
                f"{num_novel_classes} classes"
            )
        else:
            logger.warning("ACC cache is empty — no support instances found.")

    @torch.no_grad()
    def _encode_roi(self, img, boxes):
        img_tensor = torch.from_numpy(
            img.transpose((2, 0, 1))
        ).to(self.device).float() / 255.0
        images = ImageList.from_tensors([img_tensor], 0)
        box_features = self.roi_pooler([images.tensor], boxes)
        if len(box_features) == 0:
            return None
        features = self.clip_model.encode_image(box_features)
        return F.normalize(features.float(), dim=-1)

    def execute_calibration(self, inputs, dts):
        if self.cache_keys is None:
            return dts

        img = cv2.imread(inputs[0]["file_name"])

        ileft = int(
            (dts[0]["instances"].scores > self.cfg.TEST.ACC_UPPER)
            .sum().detach().cpu().numpy()
        )
        iright = int(
            (dts[0]["instances"].scores > self.cfg.TEST.ACC_LOWER)
            .sum().detach().cpu().numpy()
        )
        assert ileft <= iright

        idx = []
        pred_class_list = []
        for i in range(ileft, iright):
            pred_class = int(dts[0]["instances"].pred_classes[i])
            if pred_class in self.exclude_cls:
                continue
            if pred_class not in self.class_mapper:
                continue
            pred_class_list.append(self.class_mapper[pred_class])
            idx.append(i)

        if len(idx) == 0:
            return dts

        idx = np.array(idx)
        pred_class_list = np.array(pred_class_list)
        boxes = [dts[0]["instances"].pred_boxes[idx]]

        query_features = self._encode_roi(img, boxes)
        if query_features is None:
            return dts

        # Cosine similarity with cache keys
        similarity = query_features @ self.cache_keys.T  # (N, M)

        # Temperature-scaled softmax over cache entries
        weights = F.softmax(similarity / self.temperature, dim=-1)  # (N, M)

        # Weighted sum of cache values to get class distribution
        acc_scores = weights @ self.cache_values  # (N, num_novel_classes)

        # Normalize to probability distribution
        acc_probs = acc_scores / (acc_scores.sum(dim=-1, keepdim=True) + 1e-8)

        # Fuse: C_final = α * C_detector + (1 - α) * C_ACC
        det_scores = dts[0]["instances"].scores[idx]
        acc_class_scores = acc_probs[range(len(idx)), pred_class_list]
        fused_scores = self.alpha * det_scores + (1 - self.alpha) * acc_class_scores
        dts[0]["instances"].scores[idx] = fused_scores

        return dts

    def _clsid_filter(self):
        dsname = self.cfg.DATASETS.TEST[0]
        exclude_ids = []
        if "test_all" in dsname:
            if "coco" in dsname:
                exclude_ids = [
                    7, 9, 10, 11, 12, 13, 20, 21, 22, 23, 24, 25, 26, 27,
                    28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 40, 41, 42,
                    43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 59,
                    61, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75,
                    76, 77, 78, 79,
                ]
            elif "voc" in dsname:
                exclude_ids = list(range(0, 15))
            else:
                raise NotImplementedError
        return exclude_ids
