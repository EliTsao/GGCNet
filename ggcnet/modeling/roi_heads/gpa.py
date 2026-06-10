import torch
import torch.nn as nn
import torch.nn.functional as F
from fvcore.nn import smooth_l1_loss


class GeometricPrototypeBank(nn.Module):
    """
    Prototype Memory Bank that accumulates geometric features from both
    base and novel categories. Each prototype encodes normalized spatial
    attributes (cx, cy, w, h, w/h) for a class.
    """

    def __init__(self, num_classes, geo_dim=5, ema_decay=0.9,
                 min_samples=5, capacity=500):
        super().__init__()
        self.num_classes = num_classes
        self.geo_dim = geo_dim
        self.ema_decay = ema_decay
        self.min_samples = min_samples
        self.capacity = capacity

        self.register_buffer('prototypes', torch.zeros(num_classes, geo_dim))
        self.register_buffer('sample_counts', torch.zeros(num_classes, dtype=torch.long))
        self.register_buffer('initialized', torch.zeros(num_classes, dtype=torch.bool))

    def init_prototypes(self, geo_features, gt_classes):
        """
        Initialize prototypes as the mean of geometric features per class.
        Eq. 1: p_c^(0) = (1/N_c) * sum(f_c^(i))
        """
        for c in range(self.num_classes):
            mask = gt_classes == c
            if mask.sum() > 0:
                self.prototypes[c] = geo_features[mask].mean(dim=0)
                self.sample_counts[c] = mask.sum()
                self.initialized[c] = True

    @torch.no_grad()
    def update(self, geo_features, gt_classes):
        """
        EMA update: p_c^(t) = lambda * p_c^(t-1) + (1 - lambda) * f_c^(t)
        Only updates when accumulated samples exceed min_samples threshold.
        """
        for c in range(self.num_classes):
            mask = gt_classes == c
            if mask.sum() == 0:
                continue

            self.sample_counts[c] += mask.sum()

            if self.sample_counts[c] < self.min_samples:
                continue

            new_feat = geo_features[mask].mean(dim=0)
            if self.initialized[c]:
                self.prototypes[c] = (self.ema_decay * self.prototypes[c] +
                                      (1 - self.ema_decay) * new_feat)
            else:
                self.prototypes[c] = new_feat
                self.initialized[c] = True

    def get_active_prototypes(self):
        active_mask = self.initialized
        return self.prototypes[active_mask], active_mask


class BoundingBoxAdapter(nn.Module):
    """
    Adjusts regression outputs based on similarity to stored geometric
    prototypes. Computes similarity-weighted geometric adjustment.
    """

    def __init__(self, beta=0.1):
        super().__init__()
        self.beta = beta

    def forward(self, geo_features, raw_deltas, prototypes, active_mask):
        """
        Args:
            geo_features: (R, geo_dim) instance geometric features
            raw_deltas: (R, 4) raw bounding box deltas
            prototypes: (C_active, geo_dim) active class prototypes
            active_mask: (num_classes,) boolean mask of active prototypes
        Returns:
            adapted_deltas: (R, 4) adapted bounding box deltas
        """
        if prototypes.shape[0] == 0 or geo_features.shape[0] == 0:
            return raw_deltas

        # Eq. 3: cosine similarity
        geo_norm = F.normalize(geo_features, dim=-1)
        proto_norm = F.normalize(prototypes, dim=-1)
        similarity = geo_norm @ proto_norm.T  # (R, C_active)

        # Eq. 4: softmax weights
        weights = F.softmax(similarity, dim=-1)  # (R, C_active)

        # Eq. 5: ΔB = Σ W_c * (p_c - p̄)
        mean_proto = prototypes.mean(dim=0, keepdim=True)  # (1, geo_dim)
        deviations = prototypes - mean_proto  # (C_active, geo_dim)

        adjustment = weights @ deviations  # (R, geo_dim)

        # Eq. 6: B_adapted = B_raw + β * ΔB
        # Only use the first 4 dims of adjustment (cx, cy, w, h) to match delta dims
        delta_adjustment = adjustment[:, :4]
        adapted_deltas = raw_deltas + self.beta * delta_adjustment

        return adapted_deltas


class GeometricPrototypeAdapter(nn.Module):
    """
    GPA module that combines Prototype Memory Bank and Bounding Box Adapter.
    """

    def __init__(self, cfg):
        super().__init__()
        num_classes = cfg.MODEL.ROI_HEADS.NUM_CLASSES
        geo_dim = cfg.MODEL.ROI_HEADS.GPA_GEO_DIM
        ema_decay = cfg.MODEL.ROI_HEADS.GPA_EMA_DECAY
        min_samples = cfg.MODEL.ROI_HEADS.GPA_MIN_SAMPLES
        capacity = cfg.MODEL.ROI_HEADS.GPA_BANK_CAPACITY
        beta = cfg.MODEL.ROI_HEADS.GPA_BETA

        self.prototype_bank = GeometricPrototypeBank(
            num_classes, geo_dim, ema_decay, min_samples, capacity
        )
        self.bbox_adapter = BoundingBoxAdapter(beta)
        self.geo_dim = geo_dim
        self.distill_enable = cfg.MODEL.ROI_HEADS.GPA_DISTILL_ENABLE

    @staticmethod
    def extract_geometric_features(proposal_boxes, image_sizes):
        """
        Extract normalized geometric features (cx, cy, w, h, w/h)
        from proposal boxes.
        """
        boxes = proposal_boxes.tensor  # (R, 4) in xyxy format
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]

        w = x2 - x1
        h = y2 - y1
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        aspect_ratio = w / (h + 1e-6)

        # Normalize by image size
        if isinstance(image_sizes, (list, tuple)):
            img_h = torch.tensor([s[0] for s in image_sizes],
                                 device=boxes.device, dtype=boxes.dtype)
            img_w = torch.tensor([s[1] for s in image_sizes],
                                 device=boxes.device, dtype=boxes.dtype)
            # For batched proposals, we use the first image size as reference
            img_h = img_h[0] if len(img_h) > 0 else 1.0
            img_w = img_w[0] if len(img_w) > 0 else 1.0
        else:
            img_h, img_w = image_sizes

        cx_norm = cx / (img_w + 1e-6)
        cy_norm = cy / (img_h + 1e-6)
        w_norm = w / (img_w + 1e-6)
        h_norm = h / (img_h + 1e-6)

        geo_features = torch.stack([cx_norm, cy_norm, w_norm, h_norm, aspect_ratio], dim=-1)
        return geo_features

    def forward(self, proposal_boxes, pred_proposal_deltas, gt_classes=None,
                image_sizes=None, training=True):
        """
        Args:
            proposal_boxes: Boxes object with all proposal boxes
            pred_proposal_deltas: (R, K*4) or (R, 4) raw deltas
            gt_classes: (R,) ground truth classes (training only)
            image_sizes: list of (h, w) tuples
            training: bool
        Returns:
            adapted_deltas: (R, K*4) or (R, 4) adapted deltas
            loss_dict: dict with optional distillation loss
        """
        geo_features = self.extract_geometric_features(proposal_boxes, image_sizes)
        loss_dict = {}

        if training and gt_classes is not None:
            self.prototype_bank.update(geo_features, gt_classes)

        prototypes, active_mask = self.prototype_bank.get_active_prototypes()

        if prototypes.shape[0] > 0:
            # Handle class-specific deltas (R, K*4) vs class-agnostic (R, 4)
            box_dim = 4
            if pred_proposal_deltas.shape[1] == box_dim:
                adapted_deltas = self.bbox_adapter(
                    geo_features, pred_proposal_deltas, prototypes, active_mask
                )
            else:
                # For class-specific, apply adapter to each class's deltas
                K = pred_proposal_deltas.shape[1] // box_dim
                deltas_reshaped = pred_proposal_deltas.view(-1, K, box_dim)
                adapted_list = []
                for k in range(K):
                    adapted_k = self.bbox_adapter(
                        geo_features, deltas_reshaped[:, k, :], prototypes, active_mask
                    )
                    adapted_list.append(adapted_k)
                adapted_deltas = torch.stack(adapted_list, dim=1).view(-1, K * box_dim)
        else:
            adapted_deltas = pred_proposal_deltas

        return adapted_deltas, loss_dict


def compute_distillation_loss(student_deltas, teacher_deltas, teacher_prototypes,
                              geo_features, smooth_l1_beta=0.0):
    """
    Geometric distillation loss (Eq. 8).
    Transfers geometric priors from base-trained teacher to student.
    """
    if teacher_prototypes.shape[0] == 0:
        return torch.tensor(0.0, device=student_deltas.device)

    proto_norm = F.normalize(teacher_prototypes, dim=-1)
    geo_norm = F.normalize(geo_features, dim=-1)
    similarity = geo_norm @ proto_norm.T
    weights = F.softmax(similarity, dim=-1)  # (R, C)

    loss = torch.tensor(0.0, device=student_deltas.device)
    for c in range(teacher_prototypes.shape[0]):
        w_c = weights[:, c]  # (R,)
        diff = smooth_l1_loss(
            student_deltas, teacher_deltas,
            smooth_l1_beta, reduction="none"
        )
        loss = loss + (w_c.unsqueeze(-1) * diff).sum()

    loss = loss / max(student_deltas.shape[0], 1)
    return loss
