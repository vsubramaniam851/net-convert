import os
import math
import hashlib
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from copy import deepcopy
from itertools import islice
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class CKA(object):
    def __init__(self, device: torch.device, unbiased: bool = False):
        self.device = device
        self.unbiased = unbiased

    def centering(self, K: torch.Tensor) -> torch.Tensor:
        K = K.float()
        return K - K.mean(dim = 0) - K.mean(dim = 1, keepdim = True) + K.mean()

    def linear_HSIC(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        X = X.float()
        Y = Y.float()
        Lx = X @ X.T
        Ly = Y @ Y.T
        Kc = self.centering(Lx)
        Lc = self.centering(Ly)
        n = X.shape[0]
        return (Kc * Lc).sum() / ((n - 1) ** 2)

    def hsic_unbiased(self, K, L):
        m = K.shape[0]
        if m < 4:
            raise ValueError('Unbiased HSIC requires at least four samples')
        K_tilde = K.clone().fill_diagonal_(0)
        L_tilde = L.clone().fill_diagonal_(0)
        HSIC_value = (
            (torch.sum(K_tilde * L_tilde.T))
            + (torch.sum(K_tilde) * torch.sum(L_tilde) / ((m - 1) * (m - 2)))
            - (2 * (K_tilde.sum(dim = 0) * L_tilde.sum(dim = 1)).sum() / (m - 2))
        )

        HSIC_value /= m * (m - 3)
        return HSIC_value

    def linear_unbiased_HSIC(self, X, Y):
        X, Y = X.float(), Y.float()
        return self.hsic_unbiased(X @ X.T, Y @ Y.T)

    @staticmethod
    def _global_rescale(Z, eps=1e-12):
        s = Z.abs().amax().detach().clamp_min(eps)
        return Z / s

    def linear_CKA(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        if X.ndim != 2 or Y.ndim != 2 or X.size(0) != Y.size(0) or X.size(0) < 2:
            raise ValueError('CKA needs two feature matrices with the same batch size of at least two')
        X = self._global_rescale(X.float())
        Y = self._global_rescale(Y.float())
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            if self.unbiased:
                K, L = X @ X.T, Y @ Y.T
                hsic_xy = self.hsic_unbiased(K, L)
                hsic_xx = self.hsic_unbiased(K, K)
                hsic_yy = self.hsic_unbiased(L, L)
            else:
                K = self.centering(X @ X.T) / (X.size(0) - 1)
                L = self.centering(Y @ Y.T) / (Y.size(0) - 1)
                hsic_xy = (K * L).sum()
                hsic_xx = K.square().sum()
                hsic_yy = L.square().sum()
            denom = hsic_xx.clamp_min(1e-12).sqrt() * hsic_yy.clamp_min(1e-12).sqrt()
            return (hsic_xy / denom).clamp(-1.0, 1.0)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev

    def loss(self, X, Y, mode = 'normal', exclude_cls = False):
        if mode == 'token_cka' and X.dim() == Y.dim() == 3:
            score = self.token_aligned_CKA(X, Y, exclude_cls = exclude_cls)
        else:
            score = self.linear_CKA(X, Y)
        if mode == 'normal':
            return 1.0 - score
        if mode == 'fancy':
            eps = 1e-6
            return 1.0 - torch.log1p(-score.clamp(0.0, 1.0 - eps)) / math.log(eps)
        if mode in ['log', 'token_cka']:
            eps = 1e-5 if mode == 'token_cka' else 1e-8
            return -torch.log(score.clamp_min(eps))
        raise ValueError(f'Unknown CKA loss: {mode}')

    def token_aligned_CKA(self, Ha, Hb, exclude_cls = False, center_batch=True, eps=1e-12):
        if isinstance(Ha, tuple):
            Ha = Ha[0]
        if isinstance(Hb, tuple):
            Hb = Hb[0]
        if exclude_cls:
            Ha = Ha[:, 1:, :]
            Hb = Hb[:, 1:, :]
        T = min(Ha.shape[1], Hb.shape[1])
        if T == 0 or Ha.size(0) != Hb.size(0) or Ha.size(0) < 2:
            raise ValueError('Token CKA needs matching batches of at least two and at least one shared token')
        Ha = self._global_rescale(Ha[:, :T, :].float())
        Hb = self._global_rescale(Hb[:, :T, :].float())
        if center_batch:
            Ha = Ha - Ha.mean(dim=0, keepdim=True)
            Hb = Hb - Hb.mean(dim=0, keepdim=True)
        Xa = Ha.transpose(0, 1).contiguous()
        Xb = Hb.transpose(0, 1).contiguous()
        Ka = torch.matmul(Xa, Xa.transpose(1, 2))
        Kb = torch.matmul(Xb, Xb.transpose(1, 2))
        Va = Ka.reshape(T, -1)
        Vb = Kb.reshape(T, -1)
        num = (Va * Vb).sum()
        den = torch.sqrt((Va * Va).sum().clamp_min(eps)) * torch.sqrt((Vb * Vb).sum().clamp_min(eps))
        return (num / den).clamp(-1.0, 1.0)

class DifferentiableKNN(object):
    def __init__(self, device, k, temperature = 500, metric = 'cosine', return_distributions = False, zscore_logits = True):
        if k < 1:
            raise ValueError('k must be positive')
        self.device = device
        self.k = k
        self.temperature = temperature
        self.metric = metric
        self.return_distributions = return_distributions
        self.zscore_logits = zscore_logits

    def _sim(self, x, eps = 1e-12):
        x = x.float()
        if self.metric == 'cosine':
            x = F.normalize(x, dim = -1, eps = eps)
            return x @ x.transpose(-1, -2)
        if self.metric == 'euclidean':
            norms = x.square().sum(dim = -1, keepdim = True)
            return -(norms + norms.transpose(-1, -2) - 2 * (x @ x.transpose(-1, -2))).clamp_min(0.0)
        raise ValueError('Expected cosine or euclidean similarity')

    def soft_topk(self, logits, k, temperature):
        values, indices = logits.topk(k, dim = -1)
        if temperature == 0.0:
            weights = torch.full_like(values, 1.0 / k)
        else:
            weights = F.softmax(values / temperature, dim = -1)
        return torch.zeros_like(logits).scatter(-1, indices, weights)

    def _topk_indices(self, S):
        n = S.size(-1)
        if self.k >= n:
            raise ValueError(f'k={self.k} must be smaller than the batch size {n}')
        mask = torch.eye(n, device = S.device, dtype = torch.bool)
        return S.masked_fill(mask, -torch.inf).topk(self.k, dim = -1).indices

    def _rowwise_standardize(self, z, eps = 1e-8):
        mean = z.mean(dim = -1, keepdim = True)
        std = z.std(dim = -1, keepdim = True)
        return (z - mean) / (std + eps)

    def soft_knn_alignment_topk(self, f, g):
        if f.size(0) != g.size(0) or self.k >= f.size(0):
            raise ValueError('Expected matching batches larger than k')
        mask = torch.eye(f.size(0), device = f.device, dtype = torch.bool)
        S_f = self._sim(f).masked_fill(mask, -torch.inf)
        S_g = self._sim(g).masked_fill(mask, -torch.inf)
        P = self.soft_topk(S_f, self.k, self.temperature)
        Q = self.soft_topk(S_g, self.k, self.temperature)
        score = (P * Q).sum(dim = 1).mean()
        return (score, P, Q) if self.return_distributions else score

    def diff_knn_loss(self, f, g):
        if f.dim() != 2 or g.dim() != 2 or f.size(0) != g.size(0):
            raise ValueError('DiffKNN needs two feature matrices with matching batch sizes')
        with torch.no_grad():
            S_g = self._sim(g)
            indices = self._topk_indices(S_g)
            z_g = S_g.gather(1, indices)
        S_f = self._sim(f)
        tau = max(float(self.temperature), 1e-8)
        if self.k == 1:
            mask = torch.eye(f.size(0), device = f.device, dtype = torch.bool)
            return F.cross_entropy(S_f.masked_fill(mask, -torch.inf) / tau, indices[:, 0])
        z_f = S_f.gather(1, indices)
        if self.zscore_logits:
            z_f = self._rowwise_standardize(z_f)
            z_g = self._rowwise_standardize(z_g)
        q = F.softmax(z_g / tau, dim = 1)
        return -(q * F.log_softmax(z_f / tau, dim = 1)).sum(dim = 1).mean()

    def _multilabel_loss(self, f, g, negative_weight, eps = 1e-8, return_per_token = False):
        if f.shape[:-1] != g.shape[:-1]:
            raise ValueError('DiffKNN requires matched examples')
        norm_eps = 1e-4 if f.dim() == 3 else 1e-12
        logits = self._sim(f, eps = norm_eps)
        with torch.no_grad():
            indices = self._topk_indices(self._sim(g, eps = norm_eps))
            targets = torch.zeros_like(logits).scatter_(-1, indices, 1.0)

        mask = torch.eye(f.size(-2), device = f.device, dtype = torch.bool)
        valid = ~mask
        if self.zscore_logits:
            count = f.size(-2) - 1
            mean = logits.masked_fill(mask, 0.0).sum(dim = -1, keepdim = True) / count
            centered = (logits - mean).masked_fill(mask, 0.0)
            var = centered.square().sum(dim = -1, keepdim = True) / count
            logits = centered / var.clamp_min(eps * eps).sqrt()

        logits = logits.masked_fill(mask, 0.0) / max(float(self.temperature), eps)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction = 'none')
        negatives = (1.0 - targets) * valid
        pos_loss = (bce * targets).sum(dim = -1) / self.k
        neg_loss = (bce * negatives).sum(dim = -1) / negatives.sum(dim = -1).clamp_min(1.0)
        per_row = (pos_loss + negative_weight * neg_loss) / (1.0 + negative_weight)
        loss = per_row.mean()
        if self.return_distributions:
            probs = torch.sigmoid(logits) * valid
            if return_per_token:
                return loss, per_row.mean(dim = -1), probs, targets
            return loss, probs, targets
        if return_per_token:
            return loss, per_row.mean(dim = -1)
        return loss

    def diff_knn_multilabel_loss(self, f, g, negative_weight = 1.0):
        return self._multilabel_loss(f, g, negative_weight)

    def token_aligned_diff_knn_multilabel_loss(self, Ha, Hb, exclude_cls = False, center_batch = True, negative_weight = 1.0,
                                               eps = 1e-8, return_per_token = False):
        if isinstance(Ha, tuple):
            Ha = Ha[0]
        if isinstance(Hb, tuple):
            Hb = Hb[0]
        if exclude_cls:
            Ha = Ha[:, 1:, :]
            Hb = Hb[:, 1:, :]

        T = min(Ha.size(1), Hb.size(1))
        if T == 0:
            raise ValueError('Token DiffKNN needs at least one shared token')
        Ha = Ha[:, :T, :].float()
        Hb = Hb[:, :T, :].float()
        if center_batch:
            Ha = Ha - Ha.mean(dim = 0, keepdim = True)
            Hb = Hb - Hb.mean(dim = 0, keepdim = True)
        return self._multilabel_loss(Ha.transpose(0, 1), Hb.transpose(0, 1), negative_weight, eps, return_per_token)

class PriorCKA(CKA):
    def center_kernel(self, k, activity = False):
        n = k.size(0)
        mask = ~torch.eye(n, device = k.device, dtype = torch.bool)
        k = k * mask
        if activity:
            v = k.sum(dim = 0) / (n - 2)
            k = (k - v[:, None] - v[None, :] + v.sum() / (n - 1)) * mask
            return k / k.norm().clamp_min(1e-12)
        k = (k - k.sum(dim = 0) / (n - 2) - k.sum(dim = 1, keepdim = True) / (n - 2)
             + k.sum() / ((n - 1) * (n - 2))) * mask
        return k / k.norm().clamp_min(1e-12)

    def linear_CKA(self, x, y):
        def kernel(z):
            z = z - z.mean(dim = 0)
            z = z / z.square().mean().sqrt().detach().clamp_min(1e-12)
            return self.center_kernel(z @ z.T / z.size(1))
        return (kernel(x) * kernel(y)).sum().clamp(-1.0, 1.0)

    def activity_loss(self, student, teacher, images):
        with torch.no_grad():
            counts = [(features(teacher, x.contiguous(memory_format = torch.channels_last), [4], True)[0] > 0).sum((2, 3)).double() / 49.0
                      for x in images[2:]]
            target = self.center_kernel(guide_target(counts, activity = True).repeat(2, 2), activity = True)
        active, pooled = [], []
        residual = None
        def capture(module, inputs):
            nonlocal residual
            residual = inputs[0].clone()
        handle = student.layer4[-1].relu.register_forward_pre_hook(capture)
        try:
            for x in images[:2]:
                z = features(student, x, [4], True)[0]
                pooled.append(z.mean((2, 3)))
                active.append(torch.sigmoid(residual * 4.0).mean((2, 3)))
        finally:
            handle.remove()
        a = torch.stack(active).double()
        a = F.normalize(a - a.mean(dim = 1, keepdim = True), dim = 2).flatten(0, 1)
        b = torch.cat(pooled).double()
        return 1.0 - 0.5 * ((self.center_kernel(a @ a.T, activity = True) * target).sum() + (self.center_kernel(b @ b.T, activity = True) * target).sum())

class PriorDiffKNN(DifferentiableKNN):
    def diff_knn_loss(self, f, g):
        n = f.size(0)
        mask = ~torch.eye(n, device = f.device, dtype = torch.bool)
        def distribution(z):
            z = F.normalize(z - z.mean(dim = 0), dim = 1)
            s = (z @ z.T)[mask].reshape(n, n - 1)
            s = s - s.mean(dim = 1, keepdim = True)
            s = s / s.square().mean(dim = 1, keepdim = True).clamp_min(1e-8).sqrt()
            threshold = s.topk(self.k, dim = 1).values[:, -1:]
            weights = F.logsigmoid((s - threshold) / self.temperature)
            return weights - torch.logsumexp(weights, dim = 1, keepdim = True)
        p, q = distribution(f), distribution(g)
        return (q.exp() * (q - p)).sum(dim = 1).mean()

class AlignmentDataset(Dataset):
    def __init__(self, dataset, indices, views, fixed = False, held = False):
        self.dataset = dataset
        self.indices = indices
        self.views = views
        self.fixed = fixed
        self.held = held
        self.state = None
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(224, scale = (0.25, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)], p = 0.8),
            transforms.RandomGrayscale(p = 0.2),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        image = self.dataset.loader(self.dataset.samples[i][0])
        if self.fixed or self.held:
            views = []
            for j in range(self.views):
                seed = 41000 + 2 * i + j % 2 + 10000000 * (j // 2) if self.held else 11760000000 + 6 * index + j
                torch.random.default_generator.manual_seed(seed)
                views.append(self.transform(image))
            return views
        views = [self.transform(image) for _ in range(2)]
        with torch.random.fork_rng(devices = []):
            if self.state is None:
                torch.random.default_generator.manual_seed((torch.initial_seed() + 10000000) % (2 ** 63 - 1))
            else:
                torch.random.set_rng_state(self.state)
            views.extend(self.transform(image) for _ in range(self.views - 2))
            self.state = torch.random.get_rng_state()
        return views

def alignment_loaders(args, vit, activity):
    dataset = torchvision.datasets.ImageFolder(os.path.join(args.data_dir, 'train'))
    order = torch.randperm(len(dataset), generator = torch.Generator().manual_seed(0))
    held, train = order[:4096], order[4096:]
    if activity:
        keep = torch.ones(len(dataset), dtype = torch.bool)
        keep[held] = False
        order = torch.randperm(len(dataset), generator = torch.Generator().manual_seed(41006))
        train = order[keep[order]][:128000]
    def loader(indices, shuffle, seed, validation):
        images = AlignmentDataset(dataset, indices.tolist(), 4 if vit else 6, activity, validation)
        return DataLoader(images, batch_size = args.rep_batch, shuffle = shuffle, drop_last = True, pin_memory = True,
                          generator = torch.Generator().manual_seed(seed), num_workers = args.num_workers, persistent_workers = True)
    return loader(train, not activity, args.seed + 10000, False), loader(held, False, 30000, True)

def moments(x):
    x = x.float()
    patches = x[:, 1:].transpose(1, 2) if x.dim() == 3 else x.flatten(2)
    var, mean = torch.var_mean(patches, dim = 2, unbiased = False)
    features = [mean, (var + 1e-6).sqrt()]
    if x.dim() == 3:
        features.append(x[:, 0])
    return torch.cat([F.normalize(z - z.mean(dim = 0), dim = 1, eps = 1e-8) for z in features], dim = 1)

def guide_target(views, activity = False):
    x = torch.stack(views).mean(dim = 0)
    x = F.normalize(x - x.mean(dim = 0), dim = 1, eps = 1e-8)
    values, vectors = torch.linalg.eigh(x @ x.T)
    values = values.clamp_min(0)
    weights = values / (values + values.mean().clamp_min(1e-8))
    if activity:
        return (vectors * weights) @ vectors.T
    return vectors * weights.sqrt()

def features(model, x, layers, last = False):
    if hasattr(model, 'layer1'):
        x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        blocks = [model.layer1, model.layer2, model.layer3, model.layer4]
    else:
        model = model.model
        x = torch.cat([model.class_token.expand(x.size(0), -1, -1), model._process_input(x)], dim = 1)
        x = model.encoder.dropout(x + model.encoder.pos_embedding)
        blocks = model.encoder.layers
    outputs = []
    for i in range(layers[-1]):
        x = blocks[i](x)
        if i + 1 in layers:
            outputs.append(x if last else moments(x))
    return outputs

def alignment_loss(student, teacher, images, layers, metric, vit, last):
    with torch.autocast('cuda', dtype = torch.bfloat16, enabled = vit and images[0].is_cuda):
        with torch.no_grad():
            endpoints = [3 * i for i in layers] if vit else layers
            guide = [features(teacher, x, endpoints) for x in images[-4:]]
        outputs = [features(student, x, layers, last) for x in images[:2]]
    targets = [guide_target(group) for group in zip(*guide)]
    if last:
        tokens = torch.cat([student.model.encoder.ln(x[0].float())[:, 0] for x in outputs])
        return torch.stack([metric(x, targets[0].contiguous()) for x in tokens.chunk(2)]).mean()
    return torch.stack([metric(torch.cat(x), y.repeat(2, 1)) for x, y in zip(zip(*outputs), targets)]).mean()

def alignment_stages(student, method):
    if hasattr(student, 'layer1'):
        if method == 'CKA':
            groups = [[p for m in student.modules() if isinstance(m, layer) for p in m.parameters()] for layer in (nn.Conv2d, nn.BatchNorm2d)]
            yield [4], groups, [0.0003, 0.003], 1000, False
        else:
            for i in (3, 4):
                layers = list(range(3, i + 1))
                params = [p for j in layers for p in getattr(student, f'layer{j}').parameters()]
                yield layers, [params], [0.0003], 500, False
    else:
        model = student.model
        for i in range(1, 6 if method == 'CKA' else 5):
            last = i == 5
            blocks = [model.conv_proj] + list(model.encoder.layers)[:2 if last else i]
            params = [p for block in blocks for p in block.parameters()] + [model.class_token, model.encoder.pos_embedding]
            yield [4] if last else list(range(1, i + 1)), [params], [0.0001], 25, last

def model_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()

def align_student(args, teacher, device):
    vit = args.model == 'vit_base'
    activity = not vit and args.repdist == 'CKA'
    torch.manual_seed(args.seed)
    if vit:
        if __package__:
            from .vits import make_vit_tiny
        else:
            from vits import make_vit_tiny
        student = make_vit_tiny().to(device)
    else:
        student = torchvision.models.resnet18(weights = None).to(device)
    stages = list(alignment_stages(student, args.repdist))
    args.alignment_steps = 0 if args.baseline else sum(stage[3] for stage in stages)
    if args.baseline:
        return student
    if args.repdist == 'CKA':
        cka = PriorCKA(device)
        metric = cka.activity_loss if activity else cka.loss
    else:
        metric = PriorDiffKNN(device, k = args.knn_k, temperature = args.knn_temp).diff_knn_loss
    teacher.eval().requires_grad_(False)
    student.eval()
    initial = model_hash(teacher)
    for model in (student, teacher):
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.track_running_stats = False
                module.train()
    train, held = alignment_loaders(args, vit, activity)
    for layers, groups, rates, steps, last in stages:
        student.requires_grad_(False)
        params = [p.requires_grad_(True) for group in groups for p in group]
        optimizer = torch.optim.AdamW([{'params': group, 'lr': lr} for group, lr in zip(groups, rates)], weight_decay = 0.0)
        def loss(batch):
            images = [x.to(device, non_blocking = True) for x in batch]
            if activity:
                return metric(student, teacher, images)
            return alignment_loss(student, teacher, images, layers, metric, vit, last)
        if not activity:
            before = deepcopy(student.state_dict())
            with torch.no_grad():
                start = sum(loss(x).item() for x in held) / len(held)
        warmup = max(1, int(0.1 * steps))
        if len(train) < steps:
            raise ValueError('Not enough ImageNet training images for alignment')
        for i, batch in enumerate(islice(train, steps)):
            factor = 0.1 + 0.9 * i / warmup if i < warmup else 0.5 * (1 + math.cos(math.pi * (i - warmup) / (steps - warmup)))
            for group, lr in zip(optimizer.param_groups, rates):
                group['lr'] = lr * factor
            optimizer.zero_grad(set_to_none = True)
            value = loss(batch)
            value.backward()
            nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite = True)
            optimizer.step()
        if not activity:
            with torch.no_grad():
                end = sum(loss(x).item() for x in held) / len(held)
            if not end < start:
                student.load_state_dict(before)
            print(f'{args.repdist} layers {layers}, initial loss {start}, final loss {end}')
    if model_hash(teacher) != initial:
        raise RuntimeError('The guide changed during alignment')
    for module in student.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.track_running_stats = True
    student.zero_grad(set_to_none = True)
    return student.requires_grad_(True).train()
