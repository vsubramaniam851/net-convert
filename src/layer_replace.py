import os
import numpy as np
import json
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import bitsandbytes.optim as bnb_optim
import contextlib
import timm
import transformers

from tqdm import tqdm
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention

if __package__:
    from .layer_registry import REPLACERS
    from .rep_sims import CKA, DifferentiableKNN, align_student
    from .modules import MemEffAttention
    from .dataloader import get_imagenet_dataloaders, get_text_dataloaders
    from .resnet_utils import build_alignment_rn50_rn18, get_resnet_trainables
    from .gpt2_models import gpt2_tiny, gpt2_small
    from .gpt2_utils import build_alignment_gpt2_small_to_large, get_gpt2_trainables
    from .rnn_utils import build_alignment_rnn_rn18
    from .vits import make_vit_tiny, make_vit_small, make_vit_base, make_vit_large
    from .vit_utils import build_alignment_vits, get_vit_trainables
    from .convnextv2_utils import build_alignment_convnextv2, get_convnextv2_trainables
else:
    from layer_registry import REPLACERS
    from rep_sims import CKA, DifferentiableKNN, align_student
    from modules import MemEffAttention
    from dataloader import get_imagenet_dataloaders, get_text_dataloaders
    from resnet_utils import build_alignment_rn50_rn18, get_resnet_trainables
    from gpt2_models import gpt2_tiny, gpt2_small
    from gpt2_utils import build_alignment_gpt2_small_to_large, get_gpt2_trainables
    from rnn_utils import build_alignment_rnn_rn18
    from vits import make_vit_tiny, make_vit_small, make_vit_base, make_vit_large
    from vit_utils import build_alignment_vits, get_vit_trainables
    from convnextv2_utils import build_alignment_convnextv2, get_convnextv2_trainables

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def target_modules(model, target_type):
    target_types = target_type if isinstance(target_type, tuple) else (target_type,)
    replacers = tuple(REPLACERS.get(t, ()) for t in target_types)
    for name, module in model.named_children():
        if isinstance(module, replacers):
            yield model, name, module, None
            continue
        for t in target_types:
            if type(module) is t or type(module).__name__ == t.__name__:
                yield model, name, module, t
                break
        else:
            yield from target_modules(module, target_types)

def list_target_layers(model, target_type):
    names = {id(module): name for name, module in model.named_modules()}
    return [(idx, names[id(module)]) for idx, (_, _, module, _) in enumerate(target_modules(model, target_type), start = 1)]

def extract_input_shapes(model, dummy_input, target_type):
    shapes = []
    hooks = []
    for _, _, module, _ in target_modules(model, target_type):
        shapes.append(None)
        hooks.append(module.register_forward_hook(lambda m, inp, out, i = len(shapes) - 1: shapes.__setitem__(i, tuple(inp[0].shape[1:]))))
    device = next(model.parameters()).device
    model.eval()
    try:
        with torch.no_grad():
            if isinstance(dummy_input, dict):
                model(**{k: v[:1].to(device) for k, v in dummy_input.items()})
            else:
                model(dummy_input[:1].to(device))
    finally:
        for h in hooks:
            h.remove()
    return shapes

def replace_nth_module(model, target_idx, input_shape, device, target_types, use_low_rank = True, rank = 1024, use_amp = False):
    for idx, (parent, name, layer, target) in enumerate(target_modules(model, target_types), start = 1):
        if idx == target_idx:
            if target is None:
                raise ValueError(f'Layer {target_idx} has already been replaced')
            replacement = REPLACERS[target]
            if target is nn.Conv2d:
                replacement = replacement[1] if isinstance(model, torchvision.models.ConvNeXt) else replacement[0]
            setattr(parent, name, replacement(layer, input_shape, device, low_rank = use_low_rank, rank = rank, amp = use_amp))
            print(f'Replaced {type(layer)} #{target_idx} at {parent}.{name}')
            return model
    raise IndexError(f'No layer {target_idx} for {target_types}')

def get_nth_module(model, n, target_type):
    for idx, (_, _, module, _) in enumerate(target_modules(model, target_type), start = 1):
        if idx == n:
            return module
    raise IndexError(f'No layer {n} for {target_type}')

def get_norm_after_module(model, n, target_type):
    target = get_nth_module(model, n, target_type)
    found = False
    for module in model.modules():
        if found and isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
            return module
        if module is target:
            found = True
    return target

def token_loss(args):
    if args.repdist in ['CKA', 'UCKA']:
        return args.cka_loss == 'token_cka'
    return args.repdist in ['DiffKNN', 'KNN'] and args.knn_loss == 'token_knn'

def layer_features(activation, tokens, token_avg, last_token, reshape_tokens = False):
    if isinstance(activation, tuple):
        activation = activation[0]
    if tokens:
        return activation
    if activation.dim() == 4 and (reshape_tokens or token_avg):
        activation = prep_spatial_tokens(activation)
    if last_token and activation.dim() == 3:
        activation = activation[:, -1]
    elif reshape_tokens:
        activation = activation.reshape(-1, activation.size(-1))
    elif token_avg and activation.dim() == 3:
        activation = activation.mean(dim = 1)
    return activation.reshape(activation.size(0), -1).float()

def representation_loss(args, cka, knn, fl, fo, grouped = False):
    tokens = token_loss(args)
    exclude_cls = args.replacement_type == 'progressive_align_vits' and fl.dim() == fo.dim() == 3
    if tokens:
        if fl.dim() == fo.dim() == 4:
            fl = prep_spatial_tokens(fl, pool_hw = args.pool_hw)
            fo = prep_spatial_tokens(fo, pool_hw = args.pool_hw)
        elif fl.dim() != 3 or fo.dim() != 3:
            fl = prep_flat(fl, pool_hw = args.pool_hw)
            fo = prep_flat(fo, pool_hw = args.pool_hw)
    if args.repdist in ['CKA', 'UCKA']:
        return cka.loss(fl, fo, mode = args.cka_loss, exclude_cls = exclude_cls)
    if args.repdist in ['DiffKNN', 'KNN']:
        if tokens and fl.dim() == 3:
            return knn.token_aligned_diff_knn_multilabel_loss(fl, fo, negative_weight = args.knn_neg_w)
        if grouped or tokens:
            return knn.diff_knn_multilabel_loss(fl, fo, negative_weight = args.knn_neg_w)
        return knn.diff_knn_loss(fl, fo)
    raise ValueError(f'Unknown representation loss: {args.repdist}')

def match_single_layer(args, index, orig_model, input_shapes, train_loader, device, target_type = nn.Conv2d, low_rank=True, rank=1024, epochs=5, lr=5e-3, 
                       distillation = False, temperature = 4, alpha = 0.5, token_avg = False, last_token = False, reshape_tokens = False):
    if args.use_amp:
        autocast = torch.autocast('cuda', dtype = torch.bfloat16)
    else:
        autocast = contextlib.nullcontext()
    replaced_model = copy.deepcopy(orig_model).to(device)
    input_shape = input_shapes[index - 1]
    replace_nth_module(replaced_model, index, input_shape, device, target_type,
                       use_low_rank=low_rank, rank=rank, use_amp = args.use_amp)
    replaced_model = replaced_model.to(device)

    module_o = get_nth_module(orig_model, index, target_type)
    module_l = get_nth_module(replaced_model, index, target_type)
    activations_o = {}
    activations_l = {}
    h_o = module_o.register_forward_hook(lambda m, i, o: activations_o.__setitem__('feat', o))
    h_l = module_l.register_forward_hook(lambda m, i, o: activations_l.__setitem__('feat', o))

    for p in replaced_model.parameters():
        p.requires_grad = False
    for p in module_l.parameters():
        p.requires_grad = True

    if not args.bit8_adam:
        optimizer = optim.AdamW([p for p in replaced_model.parameters() if p.requires_grad], lr = lr, weight_decay = 0.0, fused = True)
    else:
        optimizer = bnb_optim.AdamW8bit([p for p in replaced_model.parameters() if p.requires_grad], lr = lr, weight_decay = 0.0, eps = 1e-6)
    cka = CKA(device, unbiased = args.repdist == 'UCKA')
    knn = DifferentiableKNN(device, k = args.knn_k, temperature = args.knn_temp)
    tokens = token_loss(args)

    replaced_model.train()
    orig_model.eval()
    rep_losses = []
    for epoch in range(epochs):
        epoch_rep_losses = []
        for batch in tqdm(train_loader, desc = f'Layer {index} Rep Sim Epoch {epoch}', dynamic_ncols = True):
            if args.setting == 'imagenet':
                inputs = batch[0]['images'].permute(0, 3, 1, 2).to(device)
                labels = batch[0].get('labels')
            elif args.setting == 'text':
                inputs = {'input_ids': batch['input_ids'].to(device)}
                labels = None
            activations_o.clear(); activations_l.clear()
            
            if isinstance(inputs, dict):
                with autocast:
                    with torch.no_grad():
                        orig_output = orig_model(**inputs, use_cache = False)
                    output = replaced_model(**inputs, use_cache = False)
            else:
                with autocast:
                    with torch.no_grad():
                        orig_output = orig_model(inputs)
                    output = replaced_model(inputs)

            fo = layer_features(activations_o['feat'], tokens, token_avg, last_token, reshape_tokens)
            fl = layer_features(activations_l['feat'], tokens, token_avg, last_token, reshape_tokens)
            if not tokens and args.repdist in ['CKA', 'UCKA']:
                fo = fo / (fo.norm(dim = 1, keepdim = True) + 1e-8)
                fl = fl / (fl.norm(dim = 1, keepdim = True) + 1e-8)
            rep_sim_loss = representation_loss(args, cka, knn, fl, fo)

            if args.task_loss and labels is not None:
                rep_sim_loss = rep_sim_loss + args.task_penalty * F.cross_entropy(output, labels.reshape(-1).long().to(device))
            if distillation:
                teacher = getattr(orig_output, 'logits', orig_output)
                student = getattr(output, 'logits', output)
                kl = F.kl_div(F.log_softmax(student / temperature, dim = -1), F.softmax(teacher / temperature, dim = -1), reduction = 'batchmean')
                rep_sim_loss = rep_sim_loss * alpha + (1 - alpha) * kl * (temperature ** 2)

            optimizer.zero_grad(set_to_none = True)
            rep_sim_loss.backward()
            nn.utils.clip_grad_norm_(module_l.parameters(), max_norm = 1.0)
            optimizer.step()
            rep_losses.append(rep_sim_loss.item())
            epoch_rep_losses.append(rep_sim_loss.item())
        avg_train_loss = np.mean(epoch_rep_losses)
        print(f'Epoch {epoch}, Avg Loss {avg_train_loss}')

    h_o.remove()
    h_l.remove()

    return module_l.state_dict(), rep_losses

def match_all_layers(args, indices, orig, replaced_model, target_type, train_loader, device, 
                     lr = 1e-4, num_epochs = 10, rep_scheduler = False, token_avg = False, last_token = False,
                     reshape_tokens = False):
    if args.use_amp:
        autocast = torch.autocast('cuda', dtype = torch.bfloat16)
    else:
        autocast = contextlib.nullcontext()
    activations_o, activations_l = {}, {}
    hooks = []
    for idx in indices:
        if args.replace_norm:
            module_o = get_norm_after_module(orig, idx, target_type)
            module_l = get_norm_after_module(replaced_model, idx, target_type)
        else:
            module_o = get_nth_module(orig, idx, target_type)
            module_l = get_nth_module(replaced_model, idx, target_type)
        hooks.append(module_o.register_forward_hook(lambda m,i,o,idx=idx: activations_o.__setitem__(idx,o)))
        hooks.append(module_l.register_forward_hook(lambda m,i,o,idx=idx: activations_l.__setitem__(idx,o)))

    for p in replaced_model.parameters():
        p.requires_grad = False
    for idx in indices:
        module_l = get_nth_module(replaced_model, idx, target_type)
        for p in module_l.parameters():
            p.requires_grad = True
        
    for m in replaced_model.modules():
        if isinstance(m, nn.LayerNorm):
            for p in m.parameters():
                p.requires_grad = True

    if not args.bit8_adam:
        optimizer = optim.AdamW([p for p in replaced_model.parameters() if p.requires_grad], lr = lr, weight_decay = args.rep_wd, fused = True)
    else:
        print('Using 8-bit Adam!')
        optimizer = bnb_optim.AdamW8bit([p for p in replaced_model.parameters() if p.requires_grad], lr = lr, weight_decay = args.rep_wd, eps = 1e-6)
    scheduler = None
    if rep_scheduler:
        steps_per_epoch = len(train_loader)
        total_steps = num_epochs * steps_per_epoch
        if num_epochs > 5:
            warmup_epochs = 5
            print(f'Building scheduler with {warmup_epochs} epochs of warmup')
            warmup_steps = warmup_epochs * steps_per_epoch
            cosine_steps = total_steps - warmup_steps
        else:
            warmup_ratio = 0.03
            print(f'Building scheduler with {warmup_ratio}% steps of warmup')
            warmup_steps = int(warmup_ratio * total_steps)
            cosine_steps = total_steps - warmup_steps
        sched_warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor = 0.1, end_factor = 1.0, total_iters = warmup_steps)
        sched_cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = cosine_steps)  
        scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers = [sched_warmup, sched_cosine], milestones = [warmup_steps])
    cka = CKA(device, unbiased = args.repdist == 'UCKA')
    knn = DifferentiableKNN(device, k = args.knn_k, temperature = args.knn_temp)
    tokens = token_loss(args)

    layer_losses = {}

    replaced_model.train()
    orig.eval()
    for epoch in range(num_epochs):
        epoch_losses = []
        for batch in tqdm(train_loader, desc = f'Joint Rep Sim Epoch {epoch}', dynamic_ncols = True):
            if args.setting == 'imagenet':
                inputs = batch[0]['images'].permute(0, 3, 1, 2).to(device)
                labels = batch[0].get('labels')
            elif args.setting == 'text':
                inputs = {'input_ids': batch['input_ids'].to(device)}
                labels = None
            else:
                raise NotImplementedError()
            activations_o.clear(); activations_l.clear()

            if isinstance(inputs, dict):
                with autocast:
                    with torch.no_grad():
                        orig(**inputs, use_cache = False)
                    output = replaced_model(**inputs, use_cache = False)
            else:
                with autocast:
                    with torch.no_grad():
                        orig(inputs)
                    output = replaced_model(inputs)

            per_layer_loss = []
            for idx in indices:
                fo = layer_features(activations_o[idx], tokens, token_avg, last_token, reshape_tokens)
                fl = layer_features(activations_l[idx], tokens, token_avg, last_token, reshape_tokens)
                if not tokens:
                    fo = fo / (fo.norm(dim = 1, keepdim = True) + 1e-8)
                    fl = fl / (fl.norm(dim = 1, keepdim = True) + 1e-8)
                rep_sim_loss = representation_loss(args, cka, knn, fl, fo)
                per_layer_loss.append(rep_sim_loss)
                if f'Layer_{idx}' in layer_losses:
                    layer_losses[f'Layer_{idx}'].append(rep_sim_loss.item())
                else:
                    layer_losses[f'Layer_{idx}'] = [rep_sim_loss.item()]
            per_layer_loss = torch.stack(per_layer_loss, dim = 0)
            
            if args.layer_weight:
                if args.weighting_strategy == 'complicated':
                    with torch.no_grad():
                        Lvec = per_layer_loss.detach()
                        S = Lvec.sum() + 1e-12
                        rho = 0.20
                        w_prop = Lvec / S
                        w = (1.0 - rho) * w_prop + rho * (1.0 / Lvec.numel())
                
                    loss = torch.sum(w * per_layer_loss)
                else:
                    total_unweighted_loss = torch.sum(per_layer_loss)
                    w = per_layer_loss / total_unweighted_loss.clamp_min(1e-8)
                    loss = torch.sum(w * per_layer_loss)
            else:
                loss = torch.mean(per_layer_loss)

            if args.task_loss and labels is not None:
                task_loss = F.cross_entropy(output, labels.reshape(-1).long().to(device))
                loss += args.task_penalty * task_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in replaced_model.parameters() if p.requires_grad], max_norm=0.3)
            optimizer.step()
                
            if scheduler:
                scheduler.step()

            epoch_losses.append(loss.item())
        epoch_layer_losses = {layer:np.mean(values[-len(train_loader):]) for layer,values in layer_losses.items()}
        print(f'Epoch {epoch}, layer losses: {epoch_layer_losses}')
        print(f'Epoch {epoch} avg loss: {np.mean(epoch_losses):.4f}')

    for h in hooks:
        h.remove()

    return replaced_model, layer_losses

def effective_rank(X):
    _, S, _ = torch.svd_lowrank(X.float(), q=min(X.shape[0], X.shape[1], 100))
    S = S / (S.sum() + 1e-8)
    entropy = -(S * torch.log(S + 1e-8)).sum()
    return torch.exp(entropy)

def prep_spatial_tokens(z, pool_hw = None):
    if isinstance(z, tuple):
        z = z[0]
    assert z.dim() == 4
    if pool_hw is not None and pool_hw > 0:
        z = F.adaptive_avg_pool2d(z, (pool_hw, pool_hw))
    B, C, H, W = z.shape
    return z.permute(0, 2, 3, 1).reshape(B, H * W, C).contiguous()

def prep_flat(z, pool_hw = None):
    if isinstance(z, tuple):
        z = z[0]
    if z.dim() == 4 and pool_hw is not None and pool_hw > 0:
        z = F.adaptive_avg_pool2d(z, (pool_hw, pool_hw))
    return z.reshape(z.size(0), -1)

def freeze_alignment_heads(model):
    for name in ['fc', 'classifier', 'head', 'heads']:
        if hasattr(model, name):
            mod = getattr(model, name)
            if isinstance(mod, nn.Module):
                for p in mod.parameters():
                    p.requires_grad = False

def freeze_bn_eval(model):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()

def match_all_groups(args, group_ids, orig, replaced_model, orig_hook_modules, repl_hook_modules,
                     train_loader, device, lr = 1e-4, num_epochs = 10, rep_scheduler = False,
                     extra_trainable_modules = None, extra_trainable_params = None,
                     token_avg = False, student_init_state = None, max_stage_steps = None,
                     rep_val_loader = None):
    activations_o, activations_l = {}, {}
    if args.use_amp:
        autocast = torch.autocast('cuda', dtype = torch.bfloat16)
    else:
        autocast = contextlib.nullcontext()
    hooks = []
    teacher_target_counts = {}
    for gid in group_ids:
        mo = orig_hook_modules[gid]
        print(f'Group {gid} teacher target modules: {mo}')
        ml = repl_hook_modules[gid]
        if isinstance(mo, (list, tuple)):
            teacher_target_counts[gid] = len(mo)
            for j, m in enumerate(mo):
                hooks.append(m.register_forward_hook(lambda m, i, o, gid=gid, j=j: activations_o.__setitem__((gid, j), o)))
        else:
            teacher_target_counts[gid] = 1
            hooks.append(mo.register_forward_hook(lambda m, i, o, gid=gid: activations_o.__setitem__((gid, 0), o)))
        hooks.append(ml.register_forward_hook(lambda m, i, o, gid=gid: activations_l.__setitem__(gid, o)))
    print(f'Teacher target counts per group: {teacher_target_counts}')
    if args.align_mix < 1.0:
        stage_start_state = copy.deepcopy(replaced_model.state_dict())
    for p in replaced_model.parameters():
        p.requires_grad = False
    for gid in group_ids:
        for p in repl_hook_modules[gid].parameters():
            p.requires_grad = True

    if extra_trainable_modules is not None:
        for mod in extra_trainable_modules:
            for p in mod.parameters():
                p.requires_grad = True

    if extra_trainable_params is not None:
        for p in extra_trainable_params:
            p.requires_grad = True

    freeze_alignment_heads(replaced_model)
    if args.freeze_bn_stats_align:
        freeze_bn_eval(replaced_model)
    trainable_params = [p for p in replaced_model.parameters() if p.requires_grad]

    if not args.bit8_adam:
        optimizer = optim.AdamW(trainable_params, lr = lr, weight_decay = args.rep_wd, fused = True)
    else:
        optimizer = bnb_optim.AdamW8bit(trainable_params, lr = lr, weight_decay = args.rep_wd, eps = 1e-6)

    scheduler = None
    if rep_scheduler:
        steps_per_epoch = len(train_loader)
        total_steps = num_epochs * steps_per_epoch if max_stage_steps is None else max_stage_steps
        warmup_ratio = 0.1 if max_stage_steps is not None else 0.3
        print(f'Building scheduler with {warmup_ratio}% steps of warmup')
        warmup_steps = int(warmup_ratio * total_steps)
        cosine_steps = max(1, total_steps - warmup_steps)
        sched_warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor = 0.1, end_factor = 1.0, total_iters = warmup_steps)
        sched_cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = cosine_steps)  
        scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers = [sched_warmup, sched_cosine], milestones = [warmup_steps])

    cka = CKA(device, unbiased = args.repdist == 'UCKA')
    knn = DifferentiableKNN(device, k = args.knn_k, temperature = args.knn_temp)
    is_token_loss = token_loss(args)
    group_losses = {} 
    orig.eval()
    global_step = 0

    def _unpack_alignment_batch(batch):
        if args.setting == 'imagenet':
            inputs = batch[0]['images'].permute(0, 3, 1, 2).to(device)
            labels = batch[0].get('labels', None)
            if labels is not None:
                labels = labels.reshape(-1).long().to(device)
        elif args.setting == 'text':
            inputs = {'input_ids': batch['input_ids'].to(device)}
            if 'attention_mask' in batch:
                inputs['attention_mask'] = batch['attention_mask'].to(device)
            if 'token_type_ids' in batch:
                inputs['token_type_ids'] = batch['token_type_ids'].to(device)
            labels = None
        else:
            raise NotImplementedError()
        return inputs, labels

    def _input_batch_size(inputs):
        if isinstance(inputs, dict):
            return inputs['input_ids'].size(0)
        return inputs.size(0)

    def _call_model(model, inputs):
        try:
            return model(**inputs, use_cache = False)
        except TypeError:
            return model(**inputs)

    def _forward_alignment_batch(inputs):
        activations_o.clear()
        activations_l.clear()
        if isinstance(inputs, dict):
            with autocast:
                with torch.no_grad():
                    _call_model(orig, inputs)
                output = _call_model(replaced_model, inputs)
            input_ref = inputs
        else:
            with autocast:
                with torch.no_grad():
                    orig(inputs)
                output = replaced_model(inputs)
            input_ref = inputs
        return output, input_ref

    def _attention_mask(input_ref):
        if isinstance(input_ref, dict) and 'attention_mask' in input_ref:
            return input_ref['attention_mask']
        return None

    def _token_average(z, input_ref, batch_size):
        mask = _attention_mask(input_ref)
        if z.dim() == 4:
            z = prep_spatial_tokens(z, pool_hw = args.pool_hw)
        if z.dim() <= 2:
            return z.reshape(batch_size, -1)
        if z.dim() == 3 and mask is not None and mask.size(1) == z.size(1):
            mask = mask.to(z.device).unsqueeze(-1).to(z.dtype)
            return (z * mask).sum(dim = 1).reshape(batch_size, -1) / mask.sum(dim = 1).clamp_min(1.0)
        return torch.mean(z, dim = 1).reshape(batch_size, -1)

    def _compute_per_group_loss(input_ref, append_group_losses = False):
        per_group_loss = []
        batch_size = _input_batch_size(input_ref)
        for i, gid in enumerate(group_ids):
            fl = activations_l[gid]
            if isinstance(fl, tuple):
                fl = fl[0]
            if args.post_activation:
                fl = F.relu(fl)
            if not is_token_loss:
                if not token_avg:
                    fl = prep_flat(fl, pool_hw = args.pool_hw)
                else:
                    fl = _token_average(fl, input_ref, batch_size)
            m = teacher_target_counts[gid]
            target_losses = []
            for j in range(m):
                fo_raw = activations_o[(gid, j)]
                if isinstance(fo_raw, tuple):
                    fo_raw = fo_raw[0]
                if args.post_activation:
                    fo_raw = F.relu(fo_raw)
                if not is_token_loss:
                    if not token_avg:
                        fo = prep_flat(fo_raw, pool_hw = args.pool_hw)
                    else:
                        fo = _token_average(fo_raw, input_ref, batch_size)
                else:
                    fo = fo_raw
                target_losses.append(representation_loss(args, cka, knn, fl, fo, grouped = True))
            target_losses = torch.stack(target_losses, dim = 0)
            if m == 1:
                rep_sim_loss = target_losses[0]
            else:
                rep_sim_loss = target_losses.mean()
            if append_group_losses:
                group_losses.setdefault(f'Group_{gid}', []).append(rep_sim_loss.item())
            per_group_loss.append(rep_sim_loss)
        return torch.stack(per_group_loss, dim = 0)

    def _compute_rep_val_loss(rep_val_inputs):
        was_training = replaced_model.training
        replaced_model.eval()
        with torch.no_grad():
            _output, input_ref = _forward_alignment_batch(rep_val_inputs)
            per_group_loss = _compute_per_group_loss(input_ref, append_group_losses = False)
            rep_val_loss = torch.mean(per_group_loss).item()
        if was_training:
            replaced_model.train()
            if args.freeze_bn_stats_align:
                freeze_bn_eval(replaced_model)
        return rep_val_loss
    
    rep_val_source = train_loader if rep_val_loader is None else rep_val_loader
    rep_val_batch = next(iter(rep_val_source))
    rep_val_inputs, _rep_val_labels = _unpack_alignment_batch(rep_val_batch)
    rep_val_interval = getattr(args, 'rep_val_interval', 50)
    rep_val_interval = max(1, rep_val_interval)
    best_unweighted = _compute_rep_val_loss(rep_val_inputs)
    best_state = copy.deepcopy(replaced_model.state_dict())
    print(f'Initial rep-val alignment loss {best_unweighted:.6f}')
    for epoch in range(num_epochs):
        epoch_losses = []
        for step, batch in enumerate(tqdm(train_loader, desc=f'Joint Rep Sim (groups) Epoch {epoch}', dynamic_ncols=True)):
            if max_stage_steps is not None and global_step >= max_stage_steps:
                break
            inputs, labels = _unpack_alignment_batch(batch)
            replaced_model.train()
            if args.freeze_bn_stats_align:
                freeze_bn_eval(replaced_model)
            output, input_ref = _forward_alignment_batch(inputs)
            per_group_loss = _compute_per_group_loss(input_ref, append_group_losses = True)
            if args.layer_weight:
                if args.weighting_strategy == 'complicated':
                    with torch.no_grad():
                        Lvec = per_group_loss.detach()
                        S = Lvec.sum() + 1e-12
                        rho = 0.20
                        w_prop = Lvec / S
                        w = (1.0 - rho) * w_prop + rho * (1.0 / Lvec.numel())
                
                    loss = torch.sum(w * per_group_loss)
                else:
                    total_unweighted_loss = torch.sum(per_group_loss)
                    w = per_group_loss / total_unweighted_loss.clamp_min(1e-8)
                    loss = torch.sum(w * per_group_loss)
            else:
                if args.rep_agg == 'sum':
                    loss = torch.sum(per_group_loss)
                else:
                    loss = torch.mean(per_group_loss)
            if args.anchor_to_init:
                anchor = torch.tensor(0.0, device=device)
                for name, p in replaced_model.named_parameters():
                    if p.requires_grad:
                        p0 = student_init_state[name].to(device)
                        anchor = anchor + (p - p0).pow(2).mean()
                loss = loss + args.anchor_lambda * anchor

            if args.task_loss and labels is not None:
                task_loss = F.cross_entropy(output, labels)
                loss = loss + task_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, max_norm = 1.0)
            optimizer.step()
            if scheduler:
                scheduler.step()
            global_step += 1
            last_step = epoch + 1 == num_epochs and step + 1 == len(train_loader)
            if last_step or global_step % rep_val_interval == 0 or (max_stage_steps is not None and global_step >= max_stage_steps):
                current_rep_val = _compute_rep_val_loss(rep_val_inputs)
                if current_rep_val < best_unweighted:
                    best_unweighted = current_rep_val
                    best_state = copy.deepcopy(replaced_model.state_dict())

            epoch_losses.append(loss.item())
        print(f'Epoch {epoch} avg loss: {np.mean(epoch_losses):.4f}')
        if max_stage_steps is not None and global_step >= max_stage_steps:
            print(f'Reached max_stage_steps={max_stage_steps}, stopping alignment early.')
            break

    replaced_model.load_state_dict(best_state)
    print(f'Best alignment loss {best_unweighted:.6f}')
    if args.align_mix < 1.0:
        with torch.no_grad():
            current_state = replaced_model.state_dict()
            mixed_state = copy.deepcopy(current_state)
            for name, val in current_state.items():
                if name in stage_start_state and torch.is_floating_point(val):
                    mixed_state[name] = stage_start_state[name].to(val.device) + args.align_mix * (val - stage_start_state[name].to(val.device))
            replaced_model.load_state_dict(mixed_state)
        print(f'Mixed best alignment weights with stage start using align_mix={args.align_mix}')
    for h in hooks:
        h.remove()
    return replaced_model, group_losses

def maybe_restrict_schedule(schedule, args, tag = 'alignment'):
    if args.indices is None or len(args.indices) == 0:
        return schedule

    keep = set(args.indices)
    restricted = [g for g in schedule if g in keep]
    print(f'[{tag}] restricted gids: {restricted}')

    if len(restricted) == 0:
        raise ValueError(f'No alignment gids survived args.indices={args.indices}')

    return restricted

def progressive_align_resnet(args, teacher_rn50, student_rn18, train_loader, val_loader, device):
    '''
    Progressive alignment: introduce RN18 blocks one-by-one (unfreeze), and at each
    step jointly CKA-match all introduced RN18 blocks to their paired ResNet groups.
    ResNet stays fixed; RN18 is the model being trained.
    '''
    schedule, teacher_hook_modules, student_hook_modules = build_alignment_rn50_rn18(teacher_rn50, student_rn18, 
                                                                                     anchor = args.resnet_anchor,
                                                                                     supervise_all_convs = args.supervise_blocks,
                                                                                     like_with_like = args.like_convs)
    schedule = maybe_restrict_schedule(schedule, args, tag = 'RN18<-TeacherResNet')
    print(f'[RN18←TeacherResNet] Progressive schedule ({len(schedule)} steps):', schedule)

    teacher_rn50 = teacher_rn50.to(device).eval()
    student_rn18 = student_rn18.to(device)
    if args.compare_weights:
        old_student_rn18 = copy.deepcopy(student_rn18)
    student_init = copy.deepcopy(student_rn18.state_dict()) if args.anchor_to_init else None

    num_steps = len(schedule)
    lrs = args.progressive_lrs
    epochs = args.progressive_epochs
    if len(lrs) < num_steps:     
        lrs += [lrs[-1]] * (num_steps - len(lrs))
    if len(epochs) < num_steps:  
        epochs += [epochs[-1]] * (num_steps - len(epochs))

    log_json = {}

    if args.joint_rn:
        stage_specs = [('Joint', schedule, lrs[0], epochs[0])]
    else:
        stage_specs = []
        for step_idx in range(num_steps):
            stage_specs.append((f'Stage_{step_idx+1}', schedule[:step_idx + 1], lrs[step_idx], epochs[step_idx]))

    for stage_name, active_gids, lr, num_epochs in stage_specs:
        extra_trainables = get_resnet_trainables(student_rn18, active_gids, context_blocks = args.train_context_blocks)
        print(f'\n===== RN18←TeacherResNet {stage_name} | active groups: {active_gids} =====')
        student_rn18, stage_losses = match_all_groups(
            args, active_gids, teacher_rn50, student_rn18,
            teacher_hook_modules, student_hook_modules,
            train_loader, device,
            lr = lr, num_epochs = num_epochs,
            rep_scheduler = args.rep_scheduler,
            extra_trainable_modules = extra_trainables,
            student_init_state = student_init,
            max_stage_steps = args.max_stage_steps,
            rep_val_loader = val_loader
        )
        log_json[stage_name] = stage_losses
        if args.compare_weights:
            sdA = old_student_rn18.state_dict()
            sdB = student_rn18.state_dict()
            rows = []
            for name, weight in sdA.items():
                if name.endswith('.weight') and weight.ndim == 4:
                    a, b = weight.cpu().float(), sdB[name].cpu().float()
                    diff = a - b
                    rows.append({'name': name, 'shape': tuple(a.shape), 'diff_mean': diff.mean().item(),
                                 'diff_std': diff.std(unbiased = False).item(), 'diff_rms': diff.square().mean().sqrt().item(),
                                 'std_a': a.std(unbiased = False).item(), 'std_b': b.std(unbiased = False).item()})
            for r in sorted(rows, key=lambda d: d['diff_rms'], reverse=True)[:10]:
                print(r['name'], r['shape'], 'diff_mean', r['diff_mean'], 'diff_std', r['diff_std'], 'diff_rms', r['diff_rms'], 
                      'std_a', r['std_a'], 'std_b', r['std_b'])
    return student_rn18, log_json

def progressive_align_vit(args, teacher_vit, student_vit, train_loader, val_loader, device):
    schedule, teacher_hook_modules, student_hook_modules = build_alignment_vits(teacher_vit, student_vit, like_with_like = args.like_vit, 
                                                                                end_only = args.vit_endonly, branch_end = args.vit_branch_end)    
    schedule = maybe_restrict_schedule(schedule, args, tag = 'ViT<-TeacherViT')
    print(f'[ViT←TeacherViT] Progressive schedule ({len(schedule)} steps):', schedule)
    teacher_vit = teacher_vit.to(device).eval()
    student_vit = student_vit.to(device)
    student_init = copy.deepcopy(student_vit.state_dict()) if args.anchor_to_init else None
    num_steps = len(schedule)
    lrs = list(args.progressive_lrs)
    epochs = list(args.progressive_epochs)
    if len(lrs) < num_steps:
        lrs += [lrs[-1]] * (num_steps - len(lrs))
    if len(epochs) < num_steps:
        epochs += [epochs[-1]] * (num_steps - len(epochs))
    log_json = {}
    if args.joint_vit:
        stage_specs = [('Joint', schedule, lrs[0], epochs[0])]
    else:
        stage_specs = []
        for step_idx in range(num_steps):
            stage_specs.append((f'Stage_{step_idx+1}', schedule[:step_idx + 1], lrs[step_idx], epochs[step_idx]))
    for stage_name, active_gids, lr, num_epochs in stage_specs:
        extra_trainables, extra_trainable_params = get_vit_trainables(student_vit, active_gids, end_only = args.vit_endonly or args.vit_branch_end, 
                                                                      context_blocks = args.train_context_blocks)
        print(f'\n===== ViT←TeacherViT {stage_name} | active groups: {active_gids} =====')
        student_vit, stage_losses = match_all_groups(args, active_gids, teacher_vit, student_vit, 
                                                     teacher_hook_modules, student_hook_modules, train_loader, device,
                                                     lr = lr, num_epochs = num_epochs, rep_scheduler = args.rep_scheduler, 
                                                     extra_trainable_modules = extra_trainables, extra_trainable_params = extra_trainable_params, 
                                                     student_init_state = student_init, max_stage_steps = args.max_stage_steps,
                                                     rep_val_loader = val_loader)
        log_json[stage_name] = stage_losses
    return student_vit, log_json

def progressive_align_cnxv2(args, teacher_cnxv2, student_cnxv2, train_loader, val_loader, device):
    schedule, teacher_hook_modules, student_hook_modules = build_alignment_convnextv2(teacher_cnxv2, student_cnxv2)
    schedule = maybe_restrict_schedule(schedule, args, tag = 'ConvNeXtV2←TeacherConvNeXtV2')
    print(f'[ConvNeXtV2←TeacherConvNeXtV2] Progressive schedule ({len(schedule)} steps):', schedule)
    teacher_cnxv2 = teacher_cnxv2.to(device).eval()
    student_cnxv2 = student_cnxv2.to(device)
    student_init = copy.deepcopy(student_cnxv2.state_dict()) if args.anchor_to_init else None
    num_steps = len(schedule)
    lrs = list(args.progressive_lrs)
    epochs = list(args.progressive_epochs)
    if len(lrs) < num_steps:
        lrs += [lrs[-1]] * (num_steps - len(lrs))
    if len(epochs) < num_steps:
        epochs += [epochs[-1]] * (num_steps - len(epochs))
    log_json = {}
    if args.joint_cnxv2:
        stage_specs = [('Joint', schedule, lrs[0], epochs[0])]
    else:
        stage_specs = []
        for step_idx in range(num_steps):
            stage_specs.append((f'Stage_{step_idx+1}', schedule[:step_idx + 1], lrs[step_idx], epochs[step_idx]))
    for stage_name, active_gids, lr, num_epochs in stage_specs:
        extra_trainables = get_convnextv2_trainables(student_cnxv2, active_gids)
        print(f'\n===== ConvNeXtV2←TeacherConvNeXtV2 {stage_name} | active groups: {active_gids} =====')
        student_cnxv2, stage_losses = match_all_groups(args, active_gids, teacher_cnxv2, student_cnxv2, 
                                                     teacher_hook_modules, student_hook_modules, train_loader, device,
                                                     lr = lr, num_epochs = num_epochs, rep_scheduler = args.rep_scheduler, 
                                                     extra_trainable_modules = extra_trainables, student_init_state = student_init, 
                                                     max_stage_steps = args.max_stage_steps, rep_val_loader = val_loader)
        log_json[stage_name] = stage_losses
    return student_cnxv2, log_json

def progressive_align_gpt2_small_to_large(args, teacher_gpt2l, student_gpt2s, train_loader, device, group_size = 3):
    schedule, teacher_hook_modules, student_hook_modules = build_alignment_gpt2_small_to_large(teacher_gpt2l, student_gpt2s, group_size = group_size,
                                                                                               include_embedding = True, include_final_ln = True)
    print(f'[GPT2←Teacher-GPT2] Progressive schedule ({len(schedule)} steps, group_size={group_size}): {schedule}')
    schedule = maybe_restrict_schedule(schedule, args, tag = 'GPT2<-TeacherGPT2')
    print(f'[GPT2←TeacherGPT2] Progressive schedule ({len(schedule)} steps, max_teacher_per_group={group_size}): {schedule}')
    
    teacher_gpt2l = teacher_gpt2l.to(device).eval()
    student_gpt2s = student_gpt2s.to(device)
    if hasattr(teacher_gpt2l, 'config'):
        teacher_gpt2l.config.use_cache = False
    if hasattr(student_gpt2s, 'config'):
        student_gpt2s.config.use_cache = False

    try:
        student_gpt2s.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {'use_reentrant': False})
    except TypeError:
        student_gpt2s.gradient_checkpointing_enable()
    except Exception:
        pass
    
    if hasattr(student_gpt2s, 'enable_input_require_grads'):
        try:
            student_gpt2s.enable_input_require_grads()
        except:
            pass
    student_init = copy.deepcopy(student_gpt2s.state_dict()) if args.anchor_to_init else None

    num_steps = len(schedule)
    lrs = list(args.progressive_lrs)
    epochs = list(args.progressive_epochs)
    if len(lrs) < num_steps:
        lrs += [lrs[-1]] * (num_steps - len(lrs))
    if len(epochs) < num_steps: 
        epochs += [epochs[-1]] * (num_steps - len(epochs))
    
    log_json = {}
    for step_idx in range(num_steps):
        active_gids = schedule[:step_idx + 1]
        print(f'\n===== GPT2←TeacherGPT2 Alignment Step {step_idx+1}/{num_steps} | active groups: {active_gids} =====')
        stage_trainables = get_gpt2_trainables(student_gpt2s, active_gids)
        student_gpt2s, stage_losses = match_all_groups(args, active_gids, teacher_gpt2l, student_gpt2s, teacher_hook_modules, student_hook_modules, train_loader, device, 
                                                       lr = lrs[step_idx], num_epochs = epochs[step_idx], rep_scheduler = args.rep_scheduler, 
                                                       extra_trainable_modules = stage_trainables, token_avg = args.token_avg, student_init_state = student_init,
                                                       max_stage_steps = args.max_stage_steps
        )
        log_json[f'Stage_{step_idx+1}'] = stage_losses

    return student_gpt2s, log_json

def progressive_align_rnn_to_rn18(args, teacher_rnn, student_rn18, train_loader, device):
    schedule, teacher_hooks, student_hooks = build_alignment_rnn_rn18(teacher_rnn, student_rn18)
    print('[RN18←RNN] Progressive schedule:', schedule)

    teacher_rnn = teacher_rnn.to(device).eval()
    student_rn18 = student_rn18.to(device)

    lrs = args.progressive_lrs
    epochs = args.progressive_epochs
    if len(lrs) < len(schedule):
        lrs += [lrs[-1]] * (len(schedule) - len(lrs))
    if len(epochs) < len(schedule):
        epochs += [epochs[-1]] * (len(schedule) - len(epochs))
    print(epochs)
    print(lrs)

    log_json = {}

    for step_idx in range(len(schedule)):
        active = schedule[:step_idx + 1]
        print(f'\n===== RN18←RNN Alignment Step {step_idx+1}/{len(schedule)} | active groups: {active} =====')
        student_rn18, stage_losses = match_all_groups(
            args, active, teacher_rnn, student_rn18,
            teacher_hooks, student_hooks,
            train_loader, device,
            lr=lrs[step_idx], num_epochs=epochs[step_idx],
            rep_scheduler=getattr(args, 'rep_scheduler', False)
        )
        log_json[f'Stage_{step_idx+1}'] = stage_losses

    return student_rn18, log_json

def layer_replace(args, orig, indices, replacement_type = 'independent', low_rank = True, rank = 1024):
    if getattr(args, 'alignment', False):
        return align_student(args, orig, device)
    log_json = {}
    torch.cuda.empty_cache()
    if args.setting == 'imagenet':
        train_loader, val_loader = get_imagenet_dataloaders(args.imagenet, batch_size = args.rep_batch, data_dir = args.data_dir)
    elif args.setting == 'text':
        train_loader, val_loader, _, _ = get_text_dataloaders(args.model, batch_size = args.rep_batch, seq_len = args.seq_len, num_workers = args.num_workers)
    else:
        raise NotImplementedError()
    
    grouped = replacement_type.startswith('progressive_align_')
    last_token = False
    if args.target_type == 'conv' and args.setting == 'imagenet':
        target_type = nn.Conv2d
    elif args.target_type == 'vit':
        target_type = nn.Linear
    elif args.target_type == 'mematt':
        target_type = MemEffAttention
    elif args.target_type == 'attention' or args.setting == 'text':
        target_type = GPT2Attention
        if not grouped and args.repdist in ['KNN', 'DiffKNN']:
            last_token = True
            args.token_avg = False
            print('Setting last_token to True...')
    elif args.target_type == 'rnn':
        target_type = nn.RNN
    else:
        raise NotImplementedError
    print(f'{args.target_type} layers:')
    potential_layers = list_target_layers(orig, target_type)
    print(f'{len(potential_layers)} layers for replacement')
    for idx, name in potential_layers:
        print(f'  {idx}: {name}')
    print('Replacing indices', indices)

    if not grouped and indices is None:
        if not args.baseline:
            raise ValueError('Specify --indices for individual layer replacement')
        indices = []
    if not grouped and args.setting == 'imagenet':
        batch = next(iter(train_loader))
        dummy_input = batch[0]['images'][:1].permute(0, 3, 1, 2)
        input_shapes = extract_input_shapes(orig, dummy_input = dummy_input, target_type = target_type)
        print('Extracted following input shapes:', input_shapes, len(input_shapes))
    else:
        input_shapes = [None] * len(potential_layers)

    ranks = [rank] * len(input_shapes)
    if not grouped:
        if any(idx < 1 or idx > len(input_shapes) for idx in indices):
            raise ValueError(f'Layer indices must be between 1 and {len(input_shapes)}')
        if args.ranks is not None:
            if len(args.ranks) == len(indices):
                for idx, value in zip(indices, args.ranks):
                    ranks[idx - 1] = value
            elif len(args.ranks) == len(input_shapes):
                ranks = args.ranks
            else:
                raise ValueError('Specify one rank per selected layer or one per target layer')

    if args.baseline:
        if not grouped:
            replace_model_final = copy.deepcopy(orig).to(device)
            for idx in indices:
                input_shape = input_shapes[idx - 1]
                replace_nth_module(replace_model_final, idx, input_shape, device, target_type, use_low_rank=low_rank, rank=ranks[idx - 1], use_amp = args.use_amp)
        elif replacement_type == 'progressive_align_resnet':
            replace_model_final = torchvision.models.resnet18(pretrained = False).to(device)
        elif replacement_type == 'progressive_align_vits':
            if args.student_vit == 'vit_tiny':
                replace_model_final = make_vit_tiny()
            elif args.student_vit == 'vit_small':
                replace_model_final = make_vit_small()
            elif args.student_vit == 'vit_base':
                replace_model_final = make_vit_base()
            else:
                replace_model_final = make_vit_large()
        elif replacement_type == 'progressive_align_cnxv2':
            if args.student_cnxv2 == 'cnx2_atto':
                replace_model_final = timm.create_model('convnextv2_atto.fcmae_ft_in1k', pretrained = False)
            elif args.student_cnxv2 == 'cnx2_femto':
                replace_model_final = timm.create_model('convnextv2_femto.fcmae_ft_in1k', pretrained = False)
            elif args.student_cnxv2 == 'cnx2_pico':
                replace_model_final = timm.create_model('convnextv2_pico.fcmae_ft_in1k', pretrained = False)
            elif args.student_cnxv2 == 'cnx2_nano':
                replace_model_final = timm.create_model('convnextv2_nano.fcmae_ft_in1k', pretrained = False)
            elif args.student_cnxv2 == 'cnx2_tiny':
                replace_model_final = timm.create_model('convnextv2_tiny.fcmae_ft_in1k', pretrained = False)
            elif args.student_cnxv2 == 'cnx2_base':
                replace_model_final = timm.create_model('convnextv2_base.fcmae_ft_in1k', pretrained = False)
            else:
                replace_model_final = timm.create_model('convnextv2_large.fcmae_ft_in1k', pretrained = False)
        elif replacement_type == 'progressive_align_gpt2s':
            if args.student_gpt2 == 'gpt2_tiny':
                replace_model_final = gpt2_tiny()
            elif args.student_gpt2 == 'gpt2_small':
                replace_model_final = gpt2_small()
            elif args.student_gpt2 == 'gpt2':
                config = transformers.AutoConfig.from_pretrained('gpt2')
                replace_model_final = transformers.AutoModelForCausalLM.from_config(config) 
            else:
                config = transformers.AutoConfig.from_pretrained('gpt2-large')
                replace_model_final = transformers.AutoModelForCausalLM.from_config(config) 
        else:
            config = transformers.AutoConfig.from_pretrained('gpt2')
            replace_model_final = transformers.AutoModelForCausalLM.from_config(config) 
        return replace_model_final

    if replacement_type == 'independent':
        layer_states = {}
        for idx in indices:
            print(f'\n=== Independently Matching layer {idx} ===')
            state, losses = match_single_layer(args, idx, orig, input_shapes, train_loader, device, target_type,
                                               low_rank = low_rank, rank = ranks[idx - 1], lr = args.rep_lr, epochs = args.rep_epochs,
                                               token_avg = args.token_avg, last_token = last_token, reshape_tokens = args.reshape_tokens)
            log_json[f'Layer_{idx}'] = losses
            layer_states[idx] = state
        replace_model_final = copy.deepcopy(orig).to(device)
        for idx in indices:
            input_shape = input_shapes[idx - 1]
            replace_nth_module(replace_model_final, idx, input_shape, device, target_type,
                               use_low_rank = low_rank, rank = ranks[idx - 1], use_amp = args.use_amp)
            replacement_layer = get_nth_module(replace_model_final, idx, target_type)
            replacement_layer.load_state_dict(layer_states[idx])

    elif replacement_type == 'sequential':
        replace_model_final = copy.deepcopy(orig).to(device)
        for idx in indices:
            print(f'\n=== Sequentially matching layer {idx} ===')
            state, losses = match_single_layer(args, idx, replace_model_final, input_shapes, train_loader, device, target_type,
                                               low_rank = low_rank, rank = ranks[idx - 1], lr = args.rep_lr, epochs = args.rep_epochs,
                                               token_avg = args.token_avg, last_token = last_token, reshape_tokens = args.reshape_tokens)
            input_shape = input_shapes[idx - 1]
            replace_nth_module(replace_model_final, idx, input_shape, device, target_type, use_low_rank = low_rank, rank = ranks[idx - 1], use_amp = args.use_amp)
            replacement_layer = get_nth_module(replace_model_final, idx, target_type)
            replacement_layer.load_state_dict(state)
            replace_model_final = replace_model_final.to(device)
            log_json[f'Layer_{idx}'] = losses

    elif replacement_type == 'joint':
        prt_indices = ' '.join([str(x) for x in indices])
        print(f'\n=== Jointly matching layers {prt_indices} ===')
        replace_model_current = copy.deepcopy(orig).to(device)
        for idx in indices:
            input_shape = input_shapes[idx - 1]
            replace_nth_module(replace_model_current, idx, input_shape, device, target_type, use_low_rank = low_rank, rank = ranks[idx - 1], use_amp = args.use_amp)
        print(replace_model_current)
        replace_model_current = replace_model_current.to(device)
        replace_model_final, log_json = match_all_layers(args, indices, orig, replace_model_current, target_type, train_loader, device, lr = args.rep_lr,
                                                         num_epochs = args.rep_epochs, rep_scheduler = args.rep_scheduler, token_avg = args.token_avg, 
                                                         last_token = last_token, reshape_tokens = args.reshape_tokens)
    
    elif replacement_type == 'progressive':
        prt_indices = ' '.join([str(x) for x in indices])
        print(f'\n=== Progressively matching layers {prt_indices} ===')
        indices = sorted(indices)
        num_stages = len(indices)
        replace_model_current = copy.deepcopy(orig).to(device)
        lrs = args.progressive_lrs
        epochs_per_stage = args.progressive_epochs

        flip_mode = bool(getattr(args, 'model') == 'mlp')
        teacher_model = orig
        if flip_mode:
            print('[progressive] Flip RN18->MLP: teacher = RN18-as-MLP, student = RN18 (conv)')
            teacher_model = copy.deepcopy(orig).to(device)
            if isinstance(target_type, type) and target_type is nn.Conv2d:
                conv_shapes = input_shapes
            else:
                batch0 = next(iter(train_loader))
                if args.setting == 'imagenet':
                    dummy_conv = torch.randn(size=batch0[0]['images'].permute(0, 3, 1, 2).shape)
                else:
                    dummy_conv = torch.randn(size=batch0[0].shape)
                conv_shapes = extract_input_shapes(orig, dummy_input = dummy_conv, target_type = nn.Conv2d)

            for ci in range(1, len(conv_shapes) + 1):
                shp = conv_shapes[ci - 1]
                rank = ranks[ci - 1]
                replace_nth_module(
                    teacher_model, ci, shp, device, nn.Conv2d,
                    use_low_rank=low_rank, rank=rank, use_amp=args.use_amp
                )

            target_type = nn.Conv2d
            teacher_model = teacher_model.to(device)

        cumulative_indices = []

        if len(lrs) < num_stages:
            print(f'Warning: Number of LRs ({len(lrs)}) is less than number of stages ({num_stages}). Extending with last LR value.')
            lrs.extend([lrs[-1]] * (num_stages - len(lrs)))

        if len(epochs_per_stage) < num_stages:
            print(f'Warning: Number of Epochs ({len(epochs_per_stage)}) is less than number of stages ({num_stages}). Extending with last Epoch value.')
            epochs_per_stage.extend([epochs_per_stage[-1]] * (num_stages - len(epochs_per_stage)))

        rep_scheduler = args.rep_scheduler
        for stage_idx, new_idx_to_add in enumerate(indices):
            current_lr = lrs[stage_idx]
            current_epochs = epochs_per_stage[stage_idx]
            print(f'\n=================Progressive Stage {stage_idx + 1}/{num_stages} =================')
            print(f'Adding layer: {new_idx_to_add} | LR for this stage: {current_lr} | Numbers of epochs: {current_epochs}')

            input_shape = input_shapes[new_idx_to_add - 1]
            if not flip_mode:
                rank = ranks[new_idx_to_add - 1]
                replace_nth_module(replace_model_current, new_idx_to_add, input_shape, device, target_type,
                                use_low_rank = low_rank, rank = rank, use_amp = args.use_amp)
            replace_model_current = replace_model_current.to(device)
            if args.model == 'gpt2':
                replace_model_current.config.use_cache = False
                replace_model_current.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs = {'use_reentrant': False}
                )
                replace_model_current.enable_input_require_grads()
                replace_model_current.train()
            cumulative_indices.append(new_idx_to_add)
            if len(cumulative_indices) > 1 and not args.skip_indiv:
                print(f'---Individually training newly added layer: {[new_idx_to_add]} ---')
                replace_model_current, _ = match_all_layers(args, [new_idx_to_add], teacher_model, replace_model_current, target_type, train_loader, device, 
                                                            num_epochs = 10, lr = 1e-5, rep_scheduler = rep_scheduler, token_avg = args.token_avg, 
                                                            last_token = last_token, reshape_tokens = args.reshape_tokens)
                torch.cuda.empty_cache()
            print(f'--- Jointly training all modified layers: {cumulative_indices} ---')
            
            replace_model_current, stage_losses = match_all_layers(args, cumulative_indices, teacher_model, replace_model_current, target_type, train_loader, 
                                                                   device, num_epochs = current_epochs, lr = current_lr, rep_scheduler = rep_scheduler, 
                                                                   token_avg = args.token_avg, last_token = last_token, reshape_tokens = args.reshape_tokens)
            torch.cuda.empty_cache()
            log_json[f'Stage_{stage_idx+1}_Layer_{new_idx_to_add}'] = stage_losses
        replace_model_final = replace_model_current

    elif replacement_type == 'progressive_align_resnet':
        print(f'[RN18←TeacherResNet] Starting progressive student alignment (teacher={args.model} fixed).')
        teacher = orig.to(device)
        student = torchvision.models.resnet18(pretrained = False)
        student = student.to(device)
        replace_model_final, log_json = progressive_align_resnet(args, teacher, student, train_loader, val_loader, device)

    elif replacement_type == 'progressive_align_vits':
        print(f'[ViT←TeacherViT] Starting progressive student alignment (teacher={args.model} fixed).')
        teacher = orig.to(device)
        if args.student_vit == 'vit_tiny':
            student = make_vit_tiny()
        elif args.student_vit == 'vit_small':
            student = make_vit_small()
        elif args.student_vit == 'vit_base':
            student = make_vit_base()
        else:
            student = make_vit_large()
        student = student.to(device)
        replace_model_final, log_json = progressive_align_vit(args, teacher, student, train_loader, val_loader, device)

    elif replacement_type == 'progressive_align_cnxv2':
        print(f'[ConvNeXtV2←TeacherConvNeXtV2] Starting progressive student alignment (teacher={args.model} fixed).')
        teacher = orig.to(device)
        if args.student_cnxv2 == 'cnx2_atto':
            student = timm.create_model('convnextv2_atto.fcmae_ft_in1k', pretrained = False)
        elif args.student_cnxv2 == 'cnx2_femto':
            student = timm.create_model('convnextv2_femto.fcmae_ft_in1k', pretrained = False)
        elif args.student_cnxv2 == 'cnx2_pico':
            student = timm.create_model('convnextv2_pico.fcmae_ft_in1k', pretrained = False)
        elif args.student_cnxv2 == 'cnx2_nano':
            student = timm.create_model('convnextv2_nano.fcmae_ft_in1k', pretrained = False)
        elif args.student_cnxv2 == 'cnx2_tiny':
            student = timm.create_model('convnextv2_tiny.fcmae_ft_in1k', pretrained = False)
        elif args.student_cnxv2 == 'cnx2_base':
            student = timm.create_model('convnextv2_base.fcmae_ft_in1k', pretrained = False)
        else:
            student = timm.create_model('convnextv2_large.fcmae_ft_in1k', pretrained = False)
        student = student.to(device)
        replace_model_final, log_json = progressive_align_cnxv2(args, teacher, student, train_loader, val_loader, device)
    
    elif replacement_type == 'progressive_align_gpt2s':
        print('[GPT2←TeacherGPT2] Starting progressive student alignment (teacher=GPT-2 fixed).')
        teacher = orig.to(device)
        if args.student_gpt2 == 'gpt2_tiny':
            student = gpt2_tiny()
        elif args.student_gpt2 == 'gpt2_small':
            student = gpt2_small()
        elif args.student_gpt2 == 'gpt2':
            config = transformers.AutoConfig.from_pretrained('gpt2')
            student = transformers.AutoModelForCausalLM.from_config(config, attn_implementation='eager')
        else:
            config = transformers.AutoConfig.from_pretrained('gpt2-large')
            student = transformers.AutoModelForCausalLM.from_config(config, attn_implementation='eager')
        replace_model_final, log_json = progressive_align_gpt2_small_to_large(args, teacher, student, train_loader, device, group_size = 3)

    elif replacement_type == 'progressive_align_rnn_to_rn18':
        print('[RN18←RNN] Starting progressive alignment (teacher = ImageRNN fixed).')
        teacher = orig.to(device)
        student = torchvision.models.resnet18(pretrained=False).to(device)
        replace_model_final, log_json = progressive_align_rnn_to_rn18(args, teacher, student, train_loader, device)
    else:
        raise NotImplementedError('Select an optimization strategy among independent, sequential, joint, progressive, progressive_align_rn18_to_rn50, progressive_align_gpt2_small_to_large, progressive_align_rnn_to_rn18')

    os.makedirs(f'logs/{args.exp_name}', exist_ok = True)
    with open(f'logs/{args.exp_name}/rep_sim_matches.json', 'w') as f:
        json.dump(log_json, f)
    return replace_model_final
