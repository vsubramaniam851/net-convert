import os
import math
import json
import torch
import torch.nn as nn
import torch.optim as optim
import contextlib
import bitsandbytes.optim as bnb_optim
import torchvision
import copy

from tqdm import tqdm
if __package__:
    from .rep_sims import CKA, features
    from .vits import ViT
    from .dataloader import get_imagenet_dataloaders, get_text_dataloaders, mixup_batch
else:
    from rep_sims import CKA, features
    from vits import ViT
    from dataloader import get_imagenet_dataloaders, get_text_dataloaders, mixup_batch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def compute_model_cka(model1, model2, dataloader, device, img, preserve_alignment = True):
    cka = CKA(device)
    if isinstance(model1, ViT):
        layers = range(1, len(model1.model.encoder.layers) + 1)
    elif hasattr(model1, 'layer1'):
        layers = range(1, 5)
    else:
        raise ValueError('Model CKA requires a ResNet or ViT')
    training1, training2 = model1.training, model2.training
    model1.eval()
    model2.eval()
    try:
        with torch.no_grad():
            reference = features(model2, img, layers, last = True)
        with torch.set_grad_enabled(preserve_alignment):
            current = features(model1, img, layers, last = True)
            return torch.stack([cka.linear_CKA(x.flatten(1), y.flatten(1)) for x, y in zip(current, reference)]).mean()
    finally:
        model1.train(training1)
        model2.train(training2)

def adjust_learning_rate(lr, optimizer, epoch):
    lr = lr * (0.1 ** (epoch // 30))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def adjust_weight_decay(weight_decay, optimizer, epoch):
    if epoch == 25 or epoch == 50:
        weight_decay = weight_decay * 0.5
    for param_group in optimizer.param_groups:
        param_group['weight_decay'] = weight_decay
        
def compute_grad_norm(model, norm_type=2):
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(norm_type)
            total_norm += param_norm.item() ** norm_type
    total_norm = total_norm ** (1.0 / norm_type)
    return total_norm

def compute_weight_norm(model, norm_type=2):
    total_norm = 0.0
    for p in model.parameters():
        param_norm = p.data.norm(norm_type)
        total_norm += param_norm.item() ** norm_type
    total_norm = total_norm ** (1.0 / norm_type)
    return total_norm

def overfit_batch(replaced_model, train_loader, device):
    # before full training
    data = next(iter(train_loader))
    imgs = data[0]['images'].permute(0,3,1,2).to(device); labels = data[0]['labels'].squeeze().long().to(device)
    for p in replaced_model.parameters(): p.requires_grad=True
    opt = optim.SGD(replaced_model.parameters(), lr=1.0, momentum=0.9)
    for i in range(2000):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = replaced_model(imgs)
            loss = nn.CrossEntropyLoss()(logits, labels)
        loss.backward(); opt.step()
        if i % 20 == 0: print(i, loss.item())

def overfit_one_batch_strict(model, train_loader, device, steps=3000, lr=5e-6):
    model.to(device)
    model.train()

    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.p = 0.0
            m.train(False)  # disable dropout
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
            m.train(False)           # freeze running stats
            m.weight.requires_grad_(True)
            if m.bias is not None:
                m.bias.requires_grad_(True)

    batch = next(iter(train_loader))
    imgs = batch[0]['images'].permute(0, 3, 1, 2).contiguous().to(device)
    labels = batch[0]['labels'].squeeze().long().to(device)

    criterion = nn.CrossEntropyLoss()
    optim_params = [p for p in model.parameters() if p.requires_grad]
    opt = optim.AdamW(optim_params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

    model.zero_grad(set_to_none=True)
    for t in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = model(imgs) 
        loss = criterion(logits, labels)
        loss.backward()
        opt.step()
        if (t % 20) == 0:
            print(t, float(loss))

def validate(step, lin_conv_model, val_loader, loss_fn, use_amp = False):
    if use_amp:
        autocast = torch.autocast('cuda', dtype = torch.bfloat16)
    else:
        autocast = contextlib.nullcontext()
    lin_conv_model = lin_conv_model.eval()
    val_loss = 0.0
    top1, top5, total = 0.0, 0.0, 0
    with torch.no_grad():
        for batch in tqdm(val_loader, desc = 'Iterating over validation set...', dynamic_ncols = True):
            img, label = batch[0]['images'], batch[0]['labels'].reshape(-1).long().to(device, non_blocking=True)
            img = img.permute(0, 3, 1, 2).to(device, non_blocking=True)
            with autocast:
                preds = lin_conv_model(img)
                loss = loss_fn(preds, label)
            acc1, acc5 = accuracy(preds, label, topk = (1, 5))
            val_loss += loss.item() * img.size(0)
            top1 += acc1.item() * img.size(0)
            top5 += acc5.item() * img.size(0)
            total += img.size(0)
    avg_val_loss = val_loss / total
    print(f'Step {step + 1}, Validation Loss {avg_val_loss}')
    top1_acc, top5_acc = top1 / total, top5 / total
    print(f'Step {step + 1}, Top-1 Accuracy {top1_acc}, Top-5 Accuracy {top5_acc}')
    return avg_val_loss, top1_acc, top5_acc 

def recalibrate_bn(model, loader, num_batches=200, use_amp = False):
    if use_amp:
        autocast = torch.autocast('cuda', dtype = torch.bfloat16)
    else:
        autocast = contextlib.nullcontext()
    model.train()
    saved = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            saved.append((m, m.momentum))
            m.momentum = None  # cumulative moving average
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, desc = 'Recalibrating batch statistics...', dynamic_ncols = True)):
            if i >= num_batches: break
            x = batch[0]['images'].permute(0,3,1,2).to(next(model.parameters()).device)
            with autocast:
                model(x)
    for m, mom in saved:
        m.momentum = mom

def normalize_conv_weights(aligned_model, reference_model):
    aligned_sd = aligned_model.state_dict()
    ref_sd = reference_model.state_dict()
    
    for name in aligned_sd:
        if 'conv' in name and 'weight' in name:
            aligned_std = aligned_sd[name].std().item()
            ref_std = ref_sd[name].std().item()
            if aligned_std > 1e-8:
                scale = ref_std / aligned_std
                aligned_sd[name] = aligned_sd[name] * scale
                print(f'{name}: aligned_std={aligned_std:.4f}, ref_std={ref_std:.4f}, scale={scale:.4f}')
    
    aligned_model.load_state_dict(aligned_sd)
    return aligned_model

def freeze_bn_eval(model):
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()

def imagenet_finetune(args, replaced_model, orig):
    if args.use_amp:
        autocast = torch.autocast('cuda', dtype = torch.bfloat16)
    else:
        autocast = contextlib.nullcontext()
    aligned = getattr(args, 'alignment', False)
    seed = args.seed + 20000 if aligned else None
    train_loader, val_loader = get_imagenet_dataloaders(args.imagenet, batch_size = args.ft_batch, data_dir = args.data_dir, seed = seed)
    orig_top1_acc = None
    if args.imagenet == 'imagenet-21k':
        run_eval = False
        replaced_model.fc = nn.Linear(replaced_model.fc.in_features, 21000).to(device)
    else:
        run_eval = True
    # if args.replacement_type == 'progressive_align_resnet' and not args.pretrained and not args.baseline:
    #     reference_model = torchvision.models.resnet18(pretrained=False)
    #     replaced_model = normalize_conv_weights(replaced_model, reference_model)
    if run_eval and not aligned:
        orig_top1_acc, orig_top5_acc = eval_loop(orig, val_loader, device)
        print('ORIGINAL ACCURACY', orig_top1_acc)
    if not aligned and any(isinstance(m, nn.BatchNorm2d) for m in replaced_model.modules()) and args.replacement_type in ['progressive', 'progressive_align_resnet']:
        replaced_model.train()
        recalibrate_bn(replaced_model, train_loader, use_amp = args.use_amp, num_batches = 5003)
    if args.measure_alignment:
        if isinstance(replaced_model, ViT):
            vit = replaced_model.model
            random_baseline = ViT(hidden_dim = vit.hidden_dim, num_layers = len(vit.encoder.layers),
                                  num_heads = vit.encoder.layers[0].num_heads, mlp_dim = vit.mlp_dim)
        else:
            random_baseline = torchvision.models.resnet18(pretrained = False)
        random_baseline = random_baseline.to(device).eval()
    if args.measure_alignment or args.preserve_alignment:
        initial_aligned = copy.deepcopy(replaced_model).eval().requires_grad_(False)
    if not aligned:
        train_loader, val_loader = get_imagenet_dataloaders(args.imagenet, batch_size = args.ft_batch, data_dir = args.data_dir)
    if args.tune_linear:
        if args.model == 'rn18':
            for p in replaced_model.modules():
                if isinstance(p, nn.Linear): 
                    if p.out_features != 1000:
                        p.requires_grad = True
                elif isinstance(p, nn.BatchNorm2d):
                    p.requires_grad = True
        else:
            for n, p in replaced_model.named_parameters():
                p.requires_grad = any(k in n for k in ('head', 'fc', 'classifier')) or ('norm' in n or 'bn' in n)
    elif args.fc_only:
        print('ONLY TUNING TOP LINEAR LAYER...')
        for p in replaced_model.parameters():
            p.requires_grad = False
        replaced_model.fc.requires_grad_(True)

    else:
        for p in replaced_model.parameters(): 
            p.requires_grad = True
    print('Number of tunable parameters...', sum(p.numel() for p in replaced_model.parameters() if p.requires_grad))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    def use_decay(name, param):
        if aligned:
            return param.ndim > 1 and not any(t in name for t in ('pos_embedding', 'class_token'))
        return not any(t in name for t in ('bias', 'bn', 'ln', 'norm'))
    if args.ft_optimizer == 'bit8_adam':
        optimizer = bnb_optim.AdamW8bit(
            [
                {'params': [p for n,p in replaced_model.named_parameters() if not any(t in n for t in ('bias','bn','ln','norm'))], 
                'weight_decay': args.ft_wd},
                {'params': [p for n,p in replaced_model.named_parameters() if any(t in n for t in ('bias','bn','ln','norm'))],
                'weight_decay': 0.0},

            ],
            lr = args.ft_lr, betas = (0.9, 0.95), eps = 1e-6 , weight_decay = args.ft_wd
        )
    elif args.ft_optimizer == 'bit8_lamb':
        optimizer = bnb_optim.LAMB8bit(
            [
                {'params': [p for n,p in replaced_model.named_parameters()
                            if not any(t in n for t in ('bias','bn','ln','norm'))],
                'weight_decay': args.ft_wd},
                {'params': [p for n,p in replaced_model.named_parameters()
                            if any(t in n for t in ('bias','bn','ln','norm'))],
                'weight_decay': 0.0},
            ],
            lr=args.ft_lr, betas=(0.9, 0.98), eps=1e-6
        )
    elif args.ft_optimizer == 'lamb':
        optimizer = bnb_optim.LAMB32bit(
            [
                {'params': [p for n,p in replaced_model.named_parameters()
                            if not any(t in n for t in ('bias','bn','ln','norm'))],
                'weight_decay': args.ft_wd},
                {'params': [p for n,p in replaced_model.named_parameters()
                            if any(t in n for t in ('bias','bn','ln','norm'))],
                'weight_decay': 0.0},
            ],
            lr=args.ft_lr, betas=(0.9, 0.98), eps=1e-6
        )
    elif args.ft_optimizer == 'sgd':
        optimizer = optim.SGD(
            [
                {'params':  [p for n,p in replaced_model.named_parameters() if use_decay(n, p)],
                 'weight_decay': args.ft_wd},
                {'params': [p for n,p in replaced_model.named_parameters() if not use_decay(n, p)], 
                 'weight_decay': 0.0}
            ],
            lr=args.ft_lr, momentum=0.9, nesterov=True
        )
    else:
        optimizer = optim.AdamW(
        [
           {'params': [p for n, p in replaced_model.named_parameters() if use_decay(n, p)],
            'weight_decay': args.ft_wd},
           {'params': [p for n, p in replaced_model.named_parameters() if not use_decay(n, p)],
           'weight_decay': 0.0},
        ],
        lr = args.ft_lr
        )
    accum_steps = args.ft_accum
    if args.use_scheduler:
        total_steps  = len(train_loader) * args.ft_epochs
        if args.scheduler_type == 'cosine': 
            print('Building cosine scheduler...')
            num_batches = len(train_loader)
            steps_per_epoch = math.ceil(num_batches / accum_steps)
            total_steps  = args.ft_epochs * steps_per_epoch
            warmup_steps = args.warmup_epochs * steps_per_epoch
            cosine_steps  = total_steps - warmup_steps
            sched_warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor = 0.1, total_iters = warmup_steps)
            sched_cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = cosine_steps, eta_min = 1e-5)  
            scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers = [sched_warmup, sched_cosine], milestones = [warmup_steps])
        elif args.scheduler_type == 'cosine_flat': 
            print('Building cosine flat scheduler...')
            num_batches = len(train_loader)
            steps_per_epoch = math.ceil(num_batches / accum_steps)
            total_steps  = args.ft_epochs * steps_per_epoch
            warmup_steps = args.warmup_epochs * steps_per_epoch
            flat_steps = args.flat_epochs * steps_per_epoch
            cosine_steps  = total_steps - warmup_steps - flat_steps
            sched_warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor = 1e-3, end_factor = 1.0, total_iters = warmup_steps)
            sched_flat  = optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=flat_steps)
            sched_cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = cosine_steps, eta_min = 1e-6)  
            scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers = [sched_warmup, sched_flat, sched_cosine], 
                                                        milestones = [warmup_steps, warmup_steps + flat_steps])
        elif args.scheduler_type == 'onecycle':
            print('Building onecycle scheduler...')
            max_lr = args.ft_lr
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr = max_lr, total_steps = total_steps, pct_start = 0.1, anneal_strategy = 'cos', 
                                                            div_factor=10, final_div_factor=1000)
        elif args.scheduler_type == 'lambda':
            print('Building lambda scheduler...')
            warmup_steps = int(0.05 * total_steps)
            def lr_lambda(step):
                if step < warmup_steps:
                    return step / warmup_steps              
                q = (step - warmup_steps) / (total_steps - warmup_steps)
                return 0.5 * (1 + math.cos(math.pi * q))
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        else:
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode = 'min', factor = 0.1, patience = 10)
    else:
        scheduler = None
    replaced_model = replaced_model.to(device)
    val_losses = []
    train_losses = []
    top1_accs = []
    top5_accs = []
    weight_norms = []
    grad_norms = []
    log_json = {'train_losses': train_losses, 'val_losses': val_losses, 'top1_accs': top1_accs, 'top5_accs': top5_accs}
    if args.measure_alignment:
        log_json['cka_with_initial'] = []
        log_json['cka_with_random'] = []
    for epoch in range(args.ft_epochs):
        if scheduler == None and not args.fc_only:
            adjust_learning_rate(args.ft_lr, optimizer, epoch)
        if args.evaluate == 'epoch' and run_eval and not aligned:
            avg_val_loss, top1_acc, top5_acc = validate(epoch, replaced_model, val_loader, loss_fn, use_amp=args.use_amp)
            val_losses.append(avg_val_loss)
            top1_accs.append(top1_acc)
            top5_accs.append(top5_acc)
            if scheduler and args.scheduler_type == 'plateau':
                scheduler.step(avg_val_loss)
        train_loss = 0.0
        for i, batch in enumerate(tqdm(train_loader, desc = 'Iterating over training set...', dynamic_ncols = True)):
            if args.evaluate == 'steps':
                if (epoch * train_loader.size + i) % args.eval_steps == 0:
                    step = i + train_loader.size * epoch
                    avg_val_loss, top1_acc, top5_acc = validate(step, replaced_model, val_loader, loss_fn, use_amp=args.use_amp)
                    val_losses.append(avg_val_loss)
                    top1_accs.append(top1_acc)
                    top5_accs.append(top5_acc)
                    if scheduler and args.scheduler_type == 'plateau':
                        scheduler.step(avg_val_loss)
                    replaced_model.train()
            img, label = batch[0]['images'].to(device, non_blocking=True), batch[0]['labels'].squeeze().long().to(device, non_blocking=True)
            replaced_model.train()
            # freeze_bn_eval(replaced_model)
            img = img.permute(0, 3, 1, 2)
            if args.mixup_alpha > 0:
                img, y_a, y_b, lam = mixup_batch(img, label, args.mixup_alpha)
                with autocast:
                    preds = replaced_model(img)
                loss = lam * loss_fn(preds.float(), y_a) + (1.0 - lam) * loss_fn(preds.float(), y_b)
            else:
                with autocast:
                    preds = replaced_model(img)
                loss = loss_fn(preds, label)
            loss = loss / accum_steps
            if args.measure_alignment:
                cka_with_initial = compute_model_cka(replaced_model, initial_aligned, train_loader, device, img, preserve_alignment = False)
                cka_with_random = compute_model_cka(replaced_model, random_baseline, train_loader, device, img, preserve_alignment = False)
                log_json['cka_with_initial'].append(cka_with_initial.item())
                log_json['cka_with_random'].append(cka_with_random.item())
            if args.preserve_alignment:
                rep_sim_loss = compute_model_cka(replaced_model, initial_aligned, train_loader, device, img, preserve_alignment = True)
                loss = loss + args.rep_sim_weight * (1 - rep_sim_loss)
            loss.backward()
            if args.compute_norms:
                grad_norm = compute_grad_norm(replaced_model)
                weight_norm = compute_weight_norm(replaced_model)
                weight_norms.append(weight_norm)
                grad_norms.append(grad_norm)
            else:
                weight_norms.append(0.0)
                grad_norms.append(0.0)
            train_losses.append(loss.item() * accum_steps)
            if (i + 1) % accum_steps == 0:
                if args.ft_clip > 0:
                    nn.utils.clip_grad_norm_([p for p in replaced_model.parameters() if p.requires_grad], max_norm = args.ft_clip, error_if_nonfinite = True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler and args.scheduler_type != 'plateau':
                    scheduler.step()
            train_loss += loss.item() * img.shape[0]
        avg_train_loss = train_loss / train_loader.size
        print(f'Epoch {epoch + 1}, Training Loss {avg_train_loss}')
        if aligned:
            val_loss, top1_acc, top5_acc = validate(epoch, replaced_model, val_loader, loss_fn, use_amp = args.use_amp)
            val_losses.append(val_loss)
            top1_accs.append(top1_acc)
            top5_accs.append(top5_acc)
            if scheduler and args.scheduler_type == 'plateau':
                scheduler.step(val_loss)
    if aligned:
        log_json.update({'alignment_steps': args.alignment_steps, 'supervised_steps': len(train_losses), 'final_top1': top1_acc})
        return replaced_model, top1_acc, log_json, orig_top1_acc
    top1_acc, top5_acc = eval_loop(replaced_model, val_loader, device)
    top1_accs.append(top1_acc)
    top5_accs.append(top5_acc)
    print(f'Epoch {epoch + 1}, Top-1 Accuracy {top1_acc}, Top-5 Accuracy {top5_acc}')
    log_json.update({'grad_norms': grad_norms, 'weight_norms': weight_norms})
    return replaced_model, max(top1_accs), log_json, orig_top1_acc

def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = torch.topk(output, maxk, dim = 1, largest = True, sorted = True)
        pred = pred.t()
        correct = pred.eq(target.reshape(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

def eval_loop(model, val_loader, device, use_amp = False):
    model.eval()
    top1_acc = 0
    top5_acc = 0
    total_samples = 0
    if use_amp:
        autocast = torch.autocast('cuda', dtype = torch.bfloat16)
    else:
        autocast = contextlib.nullcontext()
    with torch.no_grad():
        for batch in tqdm(val_loader, desc = 'Iterating over test batches...', dynamic_ncols = True):
            img, label = batch[0]['images'].to(device, non_blocking=True), batch[0]['labels'].long().to(device, non_blocking=True)
            img = img.permute(0, 3, 1, 2)
            with autocast:
                outputs = model(img)
            acc1, acc5 = accuracy(outputs, label, topk=(1, 5))
            top1_acc += acc1.item() * img.size(0)
            top5_acc += acc5.item() * img.size(0)
            total_samples += img.size(0)
    top1_acc /= total_samples
    top5_acc /= total_samples
    return top1_acc, top5_acc

def eval_ppl_runner(model, test_loader, device):
    criterion = nn.CrossEntropyLoss(ignore_index = -1)
    model = model.eval()
    total_loss = 0.0
    for batch in tqdm(test_loader, desc = 'Evaluating perplexity...'):
        inputs = {'input_ids': batch['input_ids'].to(device)}
        with torch.no_grad():
            lm_logits = model(**inputs).logits
        shift_logits = lm_logits[..., :-1, :].contiguous()
        shift_labels = inputs['input_ids'][..., 1:].contiguous()
        loss = criterion(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        loss = loss.item()
        total_loss += loss
    average_nll = total_loss / len(test_loader)
    word_nll = average_nll * test_loader.dataset.dataset.numel() / test_loader.dataset.num_words
    return math.exp(word_nll)

def shift_logits_labels(input_ids, lm_logits):
    shift_logits = lm_logits[..., :-1, :].contiguous()
    shift_logits = shift_logits.view(-1, shift_logits.size(-1))
    shift_labels = input_ids[..., 1:].contiguous()
    shift_labels = shift_labels.view(-1)
    return shift_logits, shift_labels

def wikitext_finetune(args, rnn_model, orig):
    print(args.ft_batch)
    train_loader, valid_loader, test_loader, vocab_size = get_text_dataloaders(args.model, args.ft_batch, args.num_workers, args.seq_len)
    if args.tune_rnn:
        for p in rnn_model.modules():
            if isinstance(p, nn.RNN): 
                p.requires_grad = True
            elif isinstance(p, nn.LayerNorm):
                p.requires_grad = True

    else:
        for p in rnn_model.parameters(): 
            p.requires_grad = True

    loss_fn = nn.CrossEntropyLoss(ignore_index = -100, label_smoothing = 0.1)
    optimizer = optim.AdamW(rnn_model.parameters(), lr = args.ft_lr, weight_decay = args.ft_wd)

    if args.use_scheduler:
        if args.scheduler_type == 'cosine': 
            steps_per_epoch = len(train_loader)
            total_steps  = args.ft_epochs * steps_per_epoch
            warmup_steps  = args.warmup_epochs * steps_per_epoch
            cosine_steps  = total_steps - warmup_steps
            sched_warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor = 0.1, end_factor = 1.0, total_iters = warmup_steps)
            sched_cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = cosine_steps)  
            scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers = [sched_warmup, sched_cosine], milestones = [warmup_steps])
        else:
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode = 'min', factor = 0.1, patience = 10)
    else:
        scheduler = None

    rnn_model = rnn_model.to(device)
    val_losses = []
    train_losses = []
    perplexities = []

    for epoch in range(args.ft_epochs):
        rnn_model.eval()
        valid_loss = 0.0
        for batch in tqdm(valid_loader, desc = 'Iterating over validation set...'):
            inputs = {'input_ids': batch['input_ids'].to(device)}
            with torch.no_grad():
                lm_logits = rnn_model(**inputs).logits
            shift_logits, shift_labels = shift_logits_labels(inputs['input_ids'], lm_logits)
            loss = loss_fn(shift_logits, shift_labels)
            valid_loss += loss.item()
        avg_val_loss = valid_loss / len(valid_loader)
        val_losses.append(avg_val_loss)
        if scheduler and args.scheduler_type != 'cosine':
            scheduler.step(avg_val_loss)
        print(f'Epoch {epoch + 1}, Validation Loss {avg_val_loss}')

        perplexity = eval_ppl_runner(rnn_model, test_loader, device)
        print(f'Wikitext-103 Test Perplexity {perplexity}')
        perplexities.append(perplexity)

        rnn_model.train()
        train_loss = 0.0
        for i, batch in enumerate(tqdm(train_loader, desc = 'Iterating over train loader', dynamic_ncols = True)):
            inputs = {'input_ids': batch['input_ids'].to(device)}
            lm_logits = rnn_model(**inputs).logits
            shift_logits, shift_labels = shift_logits_labels(inputs['input_ids'], lm_logits)
            loss = loss_fn(shift_logits, shift_labels)
            train_losses.append(loss.item())
            loss.backward()
            nn.utils.clip_grad_norm_(rnn_model.parameters(), max_norm = 1.0)
            if (i + 1) % args.accumulation == 0:
                optimizer.step()
                if scheduler and args.scheduler_type == 'cosine':
                    scheduler.step()
                optimizer.zero_grad()
            train_loss += loss.item()
        avg_train_loss = train_loss / len(train_loader)
        print(f'Epoch {epoch + 1}, Training Loss {avg_train_loss}')

    perplexity = eval_ppl_runner(rnn_model, test_loader, device)
    print(f'Wikitext-103 Test Perplexity {perplexity}')
    perplexities.append(perplexity)

    log_json = {'train_losses': train_losses, 'val_losses': val_losses, 'test_perplexity': perplexities}
    if not os.path.exists(f'logs/{args.exp_name}'):
        os.makedirs(f'logs/{args.exp_name}')
    with open(f'logs/{args.exp_name}/ft_results.json', 'w') as f:
        json.dump(log_json, f)

    orig_perplexity = 37.50
    return rnn_model, min(perplexities), log_json, orig_perplexity
