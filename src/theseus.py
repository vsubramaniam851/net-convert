import os
import random
import json
import numpy as np
import torch
import torch.nn as nn
import torchvision
import transformers
import timm
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

if __package__:
    from .args import get_args
    from .layer_replace import layer_replace
    from .finetune import imagenet_finetune, wikitext_finetune
    from .vits import make_vit_tiny, make_vit_small, make_vit_base, make_vit_large
    from .gpt2_models import gpt2_tiny, gpt2_small
else:
    from args import get_args
    from layer_replace import layer_replace
    from finetune import imagenet_finetune, wikitext_finetune
    from vits import make_vit_tiny, make_vit_small, make_vit_base, make_vit_large
    from gpt2_models import gpt2_tiny, gpt2_small

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def theseus():
    args = get_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    print(f'RUNNING NETWORK OF THESEUS with {args.model}, {args.pretrained}')
    os.makedirs(f'logs/{args.exp_name}', exist_ok = True)
    if args.alignment:
        torch.set_float32_matmul_precision('highest')
        torch.manual_seed(args.teacher_seed)
    if args.model == 'rn18':
        orig = torchvision.models.resnet18(pretrained = args.pretrained)
    elif args.model == 'vit_tiny':
        orig = make_vit_tiny()
    elif args.model == 'vit_small':
        orig = make_vit_small()
    elif args.model == 'vit_base':
        orig = make_vit_base()
    elif args.model == 'vit_large':
        orig = make_vit_large()
    elif args.model == 'mlp':
        orig = torchvision.models.resnet18(pretrained = False)
    elif args.model == 'vgg':
        orig = torchvision.models.vgg16(pretrained = args.pretrained)
    elif args.model == 'regvgg':
        orig = timm.create_model('timm/repvgg_a2.rvgg_in1k', pretrained = args.pretrained)
    elif args.model == 'dinov2':
        orig = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
        if not args.pretrained:
            for m in orig.modules():
                if m.__class__.__name__ in ('MemEffAttention', 'Attention'):
                    for p in m.parameters():
                        if p.dim() > 1:
                            nn.init.xavier_uniform_(p)
                        else:
                            nn.init.zeros_(p)
    elif args.model == 'convnext':
        orig = torchvision.models.convnext_tiny(pretrained = args.pretrained)
    elif args.model == 'rn50':
        orig = torchvision.models.resnet50(pretrained = args.pretrained)
    elif args.model == 'rn34':
        orig = torchvision.models.resnet34(pretrained = args.pretrained)
    elif args.model == 'rn101':
        orig = torchvision.models.resnet101(pretrained = args.pretrained)
    elif args.model == 'rn152':
        orig = torchvision.models.resnet152(pretrained = args.pretrained)
    elif args.model == 'cnx2_atto':
        orig = timm.create_model('convnextv2_atto.fcmae_ft_in1k', pretrained = False)
    elif args.model == 'cnx2_femto':
        orig = timm.create_model('convnextv2_femto.fcmae_ft_in1k', pretrained = False)
    elif args.model == 'cnx2_pico':
        orig = timm.create_model('convnextv2_pico.fcmae_ft_in1k', pretrained = False)
    elif args.model == 'cnx2_nano':
        orig = timm.create_model('convnextv2_nano.fcmae_ft_in1k', pretrained = False)
    elif args.model == 'cnx2_tiny':
        orig = timm.create_model('convnextv2_tiny.fcmae_ft_in1k', pretrained = False)
    elif args.model == 'cnx2_base':
        orig = timm.create_model('convnextv2_base.fcmae_ft_in1k', pretrained = False)
    elif args.model == 'cnx2_large':
        orig = timm.create_model('convnextv2_large.fcmae_ft_in1k', pretrained = False)
    elif args.model == 'gpt2':
        if args.pretrained:
            orig = transformers.AutoModelForCausalLM.from_pretrained('gpt2', attn_implementation='eager')
        else:
            config = transformers.AutoConfig.from_pretrained('gpt2')
            orig = transformers.AutoModelForCausalLM.from_config(config, attn_implementation='eager')
    elif args.model == 'gpt2-large':
        if args.pretrained:
            orig = transformers.AutoModelForCausalLM.from_pretrained('gpt2-large')
        else:
            config = transformers.AutoConfig.from_pretrained('gpt2-large')
            orig = transformers.AutoModelForCausalLM.from_config(config)
    elif args.model == 'gpt2-tiny':
        orig = gpt2_tiny()
    elif args.model == 'gpt2-small':
        orig = gpt2_small()
    else:
        raise NotImplementedError
    orig = orig.to(device)
    try:
        orig = orig.to(memory_format = torch.channels_last)
    except Exception:
        pass

    replaced_model_final = layer_replace(args, orig, args.indices, args.replacement_type, low_rank = args.low_rank, rank = args.rank)
    replaced_model_final = replaced_model_final.to(device)
    if args.alignment:
        orig = None
        random.seed(args.seed + 20000)
        np.random.seed(args.seed + 20000)
        torch.manual_seed(args.seed + 20000)
    if args.setting == 'imagenet':
        if args.model == 'dinov2':
            dinov2_im = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14_lc')
            dinov2_im.backbone = replaced_model_final
            replaced_model_final = dinov2_im
        replaced_model_final, acc, log_json, orig_acc = imagenet_finetune(args, replaced_model_final, orig)
    else:
        replaced_model_final, acc, log_json, orig_acc = wikitext_finetune(args, replaced_model_final, orig)
    with open(f'logs/{args.exp_name}/args.json', 'w') as f:
        json.dump(args.__dict__, f, indent=2)

    with open(f'logs/{args.exp_name}/ft_results_seed{args.seed}.json', 'w') as f:
        json.dump(log_json, f)

    print('Modifed Acc:', acc)
    print('Original Acc:', orig_acc)

if __name__ == '__main__':
    theseus()
