import os
import numpy as np
import glob
import torch
import torch.utils.data as data
import nvidia.dali.fn as fn
import nvidia.dali.types as types

from nvidia.dali.pipeline import Pipeline
from nvidia.dali.plugin.pytorch import DALIGenericIterator
from nvidia.dali.plugin.base_iterator import LastBatchPolicy
from tqdm import tqdm

IMAGENET_MEAN = [0.485 * 255, 0.456 * 255, 0.406 * 255]
IMAGENET_STD  = [0.229 * 255, 0.224 * 255, 0.225 * 255]

def ascii_digits_to_int64(label_bytes):
    s = bytes(label_bytes.tolist()).decode('ascii')
    return np.array(int(s), dtype=np.int64)

def create_imagenet_dataloader(dataset_name, split, batch_size, data_dir, seed = None):
    if split == 'train':
        is_train = True
        split_dir = 'train'
    else:
        is_train = False
        split_dir = 'val'
    num_threads = 16
    device_id = 0
    paired = seed is not None
    seed = (seed if paired else 12) + device_id

    if dataset_name == 'imagenet-1k':
        data_dir = os.path.join(data_dir, split_dir)
        if is_train:
            pipe = Pipeline(batch_size = batch_size, num_threads = num_threads, device_id = device_id, seed = seed)
            with pipe:
                jpegs, labels = fn.readers.file(name = 'Reader', file_root = data_dir, random_shuffle = True, pad_last_batch = paired)
                images = fn.decoders.image_random_crop(jpegs, device = 'mixed', output_type = types.RGB,
                                                    random_area = [0.08, 1.0], random_aspect_ratio = [0.75, 1.333])
                images = fn.resize(images, resize_x = 224, resize_y = 224)
                mirror = fn.random.coin_flip(probability = 0.5)
                images = fn.crop_mirror_normalize(images, device = 'gpu', dtype = types.FLOAT, output_layout = types.NHWC, crop = (224, 224),
                                                  mean = IMAGENET_MEAN, std = IMAGENET_STD, mirror = mirror)
                labels = labels.gpu()
                pipe.set_outputs(images, labels)
        else:
            pipe = Pipeline(batch_size = batch_size, num_threads = num_threads, device_id = device_id, seed = seed)
            with pipe:
                jpegs, labels = fn.readers.file(name = 'Reader', file_root = data_dir, random_shuffle = False, pad_last_batch = paired)
                images = fn.decoders.image(jpegs, device='mixed', output_type=types.RGB)
                images = fn.resize(images, resize_shorter=256)
                images = fn.crop_mirror_normalize(images, device = 'gpu', dtype = types.FLOAT, output_layout = types.NHWC, crop = (224, 224),
                                                  mean = IMAGENET_MEAN, std = IMAGENET_STD)
    elif dataset_name == 'imagenet-21k':
        shard_id = 0
        num_shards = 1
        tar_paths = sorted(glob.glob(os.path.join(data_dir, '*.tar')))
        if not tar_paths:
            raise FileNotFoundError(f'No .tar shards found under: {data_dir}')
        idx_paths = [p[:-4] + '.idx' for p in tar_paths]
        missing = [p for p in idx_paths if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f'Missing .idx files. Example: {missing[0]}')
        pipe = Pipeline(batch_size = batch_size, num_threads = num_threads, device_id = device_id, seed = seed + device_id, prefetch_queue_depth = 2)
        with pipe:
            img_raw, cls_bytes = fn.readers.webdataset(paths = tar_paths, index_paths=idx_paths, ext=['jpg', 'cls'], 
                                                       missing_component_behavior = 'error', random_shuffle = is_train, 
                                                       initial_fill=4096 if is_train else 0, shard_id = shard_id, num_shards = num_shards, 
                                                       stick_to_shard = True, dont_use_mmap = True, name = 'Reader')

            images = fn.decoders.image(img_raw, device = 'mixed', output_type = types.RGB)
            if is_train:
                images = fn.random_resized_crop(images, size=(224, 224))
                mirror = fn.random.coin_flip(probability=0.5)
                images = fn.crop_mirror_normalize(images, device = 'gpu', dtype = types.FLOAT, output_layout = types.NHWC, mean = IMAGENET_MEAN,
                                                  std = IMAGENET_STD, mirror = mirror)
            else:
                images = fn.resize(images, resize_shorter=256)
                images = fn.crop_mirror_normalize(images, device = 'gpu', dtype = types.FLOAT, output_layout = types.NHWC, crop = (224, 224),
                                                  mean = IMAGENET_MEAN, std = IMAGENET_STD)
            labels = fn.python_function(cls_bytes, function = ascii_digits_to_int64, num_outputs = 1)
            labels = fn.cast(labels, dtype = types.INT64)
    else:
        raise ValueError(f'Unsupported dataset: {dataset_name}')
    labels = labels.gpu()
    pipe.set_outputs(images, labels)
    pipe.build()

    output_map = ['images', 'labels']
    dali_iter = DALIGenericIterator([pipe], output_map = output_map, reader_name = 'Reader', last_batch_policy = LastBatchPolicy.PARTIAL if paired and not is_train else LastBatchPolicy.DROP,
                                    auto_reset = True)
    return dali_iter

def mixup_batch(x, y, alpha):
    if alpha <= 0:
        return x, y, None, 1.0

    lam = torch.distributions.Beta(alpha, alpha).sample(()).to(device=x.device)
    perm = torch.randperm(x.size(0), device=x.device)

    x_mix = lam * x + (1.0 - lam) * x[perm]
    y_a, y_b = y, y[perm]
    return x_mix, y_a, y_b, lam

def get_imagenet_dataloaders(dataset_name = 'imagenet-1k', batch_size = 256, data_dir = '../../imagenet_pytorch', seed = None):
    train_loader = create_imagenet_dataloader(dataset_name, 'train', batch_size, data_dir, seed = seed)
    val_loader = create_imagenet_dataloader(dataset_name, 'val', batch_size, data_dir, seed = seed)
    return train_loader, val_loader

class TextDataset(data.Dataset):
    def __init__(self, dataset, num_words):
        self.dataset = dataset
        self.num_words = num_words
    
    def __len__(self):
        return self.dataset.shape[0]

    def __getitem__(self, idx):
        return {'input_ids': self.dataset[idx], 'target_ids': self.dataset[idx]}

def get_text_dataloaders(model, batch_size, num_workers = 32, seq_len = 1024):
    if __package__:
        from .gpt2_models import get_gpt2_tokenizer
    else:
        from gpt2_models import get_gpt2_tokenizer
    tokenizer = get_gpt2_tokenizer(model)
    dataloaders = []
    file_path = 'wikitext-103/wiki.{}.tokens'
    if not os.path.exists(os.path.join('cached_wikitext')):
        os.makedirs(os.path.join('cached_wikitext'))
    cached_file_path = os.path.join('cached_wikitext', 'wikitext_{}.pt')
    for split in ['train', 'valid', 'test']:
        if os.path.exists(cached_file_path.format(split)):
            wikitext_dataset = torch.load(cached_file_path.format(split))
            num_words = wikitext_dataset['num_words']
            dataset = wikitext_dataset['dataset']
        else:
            with open(file_path.format(split), 'r', encoding = 'utf-8') as f:
                dataset = f.readlines()
                num_words = sum([len(line.split()) for line in dataset])
            dataset = list(tokenizer.convert_tokens_to_ids(tokenizer.tokenize(line.strip(' ').replace('\n', '[SEP]').replace('<unk>', '[UNK]'))) for line in tqdm(dataset))
            dataset = torch.tensor([index for line in dataset for index in line], dtype = torch.long)
            torch.save({'dataset': dataset, 'num_words': num_words}, cached_file_path.format(split))
        num_sequences = (dataset.size(0) // seq_len) * seq_len
        dataset = dataset.narrow(0, 0, num_sequences).view(-1, seq_len)
        dataset = TextDataset(dataset, num_words)
        dataloader = data.DataLoader(dataset, batch_size = batch_size, num_workers = num_workers, shuffle = (split == 'train'))
        dataloaders.append(dataloader)
    return dataloaders[0], dataloaders[1], dataloaders[2], len(tokenizer.vocab)