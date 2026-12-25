# Network Architecture Conversion using Representational Alignment
### [Network of Theseus](https://arxiv.org/abs/2512.04198) | [Optimization Prior](https://arxiv.org/abs/2611.34816)

[Vighnesh Subramaniam](https://vsubramaniam851.github.io/),
[Colin Conwell](https://colinconwell.github.io/),
[Boris Katz](https://people.csail.mit.edu/boris/boris.html),
[Andrei Barbu](http://0xab.com/),
[Brian Cheung](https://briancheung.github.io/)

This codebase has implementations of "Network of Theseus (Like the ship)" and "Transferring Architecture as an Optimization Prior", both accepted at NeurIPS 2026. It contains code for applying staged representational alignment to convert across network architectures as described in both papers. Due to the large overlap between the code of the two papers, we have decided keep the code in one codebase.  

## Installation

* Anaconda
* pytorch

```
pip install -r requirements.txt
```

## Inputs and Datasets
The inputs to the alignment and training come from [ImageNet-1K](https://huggingface.co/datasets/ILSVRC/imagenet-1k) and [Wikitext-103](https://www.kaggle.com/datasets/vadimkurochkin/wikitext-103). We use both real data and synthetic data sampled from the data above. 

## Alignment Command
We show alignment for GPT-2 to an RNN below:

```
cd src/
python theseus.py --exp_name untrained_gpt2_elmanrnn --indices 1 2 3 4 5 6 7 8 9 10 11 12 --model gpt2 --target_type attention --replace progressive --setting text --seq_len 128 --num_workers 16 --rep_batch 256 --progressive_lrs 1e-5 --progressive_epochs 25 --untrained --full_rank --ft_batch 256 --ft_lr 1e-4 --scheduler --scheduler_type cosine
```

This trains the RNN with a randomly initialized GPT-2 as the guide network using Network of Theseus.
