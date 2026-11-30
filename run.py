"""Command-line interface for the complete CEPT-ViT DINOv2 project."""
import argparse
from pathlib import Path
import yaml
from cept_vit.runner import prepare_study,preflight,run_all,resolve_experiment_seeds
from cept_vit.data import create_samples

def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['smoke','check-model','prepare','preflight','run','analyze','seeds'])
    p.add_argument('--config',default='configs/experiment.yaml')
    p.add_argument('--seed',type=int)
    p.add_argument('--percent',type=int)
    p.add_argument('--final-test',action='store_true')
    args=p.parse_args()
    if args.command=='smoke':
        from smoke_test import main as smoke
        smoke();return
    cfg=yaml.safe_load(Path(args.config).read_text(encoding='utf8'))
    if args.command=='seeds':
        print(resolve_experiment_seeds(cfg));return
    if args.command=='check-model':
        import torch
        from cept_vit.models import make_model,load_checkpoint
        from cept_vit.engine import device_for
        device=device_for(cfg)
        print('PyTorch:',torch.__version__,'CUDA:',torch.version.cuda,'Device:',device)
        if device.type=='cuda':
            print('GPU:',torch.cuda.get_device_name(0),'BF16:',torch.cuda.is_bf16_supported())
        model=make_model(cfg,role='reference',pretrained=True).to(device)
        model.train()
        batch=torch.randn(2,3,int(cfg['data']['image_size']),int(cfg['data']['image_size']),device=device)
        target=torch.tensor([0,1],device=device)
        enabled=device.type=='cuda' and torch.cuda.is_bf16_supported()
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=enabled):
            logits=model(batch);loss=torch.nn.functional.cross_entropy(logits,target)
        assert logits.shape==(2,4),f'Unexpected output shape: {logits.shape}'
        loss.backward()
        if device.type=='cuda':print('Peak GPU allocated GiB:',round(torch.cuda.max_memory_allocated()/1024**3,2))
        print('PASS: Actual pretrained encoder loaded and forward/backward worked with batch 2.')
        return
    if args.command=='analyze':
        from cept_vit.analysis import analyze
        analyze(cfg,final_test=args.final_test);return
    if args.command=='prepare':
        df=prepare_study(cfg)
        samples=create_samples(df,cfg['paths']['work_dir'],cfg['data'])
        print(f'Prepared {len(df)} original images, {len(samples)} samples')
        return
    if args.command=='preflight':
        df=prepare_study(cfg);samples=create_samples(df,cfg['paths']['work_dir'],cfg['data'])
        preflight(cfg,samples);return
    run_all(cfg,seed_filter=args.seed,pct_filter=args.percent,final_test=args.final_test)

if __name__=='__main__':main()
