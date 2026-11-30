"""Exercise real pipeline end-to-end with tiny CPU CNN and synthetic ZIP photographs."""
import copy,io,os,tempfile,zipfile
from pathlib import Path
import numpy as np
import torch,yaml
from PIL import Image
from cept_vit.runner import run_all,prepare_study,preflight
from cept_vit.data import CLASSES,create_samples
from cept_vit.analysis import analyze

def main():
    torch.set_num_threads(2)
    base_cfg=yaml.safe_load((Path(__file__).parent/'configs'/'experiment.yaml').read_text())
    with tempfile.TemporaryDirectory(prefix='cept_dinov2_smoke_') as tmp:
        base=Path(tmp);raw=base/'raw';raw.mkdir()
        for ci,c in enumerate(CLASSES):
            for split,n in [('training',14),('testing',4)]:
                with zipfile.ZipFile(raw/f'{c}_{split}.zip','w') as z:
                    for i in range(n):
                        rng=np.random.default_rng(ci*10000+i+(0 if split=='training' else 500))
                        a=rng.integers(0,50,size=(32,32,3),dtype=np.uint8)
                        a[:,:,ci%3]=np.minimum(a[:,:,ci%3].astype(np.int16)+150,255).astype(np.uint8)
                        buf=io.BytesIO();Image.fromarray(a).save(buf,format='PNG')
                        z.writestr(f'{c}_DBCA_{split}_{i:03}.png',buf.getvalue())
        cfg=copy.deepcopy(base_cfg)
        cfg['paths']={'raw_zip_dir':str(raw),'work_dir':str(base/'work')}
        cfg['data'].update({'image_size':32,'source_regex':None,'representation':'whole'})
        cfg['model'].update({'name':'tiny_smoke','pretrained':False,'hidden':16})
        cfg['training'].update({'batch_size':8,'workers':0,'reference_vit_epochs':1,
                                'adapted_vit_epochs':1,'patience':1,'folds':2,'hpo_trials':0,
                                'adapted_vit_max_steps':1})
        cfg['experiments'].update({'seed_mode':'manual','seeds':[10],'percentages':[50],
                                   'adapted_vit_q_primary':[.30],'adapted_vit_q_low_budget':[.1,.5]})
        cfg['experiments'].pop('run_tag',None)
        cfg['run']['device']='cpu'
        df=prepare_study(cfg);table=create_samples(df,cfg['paths']['work_dir'],cfg['data']);preflight(cfg,table)
        os.environ['CEPT_INJECT_FAILURE_AFTER_REFERENCE']='1'
        try:
            try:run_all(cfg,final_test=False)
            except RuntimeError as e:assert 'INJECTED INTERRUPTION' in str(e)
            else:raise AssertionError('Fault injection should stop the first run')
        finally:os.environ.pop('CEPT_INJECT_FAILURE_AFTER_REFERENCE',None)
        assert (base/'work'/'results'/'whole_dinov2_vitb14'/'pct50_seed10'/'reference_vit'/'best.pt').exists()
        run_all(cfg,final_test=False)
        results=run_all(cfg,final_test=True)
        assert len(results)==1 and 'q30' in results[0]['adapted_vit']
        assert all(k in results[0]['adapted_vit'] for k in ('labeled_only','q10','q50'))
        run_all(cfg,final_test=True) # complete-run cache
        analyze(cfg,final_test=True)
        assert (base/'work'/'results'/'whole_dinov2_vitb14'/'analysis'/'label_efficiency_test.png').exists()
        print('PASS: synthetic ZIPs, grouped splitting, Reference ViT, fault recovery, five-fold Teacher, pseudo-labels, all Adapted ViT variants, final metrics, analysis and resume')
        print('WARNING: tiny CPU smoke model is not DINOv2 and does not validate GPU/pretrained weights.')

if __name__=='__main__':main()
