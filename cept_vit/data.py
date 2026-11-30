"""Original-photograph ingestion, photograph-grouped splits, and image datasets."""
from __future__ import annotations
import hashlib, math, re, shutil, zipfile
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from torch.utils.data import Dataset
from torchvision import transforms as T
import torch

CLASSES = ('Background', 'Halophila', 'Posidonia', 'Amphibolis')
EXTENSIONS = {'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'}

def write_csv(df, path):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.partial')
    df.to_csv(tmp, index=False); tmp.replace(p)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def source_group_for_filename(filename, original_split, class_name, expression=None):
    """Never guess that filenames in different classes identify the same photo.
    Supply a vetted regex with (?P<site>...) and (?P<number>...) if this
    dataset's original source ID is shared across class folders.
    """
    stem = Path(filename).stem
    if expression:
        match = re.search(expression, stem, flags=re.IGNORECASE)
        if match:
            parts = match.groupdict()
            if not {'site','number'} <= parts.keys():
                raise ValueError('source_regex must define named site and number groups')
            return f'{original_split}:{parts["site"].lower()}:{parts["number"].lower()}', True
    return f'{original_split}:{class_name.lower()}:{stem.lower()}', False

def prepare(raw_zip_dir, work_dir, validation_fraction=0.10, split_seed=20261102, source_regex=None):
    raw, work = Path(raw_zip_dir), Path(work_dir)
    archives = sorted(raw.glob('*.zip'))
    if len(archives) != 8:
        raise ValueError(f'Expected the 8 original class/train-test ZIPs, found {len(archives)} in {raw}')
    work.mkdir(parents=True,exist_ok=True)
    rows, errors, registered = [], [], set()
    for archive in archives:
        match = re.match(r'(Amphibolis|Background|Halophila|Posidonia)[ _-]*(training|testing|train|test)$',archive.stem,re.I)
        if not match:
            raise ValueError(f'ZIP name must be <Class>_training.zip or <Class>_testing.zip: {archive.name}')
        cls=next(c for c in CLASSES if c.lower()==match.group(1).lower())
        partition = 'test' if match.group(2).lower().startswith('test') else 'train'
        pair = (cls,partition)
        if pair in registered: raise ValueError(f'Duplicate archive class and split: {pair}')
        registered.add(pair)
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                if member.is_dir() or Path(member.filename).suffix.lower() not in EXTENSIONS: continue
                name=Path(member.filename).name
                image_id=hashlib.sha256((archive.name+'|'+member.filename).encode('utf-8')).hexdigest()[:24]
                rel=(Path('extracted')/partition/cls/(image_id+'_'+name)).as_posix()
                target=work/rel
                target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():
                    partial=target.with_name(target.name+'.partial')
                    with z.open(member) as src,open(partial,'wb') as dst:shutil.copyfileobj(src,dst)
                    partial.replace(target)
                try:
                    with Image.open(target) as img:img.verify()
                    with Image.open(target) as img:
                        w,h=ImageOps.exif_transpose(img).size
                        img.convert('RGB').load()
                    content_hash=sha256_file(target)
                except Exception as exc:
                    errors.append(dict(archive=archive.name,member=member.filename,error=str(exc)))
                    continue
                source,parsed=source_group_for_filename(name,partition,cls,source_regex)
                rows.append(dict(image_id=image_id,image_path=rel,original_filename=name,
                                 class_label=cls,original_split=partition,source_group=source,
                                 source_id_parsed=parsed,sha256=content_hash,width=w,height=h,
                                 archive=archive.name))
    df=pd.DataFrame(rows)
    if df.empty:raise ValueError('No valid photographs found')
    if df.image_id.duplicated().any():raise AssertionError('Duplicate generated IDs')
    # Preserve the original records in a complete, immutable-input audit before
    # choosing exclusions. Exclusions only affect manifests, not original ZIPs.
    manifest_dir=work/'manifests'
    candidate=df.sort_values(['original_split','archive','original_filename','image_id'],kind='stable').copy()
    duplicated=candidate[candidate.duplicated('sha256',keep=False)].copy()
    write_csv(duplicated,manifest_dir/'all_exact_duplicate_records.csv')
    group_audit=[]
    for sha,subset in duplicated.groupby('sha256',sort=True):
        group_audit.append(dict(sha256=sha,records=len(subset),
            splits='|'.join(sorted(subset.original_split.unique())),
            classes='|'.join(sorted(subset.class_label.unique())),
            class_conflict=subset.class_label.nunique()>1,
            archives='|'.join(sorted(subset.archive.unique()))))
    write_csv(pd.DataFrame(group_audit,columns=['sha256','records','splits','classes','class_conflict','archives']),
              manifest_dir/'exact_duplicate_groups.csv')
    if any(r['class_conflict'] for r in group_audit):
        raise ValueError('Identical image contents have conflicting labels. Review '
                         'manifests/exact_duplicate_groups.csv before preparation.')

    official_test=candidate[candidate.original_split=='test'].copy()
    development=candidate[candidate.original_split=='train'].copy()
    test_hashes=set(official_test.sha256)
    in_test=development.sha256.isin(test_hashes)
    test_overlap=development.loc[in_test].copy()
    development=development.loc[~in_test].copy()
    # Stable representative choice; never choose based on validation/test accuracy.
    repeated_dev=development.duplicated('sha256',keep='first')
    redundant=development.loc[repeated_dev].copy()
    development=development.loc[~repeated_dev].copy()
    exclusions=pd.concat([test_overlap.assign(exclusion_reason='content_identical_to_official_test'),
                          redundant.assign(exclusion_reason='repeated_content_in_development')],
                         ignore_index=True)
    write_csv(exclusions,manifest_dir/'excluded_photographs.csv')

    # Stratify sources by majority class after cleaning, without consulting model
    # predictions or test-class performance.
    tr=development.copy()
    grouped=tr.groupby('source_group').class_label.agg(lambda x:sorted(x.value_counts()[x.value_counts()==x.value_counts().max()].index)[0]).reset_index()
    if grouped.class_label.value_counts().reindex(CLASSES,fill_value=0).min()<2:
        raise ValueError('Insufficient source groups for stratified validation')
    count=max(len(CLASSES),int(round(len(grouped)*validation_fraction)))
    count=min(count,len(grouped)-len(CLASSES))
    splitter=StratifiedShuffleSplit(n_splits=1,test_size=count,random_state=split_seed)
    _,holdout=next(splitter.split(grouped,grouped.class_label))
    val_ids=set(grouped.iloc[holdout].source_group)
    tr['split']=np.where(tr.source_group.isin(val_ids),'val','train')
    official_test['split']='test'
    df=pd.concat([tr,official_test],ignore_index=True)
    assert_source_independence(df)
    overlap=df.groupby('sha256').split.nunique()
    if (overlap>1).any():raise AssertionError('Exact-content duplicate crosses split after correction')
    if df.loc[df.split!='test','sha256'].duplicated().any():
        raise AssertionError('Duplicate content remains in development data')
    write_csv(df,manifest_dir/'photographs.csv')
    # Preserve the historical audit filename; it should now have zero data rows.
    write_csv(df[df.sha256.isin(overlap[overlap>1].index)],manifest_dir/'cross_split_exact_duplicates.csv')
    write_csv(pd.DataFrame(errors,columns=['archive','member','error']),manifest_dir/'invalid_files.csv')
    report=dict(archives=len(archives),original_valid_images=int(len(candidate)),images=int(len(df)),
                by_split=df.split.value_counts().to_dict(),
                source_groups=df.groupby('split').source_group.nunique().to_dict(),
                parsed_source_count=int(df.source_id_parsed.sum()),
                unparsed_source_count=int((~df.source_id_parsed).sum()),
                original_exact_duplicate_groups=len(group_audit),
                original_cross_official_split_hashes=int(sum('|' in r['splits'] for r in group_audit)),
                excluded_train_due_to_test_match=int(len(test_overlap)),
                excluded_development_redundant=int(len(redundant)),
                total_excluded_development=int(len(exclusions)),
                official_test_records_preserved=int(len(official_test)),
                official_test_duplicate_groups=int((official_test.groupby('sha256').size()>1).sum()),
                remaining_cross_split_exact_hashes=0,invalid_images=len(errors),
                note='SHA256 exact-content audit, original test retained. Site/transect and near-duplicate independence NOT established.')
    return df,report

def assert_source_independence(df):
    groups={s:set(df.loc[df.split==s,'source_group']) for s in ('train','val','test')}
    for a,b in [('train','val'),('train','test'),('val','test')]:
        overlap=groups[a]&groups[b]
        if overlap:raise AssertionError(f'Source overlap between {a}/{b}: {sorted(overlap)[:4]}')

def grid_crops(width,height,size,stride,limit):
    if min(width,height)<size:return []
    xx=list(range(0,width-size+1,stride));yy=list(range(0,height-size+1,stride))
    if xx[-1]!=width-size:xx.append(width-size)
    if yy[-1]!=height-size:yy.append(height-size)
    coords=[(x,y) for y in yy for x in xx]
    if limit and len(coords)>limit:
        inds=np.unique(np.round(np.linspace(0,len(coords)-1,limit)).astype(int))
        coords=[coords[i] for i in inds]
    return coords

def create_samples(df,work_dir,cfg):
    work=Path(work_dir);mode=cfg['representation']
    if mode=='whole':
        out=df.copy();out['parent_id']=out.image_id;out['sample_id']=out.image_id
        write_csv(out,work/'manifests'/'samples_whole.csv');return out
    if mode!='patch':raise ValueError('data.representation must be whole or patch')
    size,stride,limit=(int(cfg[x]) for x in ('patch_size','stride','max_patches'))
    if size<=0 or stride<=0:raise ValueError('patch_size and stride must be positive')
    rows=[]
    for r in df.itertuples(index=False):
        coords=grid_crops(int(r.width),int(r.height),size,stride,limit)
        if not coords:continue
        with Image.open(work/r.image_path) as original:
            img=ImageOps.exif_transpose(original).convert('RGB')
            for k,(x,y) in enumerate(coords):
                sample_id=f'{r.image_id}_p{k:03d}'
                rel=(Path('patches')/f's{size}_t{stride}'/r.split/r.class_label/(sample_id+'.jpg')).as_posix()
                dst=work/rel;dst.parent.mkdir(parents=True,exist_ok=True)
                if not dst.exists():img.crop((x,y,x+size,y+size)).save(dst,quality=95)
                row=r._asdict();row.update(sample_id=sample_id,parent_id=r.image_id,image_path=rel,crop_x=x,crop_y=y)
                rows.append(row)
    out=pd.DataFrame(rows)
    if out.empty:raise ValueError('Patch configuration produced zero crops')
    # Prevent accidental missing group exposure from tiny images.
    missing=set(df.source_group)-set(out.source_group)
    if missing: print(f'WARNING: {len(missing)} source groups produced no patches (small images).')
    assert_source_independence(out)
    write_csv(out,work/'manifests'/f'samples_patch_{size}_{stride}.csv');return out

def choose_budgets(samples,seed,pct):
    train=samples[samples.split=='train']
    # group by true source identity regardless of class; one photo group is labeling unit
    labels=train.groupby('source_group').class_label.agg(lambda x:sorted(x.value_counts()[x.value_counts()==x.value_counts().max()].index)[0])
    chosen=set()
    for ci,c in enumerate(CLASSES):
        groups=np.array(sorted(labels[labels==c].index.tolist()),dtype=object)
        rng=np.random.default_rng(seed+ci*100003)
        rng.shuffle(groups)
        k=max(1,int(round(len(groups)*pct/100)))
        chosen.update(groups[:k].tolist())
    lab=train[train.source_group.isin(chosen)].copy()
    unl=train[~train.source_group.isin(chosen)].copy()
    if not len(lab) or not len(unl):raise ValueError('Invalid label budget produces empty labeled/unlabeled pool')
    assert not set(lab.source_group)&set(unl.source_group)
    return lab,unl

def grouped_folds(table,n,seed):
    counts=table.groupby('class_label').source_group.nunique().reindex(CLASSES,fill_value=0)
    if counts.min()<n:
        raise ValueError(f'Cannot do {n} folds; labeled source groups/class = {counts.to_dict()}')
    model=StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed)
    folds=list(model.split(np.zeros(len(table)),table.class_label.to_numpy(),table.source_group.to_numpy()))
    for tr,va in folds:
        if set(table.iloc[tr].source_group)&set(table.iloc[va].source_group):raise AssertionError('CV leak')
    return folds

def grouped_hpo_split(table,seed):
    grp=table.groupby('source_group').class_label.agg(lambda x:sorted(x.value_counts()[x.value_counts()==x.value_counts().max()].index)[0]).reset_index()
    if grp.class_label.value_counts().reindex(CLASSES,fill_value=0).min()<2:
        raise ValueError('Need at least two groups/class for HPO')
    n_val=max(len(CLASSES),int(round(len(grp)*.2)))
    split=StratifiedShuffleSplit(n_splits=1,test_size=n_val,random_state=seed)
    i,j=next(split.split(grp,grp.class_label))
    training=set(grp.iloc[i].source_group);valid=set(grp.iloc[j].source_group)
    return table.index[table.source_group.isin(training)].to_numpy(),table.index[table.source_group.isin(valid)].to_numpy()

def image_transforms(size,training):
    normalize=T.Normalize(mean=(.485,.456,.406),std=(.229,.224,.225))
    if training:
        return T.Compose([T.Resize((size,size)),T.RandomHorizontalFlip(p=.5),
                          T.RandomRotation(degrees=10),
                          T.ColorJitter(brightness=.15,contrast=.15,saturation=.1),T.ToTensor(),normalize])
    return T.Compose([T.Resize((size,size)),T.ToTensor(),normalize])

class ImageRecords(Dataset):
    def __init__(self,table,work_dir,image_size,training=False,target_col='class_label'):
        self.table=table.reset_index(drop=True).copy()
        self.root=Path(work_dir);self.transform=image_transforms(image_size,training)
        self.target=target_col;self.label_ids={c:i for i,c in enumerate(CLASSES)}
    def __len__(self):return len(self.table)
    def __getitem__(self,index):
        row=self.table.iloc[index]
        with Image.open(self.root/row.image_path) as img:
            image=self.transform(ImageOps.exif_transpose(img).convert('RGB'))
        label=self.label_ids[row[self.target]] if self.target in row.index else -1
        return image,torch.tensor(label,dtype=torch.long),index
