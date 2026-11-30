import pandas as pd
from cept_vit.data import CLASSES,grid_crops,source_group_for_filename,grouped_folds,choose_budgets
from cept_vit.models import TinySmokeBackbone,ReferenceViT,AdaptedViT

def test_source_id_parsing():
    rx=r'(?P<site>DBCA)_(?:training|testing)_(?P<number>\d+)$'
    a=source_group_for_filename('Amphibolis_DBCA_training_101.jpg','train','Amphibolis',rx)
    b=source_group_for_filename('Posidonia_DBCA_training_101.jpg','train','Posidonia',rx)
    assert a==b

def test_crops():
    assert grid_crops(456,456,456,456,25)==[(0,0)]
    assert len(grid_crops(912,912,456,456,25))==4

def test_nested_budget_and_grouped_cv():
    rows=[]
    for cls in CLASSES:
        for k in range(20):
            for j in range(2):rows.append(dict(class_label=cls,source_group=f'{cls}-{k}',
                                                sample_id=f'{cls}-{k}-{j}',split='train'))
    table=pd.DataFrame(rows)
    one,_=choose_budgets(table,10,10);two,_=choose_budgets(table,10,30)
    assert set(one.source_group)<=set(two.source_group)
    folds=grouped_folds(two.reset_index(drop=True),4,10)
    two=two.reset_index(drop=True)
    for i,j in folds: assert not(set(two.iloc[i].source_group)&set(two.iloc[j].source_group))

def test_model_freezing():
    ref=ReferenceViT(TinySmokeBackbone(),hidden=16)
    adapted=AdaptedViT(TinySmokeBackbone(),hidden=16)
    assert all(p.requires_grad for p in ref.backbone.parameters())
    assert all(not p.requires_grad for p in adapted.backbone.parameters())
    assert any(p.requires_grad for p in adapted.classifier.parameters())
