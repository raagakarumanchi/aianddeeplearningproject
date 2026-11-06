import argparse,json,tempfile
from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from skin_project.pipeline import prepare,verify,build_model,digest,evaluate
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    pd.DataFrame([dict(image_name=f'i{p}',patient_id=f'p{p}',target=p%2) for p in range(100)]).to_csv(root/'input.csv',index=False)
    prepare(root/'input.csv',root/'splits')
    (root/'images').mkdir()
    for row in pd.read_csv(root/'splits/test.csv').itertuples():
        Image.new('RGB',(32,32),(row.target*200,100,50)).save(root/'images'/f'{row.image_name}.jpg')
    runs=[]
    for name in ['cnn','resnet18']:
        run=root/name;run.mkdir();runs.append(str(run))
        torch.save(build_model(name).state_dict(),run/'model.pt')
        (run/'config.json').write_text(json.dumps(dict(model=name,size=32,threshold=.5,split_sha256=verify(root/'splits'),model_sha256=digest(run/'model.pt'))))
        (run/'history.json').write_text(json.dumps([dict(epoch=1,loss=1.,val_auc=.5)]))
    evaluate(argparse.Namespace(splits=str(root/'splits'),images=str(root/'images'),out=str(root/'final'),runs=runs,batch_size=20))
    assert len(json.loads((root/'final/comparison.json').read_text()))==2
    assert (root/'final/report.md').is_file()
    assert len(list((root/'final').glob('*.png')))==3
    print('Synthetic two-model evaluation and report/plot exports passed; random models, not scientific results.')
