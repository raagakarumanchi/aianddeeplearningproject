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
    for name, architecture in [('cnn', 'cnn'), ('resnet18', 'resnet18'), ('cnn-repeat', 'cnn')]:
        run=root/name;run.mkdir();runs.append(str(run))
        torch.save(build_model(architecture).state_dict(),run/'model.pt')
        (run/'config.json').write_text(json.dumps(dict(model=architecture,size=32,threshold=.5,split_sha256=verify(root/'splits'),model_sha256=digest(run/'model.pt'))))
        (run/'history.json').write_text(json.dumps([dict(epoch=1,loss=1.,val_auc=.5)]))
    evaluate(argparse.Namespace(splits=str(root/'splits'),images=str(root/'images'),out=str(root/'final'),runs=runs[:2],batch_size=20))
    assert len(json.loads((root/'final/comparison.json').read_text()))==2
    assert (root/'final/report.md').is_file()
    assert len(list((root/'final').glob('*.png')))==3
    print('Synthetic two-model evaluation and report/plot exports passed; random models, not scientific results.')
    for name, chosen in [('single', runs[:1]), ('same-architecture', runs[::2])]:
        out = root / name
        evaluate(argparse.Namespace(splits=str(root/'splits'), images=str(root/'images'),
                                    out=str(out), runs=chosen, batch_size=20))
        result = json.loads((out/'comparison.json').read_text())
        assert [row['model'] for row in result] == ['cnn'] * len(chosen)
        assert len(list(out.glob('*_predictions.csv'))) == len(chosen)
    print('Single-run and same-architecture evaluation exports passed.')
