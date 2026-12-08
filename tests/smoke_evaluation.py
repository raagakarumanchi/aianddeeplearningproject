import argparse,json,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from skin_project.pipeline import prepare,verify,build_model,digest,evaluate
from skin_project.pipeline import loader, load_evaluation_model, predict, metrics, validation_cutoff
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    pd.DataFrame([dict(image_name=f'i{p}',patient_id=f'p{p}',target=p%2) for p in range(100)]).to_csv(root/'input.csv',index=False)
    prepare(root/'input.csv',root/'splits')
    (root/'images').mkdir()
    validation = pd.read_csv(root/'splits/val.csv')
    test = pd.read_csv(root/'splits/test.csv')
    for row in pd.concat([validation, test]).itertuples():
        Image.new('RGB',(32,32),(row.target*200,100,50)).save(root/'images'/f'{row.image_name}.jpg')
    runs=[]
    for seed, (name, architecture) in enumerate([('cnn', 'cnn'), ('resnet18', 'resnet18'), ('cnn-repeat', 'cnn'), ('cnn-third', 'cnn')], start=42):
        run=root/name;run.mkdir();runs.append(str(run))
        torch.save(build_model(architecture).state_dict(),run/'model.pt')
        (run/'config.json').write_text(json.dumps(dict(model=architecture,seed=seed,size=32,threshold=.5,split_sha256=verify(root/'splits'),model_sha256=digest(run/'model.pt'))))
        (run/'history.json').write_text(json.dumps([dict(epoch=1,loss=1.,val_auc=.5)]))
    evaluate(argparse.Namespace(splits=str(root/'splits'),images=str(root/'images'),out=str(root/'final'),runs=runs[:2],batch_size=20))
    assert len(json.loads((root/'final/comparison.json').read_text()))==2
    assert (root/'final/report.md').is_file()
    assert len(list((root/'final').glob('*.png')))==3
    print('Synthetic two-model evaluation and report/plot exports passed; random models, not scientific results.')
    for name, chosen in [('single', runs[:1]), ('same-architecture', [runs[0], *runs[2:]])]:
        out = root / name
        evaluate(argparse.Namespace(splits=str(root/'splits'), images=str(root/'images'),
                                    out=str(out), runs=chosen, batch_size=20,
                                    summarize_seeds=len(chosen) == 3))
        result = json.loads((out/'comparison.json').read_text())
        assert [row['model'] for row in result] == ['cnn'] * len(chosen)
        assert len(list(out.glob('*_predictions.csv'))) == len(chosen)
    print('Single-run and same-architecture evaluation exports passed.')

    per_seed = pd.read_csv(root/'same-architecture/per_seed.csv')
    summary = pd.read_csv(root/'same-architecture/seed_summary.csv', index_col='metric')
    assert per_seed.seed.tolist() == [42, 44, 45]
    assert abs(summary.loc['roc_auc', 'mean'] - per_seed.roc_auc.mean()) < 1e-12
    assert abs(summary.loc['roc_auc', 'std'] - per_seed.roc_auc.std()) < 1e-12
    print('Three-seed metrics and sample standard deviations passed.')

    members = [runs[0], *runs[2:]]
    ensemble_out = root / 'ensemble'
    evaluate(argparse.Namespace(splits=str(root/'splits'), images=str(root/'images'),
                                out=str(ensemble_out), runs=members, batch_size=20,
                                summarize_seeds=True, ensemble=True, ensemble_min_sensitivity=0.8, optimize_ensemble=True))
    comparison = json.loads((ensemble_out/'comparison.json').read_text())
    ensemble_row = next(row for row in comparison if row['run'] == 'seed-ensemble')
    assert ensemble_row['run'] == 'seed-ensemble'
    member_scores = [
        pd.read_csv(ensemble_out/f"{Path(run).name}_predictions.csv").probability
        for run in members
    ]
    predictions = pd.read_csv(ensemble_out/'seed-ensemble_predictions.csv', float_precision='round_trip')
    np.testing.assert_allclose(predictions.probability, np.mean(member_scores, axis=0))
    options = argparse.Namespace(images=str(root/'images'), size=32, batch_size=20)
    validation_scores = [
        predict(load_evaluation_model(run, {'model': 'cnn'}, 'cpu'),
                loader(validation, options), 'cpu')[1]
        for run in members
    ]
    cutoff = validation_cutoff(validation.target.to_numpy(), np.mean(validation_scores, axis=0))
    assert abs(ensemble_row['threshold'] - cutoff) < 1e-6
    expected_metrics = metrics(test.target.to_numpy(), predictions.probability.to_numpy(),
                               ensemble_row['threshold'])
    assert ensemble_row['tp'] == expected_metrics['tp']
    assert len(pd.read_csv(ensemble_out/'per_seed.csv')) == 3
    print('Ensemble score averages, validation cutoff, and separate seed summary passed.')

    cutoffs = json.loads((ensemble_out/'ensemble_cutoffs.json').read_text())
    baseline, constrained = cutoffs['operating_points']
    assert baseline['threshold'] == ensemble_row['threshold']
    assert constrained['validation']['recall'] >= 0.8
    expected = metrics(test.target.to_numpy(), predictions.probability.to_numpy(),
                       constrained['threshold'])
    assert constrained['test']['fp'] == expected['fp']
    assert constrained['test']['fn'] == expected['fn']
    matched = cutoffs['matched_sensitivity']
    assert [point['run'] for point in matched] == [*(Path(run).name for run in members), 'seed-ensemble', 'weighted-seed-ensemble']
    assert all(point['validation']['recall'] >= 0.8 for point in matched)
    weighted = matched[-1]
    assert weighted['validation']['fp'] <= matched[-2]['validation']['fp']
    weighted_export = pd.read_csv(ensemble_out/'weighted-seed-ensemble_predictions.csv')
    np.testing.assert_allclose(weighted_export.probability,
                               np.average(member_scores, weights=list(weighted['weights'].values()), axis=0))
    assert weighted['test']['fp'] == comparison[-1]['fp']
    provenance = json.loads((ensemble_out/'checkpoint_metadata.json').read_text())
    assert set(provenance) == {Path(run).name for run in members}
    for run in members:
        assert provenance[Path(run).name]['model_sha256'] == digest(Path(run)/'model.pt')
    print('Matched validation sensitivity, held-out error counts, and checkpoint provenance passed.')
