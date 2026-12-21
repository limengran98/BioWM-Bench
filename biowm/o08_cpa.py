"""Train native CPA and score the frozen two-known-drug O08 combination folds."""

import argparse
import fcntl
import hashlib
import importlib.machinery
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import sys
from types import ModuleType

import numpy as np
import pandas as pd
import torch
from anndata import AnnData

from biowm.bergen_benchmark import write_json
from biowm.metrics import budget_auc
from biowm.o02_benchmark import population_distance
from biowm.o07_gears import load_arrays
from biowm.o08_benchmark import CONTROL, SEED

REVISION = 'fbd7c0250edc23eff003a10c99655579c53afd63'
FIT = {'epochs': 8, 'batch_size': 128, 'n_latent': 32, 'doser_type': 'logsigm', 'recon_loss': 'gauss',
       'n_hidden_encoder': 128, 'n_hidden_decoder': 128, 'n_layers_encoder': 2, 'n_layers_decoder': 2,
       'use_batch_norm_encoder': False, 'use_batch_norm_decoder': False,
       'n_epochs_pretrain_ae': 1, 'n_epochs_adv_warmup': 2}
METRICS = [0, 1, 2]


def upstream(source):
    package = source / 'cpa'
    if source.name != REVISION or not (package / '_model.py').is_file():
        raise ValueError('Expected the pinned upstream CPA checkout')
    # Import the native model submodule without notebook, plotting or Ray tuner entrypoints.
    if 'cpa' not in sys.modules:
        module = ModuleType('cpa')
        module.__package__ = 'cpa'
        module.__path__ = [str(package)]
        module.__spec__ = importlib.machinery.ModuleSpec('cpa', None, is_package=True)
        sys.modules['cpa'] = module
    from cpa._model import CPA
    from cpa._utils import CPA_REGISTRY_KEYS
    return CPA, CPA_REGISTRY_KEYS


def fit_model(cpa, keys, training, details, seed, device="cpu"):
    labels = training['conditions']
    wells = training['wells']
    features = details['features']
    validation = set()
    for condition in sorted(set(labels)):
        arms = sorted(set(wells[labels == condition]))
        if len(arms) < 2:
            raise ValueError(f'O08 training condition {condition} lacks a separate validation well')
        validation.add(arms[-1])
    obs = pd.DataFrame({'condition': labels, 'dose': ['0.0' if v == CONTROL else '+'.join(['1.0']*len(v.split('+'))) for v in labels],
                        'split': np.where(np.isin(wells, sorted(validation)), 'validation', 'train')},
                       index=[f'cell-{i}' for i in range(len(labels))])
    predict, weights = fit_native(cpa, keys, training['expression'], obs, features, seed,
                                  control=CONTROL, constituents=2, device=device)
    return predict, weights, sorted(validation)


def fit_native(cpa, keys, expression, obs, features, seed, *, control, constituents, device):
    adata = AnnData(X=expression.astype(np.float32, copy=False), obs=obs, var=pd.DataFrame(index=features))
    cpa.pert_encoder = cpa.covars_encoder = cpa.pert_smiles_map = None
    cpa.setup_anndata(adata, perturbation_key='condition', control_group=control, dosage_key='dose',
                      is_count_data=False, categorical_covariate_keys=[], max_comb_len=constituents)
    arch = {name: value for name, value in FIT.items() if name not in ('epochs','batch_size','n_epochs_pretrain_ae','n_epochs_adv_warmup')}
    model = cpa(adata, split_key='split', valid_split='validation', use_rdkit_embeddings=False, seed=seed, **arch)
    training_device = f"cuda:{torch.cuda.current_device()}" if device == "cuda" else False
    model.train(max_epochs=FIT['epochs'], use_gpu=training_device, batch_size=FIT['batch_size'], save_path=False,
                check_val_every_n_epoch=1, early_stopping_patience=FIT['epochs']+1, deterministic=True,
                enable_progress_bar=False, enable_checkpointing=False, logger=False,
                plan_kwargs={'n_epochs_pretrain_ae':FIT['n_epochs_pretrain_ae'], 'n_epochs_adv_warmup':FIT['n_epochs_adv_warmup']})
    if model.runner.trainer.strategy.root_device.type != device:
        raise RuntimeError(f"CPA did not train on the requested {device} device")
    model.module.to(device).eval()

    def predict(inputs):
        references = torch.from_numpy(inputs['controls'].astype(np.float32, copy=False)).to(device)
        conditions = inputs['conditions']
        pert_ids = torch.tensor([[model.pert_encoder[drug] for drug in label.split('+')]
                                 for label in conditions], dtype=torch.long, device=device)
        # The native prediction helper indexes this categorical label to build
        # its mixup fields. With alpha=0, only the requested drug IDs affect predictions.
        _, condition_ids = np.unique(conditions, return_inverse=True)
        condition_ids = torch.from_numpy(condition_ids).unsqueeze(1).to(device)
        if pert_ids.ndim != 2 or pert_ids.shape[1] != constituents:
            raise ValueError('Unexpected number of measured constituents in a CPA condition')
        with torch.inference_mode():
            batches = []
            for row in torch.arange(len(references), device=device).split(FIT['batch_size']):
                tensors = {
                    keys.X_KEY: references[row],
                    keys.PERTURBATION_KEY: condition_ids[row],
                    keys.PERTURBATIONS: pert_ids[row],
                    keys.PERTURBATIONS_DOSAGES: torch.ones_like(pert_ids[row], dtype=torch.float32),
                }
                batches.append(model.module.get_expression(tensors, n_samples=1)['px'].cpu().numpy())
        predicted = np.concatenate(batches)
        if predicted.shape != tuple(references.shape) or not np.isfinite(predicted).all():
            raise ValueError('CPA predicted invalid query dimensions or nonfinite expression')
        return predicted

    return predict, {'state_dict':model.module.state_dict(), 'perturbation_order':model.pert_encoder,
                     'feature_ids':features}


def evaluate(inputs, fold, predict, training_mean):
    def load(role):
        observed = load_arrays(inputs / f'fold-{fold}.{role}-inputs.npz')
        measured = load_arrays(inputs / f'fold-{fold}.{role}-truth.npz')['expression']
        return observed, measured

    def score(observed, measured, predicted):
        labels = observed['conditions']
        return {name: float(population_distance(measured[labels==name],predicted[labels==name]))
                for name in sorted(set(labels))}

    query, truth = load('query')
    outcome = predict(query)
    pred_mean = np.repeat(training_mean[None, :], len(truth), axis=0)
    scores = {'B11': [], 'mean': []}
    residuals = []
    for budget in METRICS:
        if budget:
            observed, measured = load(f'support-{budget}')
            estimate = predict(observed)
            labels = observed['conditions']
            residuals.append({name:(measured[labels==name]-estimate[labels==name]).mean(axis=0)
                              for name in sorted(set(labels))})
        adjusted = outcome if not residuals else outcome+np.stack([np.mean([r[name] for r in residuals],axis=0)
                                                                  for name in query['conditions']])
        for method, predicted in (('B11', adjusted), ('mean', pred_mean)):
            values = score(query, truth, predicted)
            scores[method].append({'budget':budget, 'energy_distance':float(np.mean(list(values.values()))),
                                   'energy_distance_by_arm':values})
    return {name:{'budgets':entries, 'budget_auc':budget_auc([(point['budget'],point['energy_distance']) for point in entries], max_budget=METRICS[-1])}
            for name, entries in scores.items()}


def run(inputs, output, source, *, device="cpu"):
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA-visible device is required for the GPU CPA run")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    cpa, keys = upstream(source)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    spec_file = inputs/'run-spec.json'
    spec = json.loads(spec_file.read_text())
    if (spec['source'],spec['task'],spec['variant']) != ('O08','B','combo_endpoint_heldout_combination'):
        raise ValueError('Expected the frozen O08 combination experiment')
    model_spec = {'model_track':'controlled_from_scratch', 'upstream_revision':REVISION,
                  'source_spec_sha256':hashlib.sha256(spec_file.read_bytes()).hexdigest(), 'fit':FIT,
                  'validation':'one measured initial-training well per known arm',
                  'support_update':'mean arm-specific residual, equal weighting of revealed wells'}
    write_json(output/'fit-spec.json',model_spec,freeze=True)
    packages = {name: metadata.version(name) for name in {item.metadata['Name'] for item in metadata.distributions()}}
    runtime = {'python': platform.python_version(), 'device': device, 'threads': 1,
               'packages': dict(sorted(packages.items())), 'upstream_source': str(source),
               'upstream_revision': REVISION}
    if device == "cuda":
        runtime["cuda"] = {"torch_cuda": torch.version.cuda, "device_name": torch.cuda.get_device_name(),
                           "compute_capability": list(torch.cuda.get_device_capability()),
                           "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                           "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                           "cudnn_tf32": torch.backends.cudnn.allow_tf32}
    write_json(output / 'runtime-lock.json', runtime, freeze=True)
    fold_scores = {}
    for fold, details in spec['folds'].items():
        training = load_arrays(inputs/f'fold-{fold}.fit.npz')
        if set(training['conditions']) & set(details['all_heldout_combinations']):
            raise ValueError('A held-out combination appears in the fit arm set')
        predict, weights, val = fit_model(cpa,keys,training,details,SEED+int(fold),device)
        scores = evaluate(inputs,fold,predict,training['training_mean'])
        checkpoint = output/f'B11.fold-{fold}.pt'
        partial = checkpoint.with_suffix('.pt.tmp')
        torch.save({'method':'B11','fold':int(fold),'fit_spec':model_spec,**weights},partial)
        partial.replace(checkpoint)
        write_json(output/f'B11.fold-{fold}.metrics.json',{'fold':int(fold),'validation_wells':val,'scores':scores,
                   'training_cells':len(training['expression']),'query_arms':details['scored_two_seen_combinations']})
        fold_scores[fold] = {name:value['budget_auc'] for name,value in scores.items()}
        print('B11 fold',fold,'budget AUC',fold_scores[fold],flush=True)
    write_json(output/'summary.json',{'source':'O08','task':'B','method':'B11','variant':'controlled_from_scratch',
                                      'folds':fold_scores})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.inputs,args.output,args.source,device=args.device)
