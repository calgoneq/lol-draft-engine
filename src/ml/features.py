"""Frozen pre-game aggregates only. Shared NumPy implementation for train and inference."""
import hashlib
import json
from dataclasses import asdict

import numpy as np

from src.engine.math_model import COMPONENT_NAMES


def engine_signature(model):
    weights=asdict(model.weights);weights['role_pairs']=weights['role_pairs'].tolist()
    payload=dict(semantics='phase5_v1',artifact=model.data.metadata.get('artifact_sha256'),weights=weights,
                 component_names=COMPONENT_NAMES,composition=hashlib.sha256(model.data.composition.tobytes()).hexdigest())
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def component_matrix(model, own, enemy):
    parts=model.score_batch(own,enemy,side=1,components=True)
    return np.column_stack([parts[k] for k in COMPONENT_NAMES])


def aggregate_features(model, own, enemy):
    """Canonical Blue/Red inputs; no champion IDs, PUUIDs, labels or actual postgame stats."""
    own=np.asarray(own,dtype=int).reshape(-1,5);enemy=np.asarray(enemy,dtype=int).reshape(-1,5)
    own,enemy=np.broadcast_arrays(own,enemy)
    values={}
    parts=component_matrix(model,own,enemy)
    for i,name in enumerate(COMPONENT_NAMES):values['component_'+name]=parts[:,i]
    for label,nodes in (('blue',own),('red',enemy)):
        comp=model.data.composition[nodes]
        for j,name in enumerate(('ad','ap','true','cc','engage','disengage','frontline','waveclear','range')):
            values[f'{label}_{name}_sum']=comp[:,:,j].sum(axis=1)
            values[f'{label}_{name}_std']=comp[:,:,j].std(axis=1)
        values[label+'_base_sum']=model.data.base[nodes].sum(axis=1)
        values[label+'_base_std']=model.data.base[nodes].std(axis=1)
        values[label+'_support_log_mean']=np.log1p(model.data.counts[nodes]).mean(axis=1)
        gd=model.data.gd15[nodes]
        values[label+'_expected_gd15_sum']=np.nan_to_num(gd).sum(axis=1)/1000
        values[label+'_gd_missing']=np.isnan(gd).sum(axis=1)
    for role in range(5):
        values[f'role_{role}_base_diff']=model.data.base[own[:,role]]-model.data.base[enemy[:,role]]
    return np.column_stack(list(values.values())).astype(np.float64),list(values)
