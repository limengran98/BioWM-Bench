"""Replay the remaining frozen predictors without optimization."""
from functools import lru_cache
from types import SimpleNamespace
import torch
import numpy as np
from .inputs import BASE, RUN, pooled, doc


def cuda_normal(shape, seed, offset):
    """Float32 normal draws on the original CUDA Philox grid, for these small batches.
    One four-word invocation per active thread, first output only (numel <= grid).
    """
    size=int(np.prod(shape))
    assert size<32768
    mask=2**32-1
    a=np.full(size, offset,dtype=np.uint64)
    b=np.zeros_like(a)
    c=np.arange(size,dtype=np.uint64)
    d=np.zeros_like(a)
    l,h=seed&mask,seed>>32
    for _ in range(10):
        x,y=a*0xD2511F53,c*0xCD9E8D57
        a,b,c,d=(y>>32)^b^l, y&mask, (x>>32)^d^h, x&mask
        l,h=(l+0x9E3779B9)&mask,(h+0xBB67AE85)&mask
    u=(a.astype(np.float32)+.5)*np.float32(2**-32)
    phi=(b.astype(np.float32)+.5)*np.float32(2*np.pi*2**-32)
    return torch.from_numpy((np.sqrt(-2*np.log(u))*np.sin(phi)).reshape(shape))


def flow(i,f,spec,inputs,width,ck):
    from biowm.o02_benchmark import SEED
    from biowm import m04_mioflow, m04_scnode
    if i==212:
        from optim.running import constructscNODEModel
        model=constructscNODEModel(width,**m04_scnode.SCNODE_SETTINGS)
    else:
        from mioflow.core.models.ode_model import ODEFunc
        from mioflow.gaga import Autoencoder
        from torch import nn
        model=m04_mioflow.FluorescenceFlow.__new__(m04_mioflow.FluorescenceFlow)
        nn.Module.__init__(model)
        model.gaga=Autoencoder(30,2)
        model.drift=ODEFunc(input_dim=2,hidden_dim=64)
        for name,v in ck["state_dict"].items():
            if "." not in name: model.register_buffer(name,torch.empty_like(v))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    output={k:np.empty_like(x["controls"]) for k,x in inputs.items()}
    draw=0
    for label in spec["heldout_targets"]:
        for k,x in inputs.items():
            mask=x["targets"]==label
            cells=torch.from_numpy(x["controls"][mask])
            if i==212:
                mu,std=model.latent_encoder(cells)
                z=mu+std*cuda_normal(mu.shape,SEED+f,draw)
                draw+=1
                val=model.obs_decoder(m04_scnode.evolve(model,z,1.)[:,-1,:])
            else:
                val=model(cells,1.)
            output[k][mask]=val.numpy()
    return output


@lru_cache(None)
def embeddings(source,checksum):
    from biowm.o07_sclambda import read_embeddings
    root=RUN/("O03/b-untargeted-v1" if source=="O03" else "O07/b-whole-v1")
    genes=set()
    for info in doc(root/"run-spec.json")["folds"].values():
        genes.update(info["heldout_targets"])
    return read_embeddings(BASE/"models/pretrained/B15/GPT_3_5_gene_embeddings_3-large.pickle",checksum,genes)[0]


def restore(i,f,metric,ck):
    spec,_,inputs,_=pooled(metric.parent.parent,f,1 if i<=218 else 2)
    width=inputs["query"]["controls"].shape[1]
    if i in (212,213):
        return flow(i,f,spec,inputs,width,ck)
    if i in (215,222,223):
        from biowm.o07_gears import MODEL,BATCH_SIZE,batch
        from gears.model import GEARS_Model
        mapping={g:j for j,g in enumerate(ck["perturbation_gene_order"])}
        model=GEARS_Model({**MODEL,**ck["graphs"],"device":"cpu","num_genes":width,"num_perts":len(mapping)})
        def predict(x,tags):
            return torch.cat([model(batch(x[j:j+BATCH_SIZE],tags[j:j+BATCH_SIZE],mapping))
                              for j in range(0,len(x),BATCH_SIZE)]).numpy()
    elif i in (217,225):
        from biowm.o07_txpert import BATCH,CONTROL_MODEL,PERT_MODEL,ARCHITECTURE
        from gspp.models.txpert import TxPert
        mapping={g:j for j,g in enumerate(ck["perturbation_gene_order"])}
        graph=SimpleNamespace(graph_dict={"go":(ck["edge_index"],ck["edge_weight"],len(mapping))})
        model=TxPert(input_dim=width,output_dim=width,adata_output_dim=width,graph=graph,
                     device="cpu",cntr_model_args=dict(CONTROL_MODEL),pert_model_args=dict(PERT_MODEL),**ARCHITECTURE)
        def predict(x,tags):
            return torch.cat([model(x[b],[[mapping[g]] for g in tags[b.numpy()]],None)[0]
                              for b in torch.arange(len(x)).split(BATCH)]).numpy()
    else:
        from sclambda.networks import Net
        model=Net(x_dim=width,p_dim=3072,latent_dim=30,hidden_dim=128,use_tg_coord=False)
        vectors=embeddings("O03" if i==218 else "O07",ck["embedding_sha256"])
        center=ck["training_control_center"].reshape(1,-1)
        def predict(x,tags):
            out=torch.empty_like(x)
            for j,g in enumerate(sorted(set(tags))):
                mask=tags==g
                ref=x[mask]-center
                mu,lv=model.Encoder_x(ref)
                z=mu+torch.exp(.5*lv)*cuda_normal(mu.shape,ck["seed"]+1,j)
                code=model.Encoder_p(torch.from_numpy(vectors[g]).repeat(len(ref),1))
                out[mask]=model.Decoder_x(z+code)+center
            return out.numpy()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return {k:predict(torch.from_numpy(x["controls"]),x["targets"]) for k,x in inputs.items()}
