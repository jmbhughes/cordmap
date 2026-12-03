"""Experimental: frozen Surya foundation-model features for SUVI.

SUVI 94/131/171/195/284/304 are mapped to AIA 94/131/171/193/211/304; Surya's other 7 channels are
left at their pretraining mean. Each channel is rescaled so its Surya-normalised mean matches
pretraining. On the 8 expert maps these features clustered no better than ``cordmap.unsupervised``
and scored lower in a linear probe, so they are kept here for later fine-tuning work.
Needs: torch, timm, einops, pyyaml, plus SURYA_REPO and SURYA_WEIGHTS paths.
"""
import glob
from scipy.ndimage import affine_transform
from scipy.optimize import brentq
import os, sys, yaml, numpy as np, torch
SURYA_REPO = os.environ.get('SURYA_REPO', 'Surya')          # clone of github.com/NASA-IMPACT/Surya
SURYA_WEIGHTS = os.environ.get('SURYA_WEIGHTS', 'Surya-1.0')  # huggingface.co/nasa-ibm-ai4science/Surya-1.0
sys.path.insert(0, SURYA_REPO)
from surya.models.helio_spectformer import HelioSpectFormer
CFG = yaml.safe_load(open(os.path.join(SURYA_WEIGHTS, 'config.yaml')))
SC = yaml.safe_load(open(os.path.join(SURYA_WEIGHTS, 'scalers.yaml')))
CH = CFG['data']['sdo_channels']

def load_model(img_size=4096):
    m = CFG['model']
    model = HelioSpectFormer(img_size=img_size, patch_size=m['patch_size'], in_chans=len(CH), embed_dim=m['embed_dim'],
        time_embedding={'type': 'linear', 'time_dim': 2}, depth=m['depth'], n_spectral_blocks=m['n_spectral_blocks'],
        num_heads=m['num_heads'], mlp_ratio=m['mlp_ratio'], drop_rate=0.0, window_size=m['window_size'], dp_rank=m['dp_rank'],
        learned_flow=False, use_latitude_in_learned_flow=False, init_weights=False, checkpoint_layers=None,
        rpe=m['rpe'], ensemble=None, finetune=True)
    sd = torch.load(os.path.join(SURYA_WEIGHTS, 'surya.366m.v1.pt'), map_location='cpu', weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print('missing', missing, 'unexpected', [u for u in unexpected][:5], len(unexpected))
    return model.eval()

SUVI_TO_SURYA = {'aia94': 0, 'aia131': 1, 'aia171': 2, 'aia193': 3, 'aia211': 4, 'aia304': 5}  # index into cube (94,131,171,195,284,304)
N, PIX = 4096, 0.6

def to_surya_grid(img):
    s = PIX / 2.5
    c_in, c_out = 639.5, (N - 1) / 2
    return affine_transform(img, np.diag([s, s]), offset=[c_in - s * c_out] * 2, order=1, output_shape=(N, N), cval=0.0)

def calibrate(x, ch):
    """Find k so the Surya-normalised mean of k*x matches the pretraining mean for that channel."""
    sc = SC[ch]; f = float(sc['sl_scale_factor']); target = float(sc['mean'])
    sub = np.clip(x[::8, ::8], 0, None)
    g = lambda lk: np.log1p(np.exp(lk) * sub * f).mean() - target
    lk = brentq(g, -10, 20)
    return np.exp(lk)

def prepare(cube):
    out = np.zeros((len(CH), N, N), np.float32)
    ks = {}
    for ch, i in SUVI_TO_SURYA.items():
        x = to_surya_grid(cube[..., i].astype(np.float32))
        k = calibrate(x, ch); ks[ch] = k
        sc = SC[ch]
        v = np.log1p(np.clip(k * x, 0, None) * float(sc['sl_scale_factor']))
        out[CH.index(ch)] = (v - float(sc['mean'])) / (float(sc['std']) + 1e-8)
    return out, ks  # unmapped channels stay 0, i.e. the pretraining mean


def tokens(model, cube):
    """Final-layer Surya tokens (256, 256, 1280) for a (1280, 1280, 6) SUVI cube. About 1 min on 4 CPUs."""
    x, _ = prepare(cube)
    t = torch.from_numpy(x)[None, :, None].repeat(1, 1, 2, 1, 1)
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        tok = model({'ts': t, 'time_delta_input': torch.tensor([[-60., 0.]])})
    return tok[0].float().numpy().reshape(256, 256, -1)
