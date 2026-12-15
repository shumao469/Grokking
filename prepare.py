"""Load the three supplied dual-context observer checkpoints."""
from pathlib import Path
import torch
import pilot as p
ROOT = Path(__file__).resolve().parent
MODELS = {s: ROOT / 'learning_diagnostic' / 'runs' / f'seed_{s}' / 'checkpoint_step_0768.pt'
          for s in (120201, 120202, 120203)}
def model(seed):
    ck = torch.load(MODELS[seed], map_location='cpu', weights_only=False)
    if ck['seed'] != seed or ck['mode'] != 'dual' or ck.get('backbone') != 'adaptive':
        raise ValueError('Checkpoint identity mismatch')
    net = p.pv.ContextObserver('dual', p.pv.fm.FactorialConfig(**ck['config']), ck['norm'])
    net.load_state_dict(ck['state_dict'], strict=True)
    return net.eval()
