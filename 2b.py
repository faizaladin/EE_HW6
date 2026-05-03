import sys, os, time, gc, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                'PixelHop++', 'Channelwise-Saab-Transform'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
from tqdm import tqdm
from torchvision import datasets as tv_datasets
from skimage.util import view_as_windows
from skimage.measure import block_reduce
import xgboost as xgb

from pixelhop import Pixelhop

warnings.filterwarnings("ignore")
np.random.seed(1)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {DEVICE}")

N_TRAIN_REDUCED = 10000
N_TEST          = 10000
BATCH_SIZE      = 2000
TH1             = 0.005
TH2             = 0.001


# ─────────────────────────── helpers ────────────────────────────

def load_mnist_numpy(data_root='./data'):
    train_ds = tv_datasets.MNIST(data_root, train=True,  download=True)
    test_ds  = tv_datasets.MNIST(data_root, train=False, download=True)
    x_train = train_ds.data.numpy().astype('float32')[:, :, :, np.newaxis] / 255.0
    y_train = train_ds.targets.numpy().astype(int)
    x_test  = test_ds.data.numpy().astype('float32')[:, :, :, np.newaxis] / 255.0
    y_test  = test_ds.targets.numpy().astype(int)
    return (x_train, y_train), (x_test, y_test)


def shuffle_data(X, y):
    idx = np.random.permutation(len(y))
    return X[idx], y[idx]


def select_balanced_subset(images, labels, n):
    classes   = np.unique(labels)
    per_class = n // len(classes)
    images, labels = shuffle_data(images, labels)
    imgs, lbls = [], []
    for c in classes:
        mask = labels == c
        imgs.append(images[mask][:per_class])
        lbls.append(np.full(per_class, c))
    imgs, lbls = np.concatenate(imgs), np.concatenate(lbls)
    return shuffle_data(imgs, lbls)


def Shrink(X, shrinkArg):
    pool   = shrinkArg['pool']
    win    = shrinkArg['win']
    stride = shrinkArg['stride']
    if pool > 1:
        X = block_reduce(X, block_size=(1, pool, pool, 1), func=np.max)
    ch = X.shape[-1]
    X  = view_as_windows(X, (1, win, win, ch), (1, stride, stride, ch))
    return X.reshape(X.shape[0], X.shape[1], X.shape[2], -1)


def Concat(X, concatArg):
    return X


def build_pixelhop_pp(TH1, TH2):
    """PixelHop++: channel-wise Saab for layers 1 and 2."""
    SaabArgs = [
        {'num_AC_kernels': -1, 'needBias': False, 'cw': False},
        {'num_AC_kernels': -1, 'needBias': True,  'cw': True},
        {'num_AC_kernels': -1, 'needBias': True,  'cw': True},
    ]
    shrinkArgs = [
        {'func': Shrink, 'pool': 1, 'win': 5, 'stride': 1},
        {'func': Shrink, 'pool': 2, 'win': 5, 'stride': 1},
        {'func': Shrink, 'pool': 2, 'win': 5, 'stride': 1},
    ]
    return Pixelhop(depth=3, TH1=TH1, TH2=TH2,
                    SaabArgs=SaabArgs, shrinkArgs=shrinkArgs,
                    concatArg={'func': Concat})


def build_pixelhop(TH1, TH2):
    """PixelHop: basic Saab (no channel-wise) for all layers."""
    SaabArgs = [
        {'num_AC_kernels': -1, 'needBias': False, 'cw': False},
        {'num_AC_kernels': -1, 'needBias': True,  'cw': False},
        {'num_AC_kernels': -1, 'needBias': True,  'cw': False},
    ]
    shrinkArgs = [
        {'func': Shrink, 'pool': 1, 'win': 5, 'stride': 1},
        {'func': Shrink, 'pool': 2, 'win': 5, 'stride': 1},
        {'func': Shrink, 'pool': 2, 'win': 5, 'stride': 1},
    ]
    return Pixelhop(depth=3, TH1=TH1, TH2=TH2,
                    SaabArgs=SaabArgs, shrinkArgs=shrinkArgs,
                    concatArg={'func': Concat})


def extract_hop3(model, X, batch_size=BATCH_SIZE, desc='Extracting'):
    parts = []
    batches = range(0, len(X), batch_size)
    for i in tqdm(batches, desc=desc, unit='batch'):
        Xb = X[i:i + batch_size]
        f  = model.transform_singleHop(Xb, layer=0)
        f  = model.transform_singleHop(f,  layer=1)
        f  = model.transform_singleHop(f,  layer=2)
        parts.append(f.reshape(len(Xb), -1))
        gc.collect()
    return np.concatenate(parts, axis=0)


def count_params(model):
    total = 0
    for saab_list in model.par.values():
        for saab in saab_list:
            total += saab.Kernels.size
    return total


def standardize(tr_feat, te_feat):
    if DEVICE == 'cuda':
        tr_t = torch.from_numpy(tr_feat).cuda()
        te_t = torch.from_numpy(te_feat).cuda()
        std_t = tr_t.std(dim=0, keepdim=True)
        std_t[std_t == 0] = 1.0
        tr_feat = (tr_t / std_t).cpu().numpy()
        te_feat = (te_t / std_t).cpu().numpy()
    else:
        std = np.std(tr_feat, axis=0, keepdims=True)
        std[std == 0] = 1.0
        tr_feat /= std
        te_feat /= std
    return tr_feat, te_feat


def run_pipeline(builder, label, x_tr_sub, x_tr_all, y_tr_all, x_te, y_te):
    print(f"\n[{label}] Training Module 1 on {len(x_tr_sub)} images ...")
    model = builder(TH1, TH2)

    t0 = time.time()
    model.fit(x_tr_sub)
    t_m1 = time.time() - t0
    n_p  = count_params(model)
    print(f"  Module 1 time : {t_m1:.1f}s  | params: {n_p}")

    tr_feat = extract_hop3(model, x_tr_all, desc='  Train features')
    te_feat = extract_hop3(model, x_te,     desc='  Test features ')

    tr_feat, te_feat = standardize(tr_feat, te_feat)

    clf = xgb.XGBClassifier(
        tree_method='hist', device=DEVICE,
        objective='multi:softprob',
        max_depth=6, n_estimators=100,
        min_child_weight=5, gamma=5,
        subsample=0.8, learning_rate=0.1,
        colsample_bytree=1.0,
        eval_metric='mlogloss',
    )
    t1 = time.time()
    clf.fit(tr_feat, y_tr_all)
    t_m3 = time.time() - t1

    tr_acc = clf.score(tr_feat, y_tr_all)
    te_acc = clf.score(te_feat, y_te)
    total  = t_m1 + t_m3

    print(f"  Module 3 time : {t_m3:.1f}s")
    print(f"  Total time    : {total:.1f}s")
    print(f"  Train acc     : {tr_acc*100:.2f}%")
    print(f"  Test acc      : {te_acc*100:.2f}%")
    print(f"  Model params  : {n_p}")

    return tr_acc, te_acc, n_p, total


# ─────────────────────────── main ───────────────────────────────

if __name__ == '__main__':
    (x_train, y_train), (x_test, y_test) = load_mnist_numpy()
    x_test  = x_test[:N_TEST]
    y_test  = y_test[:N_TEST]

    x_train = np.pad(x_train, ((0,0),(2,2),(2,2),(0,0)), mode='constant')
    x_test  = np.pad(x_test,  ((0,0),(2,2),(2,2),(0,0)), mode='constant')

    x_tr_sub, y_tr_sub = select_balanced_subset(x_train, y_train, N_TRAIN_REDUCED)
    print(f"Module 1 training subset: {x_tr_sub.shape}  (1000 images/class)")

    print("\n" + "=" * 60)
    print(f"TH1={TH1}, TH2={TH2}")
    print("=" * 60)

    results = {}
    for label, builder in [("PixelHop++", build_pixelhop_pp),
                            ("PixelHop",   build_pixelhop)]:
        tr_acc, te_acc, n_p, total = run_pipeline(
            builder, label,
            x_tr_sub, x_train, y_train, x_test, y_test
        )
        results[label] = dict(tr_acc=tr_acc, te_acc=te_acc, n_p=n_p, total=total)

    # ── Comparison table ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Comparison: PixelHop vs PixelHop++")
    print("=" * 60)
    print(f"{'Model':>12}  {'Train Acc (%)':>14}  {'Test Acc (%)':>13}  {'# Params':>10}  {'Time (s)':>9}")
    for label, r in results.items():
        print(f"{label:>12}  {r['tr_acc']*100:>14.2f}  {r['te_acc']*100:>13.2f}  {r['n_p']:>10}  {r['total']:>9.1f}")

    # ── Bar chart comparison ──────────────────────────────────────
    labels  = list(results.keys())
    tr_accs = [results[l]['tr_acc'] * 100 for l in labels]
    te_accs = [results[l]['te_acc'] * 100 for l in labels]
    n_ps    = [results[l]['n_p']          for l in labels]
    times   = [results[l]['total']        for l in labels]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    x = np.arange(len(labels))
    w = 0.35
    axes[0].bar(x - w/2, tr_accs, w, label='Train', color='steelblue')
    axes[0].bar(x + w/2, te_accs, w, label='Test',  color='orange')
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels)
    axes[0].set_ylabel('Accuracy (%)'); axes[0].set_title('Accuracy Comparison')
    axes[0].legend(); axes[0].set_ylim([min(tr_accs + te_accs) - 2, 101])

    axes[1].bar(labels, n_ps, color=['steelblue', 'orange'])
    axes[1].set_ylabel('# Parameters'); axes[1].set_title('Model Size Comparison')

    axes[2].bar(labels, times, color=['steelblue', 'orange'])
    axes[2].set_ylabel('Time (s)'); axes[2].set_title('Runtime Comparison')

    fig.suptitle(f'PixelHop vs PixelHop++  (TH1={TH1}, TH2={TH2})', fontsize=13)
    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'pixelhop_comparison.png')
    plt.savefig(out_path, dpi=150)
    print(f"\nPlot saved → {out_path}")
    print("Done.")
