import sys, os, time, gc, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                'PixelHop++', 'Channelwise-Saab-Transform'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
from torchvision import datasets as tv_datasets
from skimage.util import view_as_windows


def load_mnist_numpy(data_root='./data'):
    """Download (once) and return MNIST as float32 numpy arrays in [0, 1]."""
    train_ds = tv_datasets.MNIST(data_root, train=True,  download=True)
    test_ds  = tv_datasets.MNIST(data_root, train=False, download=True)
    x_train = train_ds.data.numpy().astype('float32')[:, :, :, np.newaxis] / 255.0
    y_train = train_ds.targets.numpy().astype(int)
    x_test  = test_ds.data.numpy().astype('float32')[:, :, :, np.newaxis] / 255.0
    y_test  = test_ds.targets.numpy().astype(int)
    return (x_train, y_train), (x_test, y_test)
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
TH2             = 0.001


# ─────────────────────────── helpers ────────────────────────────

def shuffle_data(X, y):
    idx = np.random.permutation(len(y))
    return X[idx], y[idx]


def select_balanced_subset(images, labels, n):
    """Randomly sample n/num_class images per class."""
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
    """
    Module 1 shrink callback: optional max-pool then 5×5 neighbourhood patch
    extraction via sliding window.
    """
    pool   = shrinkArg['pool']
    win    = shrinkArg['win']
    stride = shrinkArg['stride']

    # 2-D max pooling
    if pool > 1:
        X = block_reduce(X, block_size=(1, pool, pool, 1), func=np.max)

    # Neighbourhood construction (no padding – images pre-padded to 32×32)
    ch = X.shape[-1]
    X  = view_as_windows(X, (1, win, win, ch), (1, stride, stride, ch))
    return X.reshape(X.shape[0], X.shape[1], X.shape[2], -1)


def Concat(X, concatArg):
    return X


def build_pixelhop(TH1, TH2):
    # Layer 0: standard Saab on raw 5×5 patches (no pooling yet)
    # Layer 1: c/w Saab after 2×2 max-pool  (14×14 → 5×5 window → 10×10)
    # Layer 2: c/w Saab after 2×2 max-pool  ( 5×5 → 5×5 window →  1×1)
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


def extract_hop3(model, X, batch_size=BATCH_SIZE):
    """Extract and flatten Hop-3 features in mini-batches to limit RAM use."""
    parts = []
    for i in range(0, len(X), batch_size):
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


def run_pipeline(TH1, x_tr_sub, x_tr_all, y_tr_all, x_te, y_te,
                 verbose=True):
    """Train Module 1 + extract Hop-3 + train XGBoost. Return metrics."""
    if verbose:
        print(f"\n[TH1={TH1}] Training Module 1 on {len(x_tr_sub)} images ...")

    model = build_pixelhop(TH1, TH2)
    t0 = time.time()
    model.fit(x_tr_sub)
    t_m1 = time.time() - t0
    n_p  = count_params(model)
    if verbose:
        print(f"  Module 1 time : {t_m1:.1f}s  | params: {n_p}")

    if verbose:
        print("  Extracting training Hop-3 features ...")
    tr_feat = extract_hop3(model, x_tr_all)

    if verbose:
        print("  Extracting test Hop-3 features ...")
    te_feat = extract_hop3(model, x_te)

    # Feature standardisation (on GPU if available)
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

    # Module 3 – XGBoost on Hop-3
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

    if verbose:
        print(f"  Module 3 time : {t_m3:.1f}s")
        print(f"  Total time    : {total:.1f}s")
        print(f"  Train acc     : {tr_acc*100:.2f}%")
        print(f"  Test acc      : {te_acc*100:.2f}%")
        print(f"  Model params  : {n_p}")

    return tr_acc, te_acc, n_p, total


# ─────────────────────────── main ───────────────────────────────

if __name__ == '__main__':
    # ── Load and preprocess MNIST ──────────────────────────────
    (x_train, y_train), (x_test, y_test) = load_mnist_numpy()
    x_test  = x_test[:N_TEST]
    y_test  = y_test[:N_TEST]

    # Pad 28×28 → 32×32 so three 5×5 hops (with 2×2 max-pool between) yield
    # spatial output 28→14→5→1, matching Figure 1 in the assignment.
    x_train = np.pad(x_train, ((0,0),(2,2),(2,2),(0,0)), mode='constant')
    x_test  = np.pad(x_test,  ((0,0),(2,2),(2,2),(0,0)), mode='constant')

    # Balanced 10 k-image subset for Module 1
    x_tr_sub, y_tr_sub = select_balanced_subset(x_train, y_train, N_TRAIN_REDUCED)
    print(f"Module 1 training subset: {x_tr_sub.shape}  (1000 images/class)")

    # ── Parts (1) & (2): default hyperparameters ───────────────
    print("\n" + "=" * 60)
    print("Parts (1) & (2): TH1=0.005, TH2=0.001")
    print("=" * 60)
    run_pipeline(0.005, x_tr_sub,
                 x_train, y_train, x_test, y_test)

    # ── Part (3): TH1 ablation with TH2 fixed at 0.001 ────────
    print("\n" + "=" * 60)
    print("Part (3): TH1 ablation  (TH2 = 0.001 fixed)")
    print("=" * 60)

    TH1_list = [0.001, 0.003, 0.005, 0.01, 0.05, 0.1]
    te_accs  = []
    n_params = []

    for th1 in TH1_list:
        _, te_acc, np_, _ = run_pipeline(
            th1, x_tr_sub, x_train, y_train, x_test, y_test
        )
        te_accs.append(te_acc * 100)
        n_params.append(np_)

    # Summary table
    print("\nTH1 ablation summary:")
    print(f"{'TH1':>8}  {'Test Acc (%)':>13}  {'# Params':>10}")
    for th1, acc, np_ in zip(TH1_list, te_accs, n_params):
        print(f"{th1:>8.3f}  {acc:>13.2f}  {np_:>10}")

    # Plot: TH1 vs test accuracy (left axis) + model size (right axis)
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(TH1_list, te_accs, 'b-o', linewidth=2, markersize=7,
             label='Test Accuracy (%)')
    ax1.set_xlabel('TH1 (log scale)', fontsize=12)
    ax1.set_ylabel('Test Accuracy (%)', color='b', fontsize=12)
    ax1.set_xscale('log')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.set_ylim([max(0, min(te_accs) - 2), min(100, max(te_accs) + 2)])

    ax2 = ax1.twinx()
    ax2.plot(TH1_list, n_params, 'r--s', linewidth=2, markersize=7,
             label='# Parameters')
    ax2.set_ylabel('# Parameters', color='r', fontsize=12)
    ax2.tick_params(axis='y', labelcolor='r')

    ax1.set_title('TH1 vs Test Accuracy and Model Size  (TH2 = 0.001)', fontsize=13)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower left')
    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'th1_ablation.png')
    plt.savefig(out_path, dpi=150)
    print(f"\nPlot saved → {out_path}")
    print("Done.")
