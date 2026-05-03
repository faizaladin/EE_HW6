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
from sklearn.metrics import confusion_matrix

from pixelhop import Pixelhop

warnings.filterwarnings("ignore")
np.random.seed(1)

DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 2000
TH1        = 0.005
TH2        = 0.001
CLASS_NAMES = [str(i) for i in range(10)]

print(f"Using device: {DEVICE}")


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
    return shuffle_data(np.concatenate(imgs), np.concatenate(lbls))


def Shrink(X, shrinkArg):
    pool, win, stride = shrinkArg['pool'], shrinkArg['win'], shrinkArg['stride']
    if pool > 1:
        X = block_reduce(X, block_size=(1, pool, pool, 1), func=np.max)
    ch = X.shape[-1]
    X  = view_as_windows(X, (1, win, win, ch), (1, stride, stride, ch))
    return X.reshape(X.shape[0], X.shape[1], X.shape[2], -1)


def Concat(X, concatArg):
    return X


def build_pixelhop_pp(TH1, TH2):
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


def extract_hop3(model, X, batch_size=BATCH_SIZE, desc='Extracting'):
    parts = []
    for i in tqdm(range(0, len(X), batch_size), desc=desc, unit='batch'):
        Xb = X[i:i + batch_size]
        f  = model.transform_singleHop(Xb, layer=0)
        f  = model.transform_singleHop(f,  layer=1)
        f  = model.transform_singleHop(f,  layer=2)
        parts.append(f.reshape(len(Xb), -1))
        gc.collect()
    return np.concatenate(parts, axis=0)


def standardize(tr_feat, te_feat):
    if DEVICE == 'cuda':
        tr_t  = torch.from_numpy(tr_feat).cuda()
        te_t  = torch.from_numpy(te_feat).cuda()
        std_t = tr_t.std(dim=0, keepdim=True)
        std_t[std_t == 0] = 1.0
        return (tr_t / std_t).cpu().numpy(), (te_t / std_t).cpu().numpy()
    std = np.std(tr_feat, axis=0, keepdims=True)
    std[std == 0] = 1.0
    return tr_feat / std, te_feat / std


# ─────────────────────────── plots ──────────────────────────────

def plot_confusion_matrix(cm, out_path):
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(CLASS_NAMES, fontsize=11)
    ax.set_yticklabels(CLASS_NAMES, fontsize=11)
    ax.set_xlabel('Predicted', fontsize=13)
    ax.set_ylabel('True', fontsize=13)
    ax.set_title('Confusion Matrix (row-normalised)', fontsize=14)
    thresh = 0.5
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f'{cm[i,j]}',
                    ha='center', va='center', fontsize=8,
                    color='white' if cm_norm[i, j] > thresh else 'black')
    fig.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved → {out_path}")


def plot_confused_examples(x_test_raw, y_test, y_pred, top_pairs, n_examples=5, out_path=None):
    n_pairs = len(top_pairs)
    fig, axes = plt.subplots(n_pairs, n_examples,
                             figsize=(n_examples * 2, n_pairs * 2.2))
    for row, (true_cls, pred_cls) in enumerate(top_pairs):
        mask = (y_test == true_cls) & (y_pred == pred_cls)
        idxs = np.where(mask)[0][:n_examples]
        for col in range(n_examples):
            ax = axes[row, col] if n_pairs > 1 else axes[col]
            if col < len(idxs):
                ax.imshow(x_test_raw[idxs[col]], cmap='gray')
                if col == 0:
                    ax.set_ylabel(f'True {true_cls}\n→ Pred {pred_cls}', fontsize=9)
            else:
                ax.axis('off')
                continue
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle('Misclassified Examples (top confused pairs)', fontsize=13)
    fig.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Confused examples saved → {out_path}")


# ─────────────────────────── main ───────────────────────────────

if __name__ == '__main__':
    HERE = os.path.dirname(os.path.abspath(__file__))

    # ── Load full MNIST ────────────────────────────────────────
    (x_train, y_train), (x_test, y_test) = load_mnist_numpy()
    x_test_raw = x_test[:, :, :, 0].copy()   # keep unpadded for display

    x_train = np.pad(x_train, ((0,0),(2,2),(2,2),(0,0)), mode='constant')
    x_test  = np.pad(x_test,  ((0,0),(2,2),(2,2),(0,0)), mode='constant')

    print(f"Train: {x_train.shape}  Test: {x_test.shape}")

    # ── Module 1: train on balanced 10 k subset ────────────────
    x_tr_sub, _ = select_balanced_subset(x_train, y_train, 10000)
    print(f"\nTraining Module 1 on {len(x_tr_sub)} images (1000/class) ...")
    model = build_pixelhop_pp(TH1, TH2)
    t0 = time.time()
    model.fit(x_tr_sub)
    print(f"  Module 1 time: {time.time()-t0:.1f}s")

    # ── Extract Hop-3 from ALL 60 k train + 10 k test ──────────
    tr_feat = extract_hop3(model, x_train, desc='  Train (60k)')
    te_feat = extract_hop3(model, x_test,  desc='  Test  (10k)')

    tr_feat, te_feat = standardize(tr_feat, te_feat)

    # ── Module 3: XGBoost on all 60 k ─────────────────────────
    print("\nTraining Module 3 on 60,000 images ...")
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
    clf.fit(tr_feat, y_train)
    print(f"  Module 3 time: {time.time()-t1:.1f}s")

    tr_acc = clf.score(tr_feat, y_train)
    te_acc = clf.score(te_feat, y_test)
    print(f"\n  Train acc : {tr_acc*100:.2f}%")
    print(f"  Test  acc : {te_acc*100:.2f}%")

    # ── (1) Confusion matrix ───────────────────────────────────
    y_pred = clf.predict(te_feat)
    cm     = confusion_matrix(y_test, y_pred)

    plot_confusion_matrix(cm, os.path.join(HERE, 'confusion_matrix.png'))

    error_rates = 1.0 - cm.diagonal() / cm.sum(axis=1)
    print("\nPer-class error rates:")
    print(f"{'Class':>7}  {'Error Rate':>11}")
    for c, er in enumerate(error_rates):
        print(f"{CLASS_NAMES[c]:>7}  {er*100:>10.2f}%")
    best  = int(np.argmin(error_rates))
    worst = int(np.argmax(error_rates))
    print(f"\nLowest  error: class '{CLASS_NAMES[best]}'  ({error_rates[best]*100:.2f}%)")
    print(f"Highest error: class '{CLASS_NAMES[worst]}' ({error_rates[worst]*100:.2f}%)")

    # ── (2) Top confused pairs ─────────────────────────────────
    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    flat_top = np.argsort(cm_off.ravel())[::-1][:6]
    top_pairs = [(int(idx // 10), int(idx % 10)) for idx in flat_top]

    print("\nTop confused pairs  (true → predicted, count):")
    for true_c, pred_c in top_pairs:
        print(f"  {CLASS_NAMES[true_c]} → {CLASS_NAMES[pred_c]} : {cm[true_c, pred_c]}")

    plot_confused_examples(
        x_test_raw, y_test, y_pred,
        top_pairs[:3],
        n_examples=5,
        out_path=os.path.join(HERE, 'confused_examples.png')
    )

    print("\nDone.")
