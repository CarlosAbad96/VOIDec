# atenea_train.py — MindSpore LSTM Autoencoder Training
# Huawei ICT Innovation 2025-2026 | VOID Technologies | Ecuador
# Trained on Huawei ModelArts (LA-Mexico City2) with MindSpore 2.0

import numpy as np
import pandas as pd
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor, save_checkpoint
import mindspore.ops as ops

ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")

print("=" * 50)
print("ATENEA 36 - MindSpore Anomaly Detection Training")
print("VOID Technologies | Huawei ICT Innovation 2026")
print("=" * 50)

# 1. Load data
print("\n[1] Loading data...")
df = pd.read_csv("16_04AT.csv")
print(f"    Records loaded: {len(df)}")

# 2. Preprocess
COLS = ["PSI","ConsumoA","ConsumoB","ConsumoC","ConsumoD","ConsumoE"]
df[COLS] = df[COLS].apply(pd.to_numeric, errors="coerce").fillna(0)
col_min = df[COLS].min()
col_max = df[COLS].max()
df_norm = (df[COLS] - col_min) / (col_max - col_min + 1e-8)
np.save("col_min.npy", col_min.values)
np.save("col_max.npy", col_max.values)
print("    Normalization parameters saved.")

# 3. Create sliding windows
WINDOW = 15
data = df_norm.values.astype(np.float32)
X = np.array([data[i:i+WINDOW] for i in range(len(data)-WINDOW)])
print(f"    Windows created: {X.shape} (15 timesteps x 6 features)")

# 4. LSTM Autoencoder Model
class LSTMAutoencoder(nn.Cell):
    def __init__(self, input_size=6, hidden=32, latent=8):
        super().__init__()
        self.enc = nn.LSTM(input_size, hidden, batch_first=True)
        self.enc_fc = nn.Dense(hidden, latent)
        self.dec_fc = nn.Dense(latent, hidden)
        self.dec = nn.LSTM(hidden, input_size, batch_first=True)

    def construct(self, x):
        _, (h, _) = self.enc(x)
        h = h.squeeze(0)
        latent = self.enc_fc(h)
        dec_in = self.dec_fc(latent)
        dec_in = dec_in.unsqueeze(1)
        dec_in = ops.broadcast_to(dec_in, (dec_in.shape[0], WINDOW, dec_in.shape[2]))
        out, _ = self.dec(dec_in)
        return out

# 5. Train
model = LSTMAutoencoder()
optimizer = nn.Adam(model.trainable_params(), learning_rate=0.001)
loss_fn = nn.MSELoss()

def forward_fn(x):
    return loss_fn(model(x), x)

grad_fn = ms.value_and_grad(forward_fn, None, optimizer.parameters)

EPOCHS = 20
BATCH = 64
n_batches = len(X) // BATCH

print(f"\n[2] Training MindSpore LSTM Autoencoder...")
print(f"    Epochs: {EPOCHS} | Batch: {BATCH} | Windows: {len(X)}")
for epoch in range(EPOCHS):
    idx = np.random.permutation(len(X))
    total = 0.0
    for i in range(n_batches):
        batch = Tensor(X[idx[i*BATCH:(i+1)*BATCH]])
        loss, grads = grad_fn(batch)
        optimizer(grads)
        total += float(loss)
    print(f"    Epoch {epoch+1:02d}/{EPOCHS} - Loss: {total/n_batches:.6f}")

# 6. Save model
save_checkpoint(model, "atenea_model.ckpt")
print("\n[3] Model saved: atenea_model.ckpt")

# 7. Compute anomaly threshold
print("[4] Computing anomaly threshold (p95)...")
errors = []
BATCH_INF = 128
SAMPLE = min(len(X), 5000)
step = max(1, len(X) // SAMPLE)
indices = list(range(0, len(X), step))[:SAMPLE]
for i in range(0, len(indices), BATCH_INF):
    batch_idx = indices[i:i+BATCH_INF]
    batch = np.array([X[j] for j in batch_idx])
    x = Tensor(batch)
    pred = model(x)
    errs = ops.reduce_mean((pred - x)**2, (1,2)).asnumpy()
    errors.extend(errs.tolist())

threshold = float(np.percentile(errors, 95))
np.save("threshold.npy", threshold)
print(f"    Anomaly threshold (p95): {threshold:.6f}")
print("\n[DONE] Training complete! Files saved:")
print("  - atenea_model.ckpt")
print("  - col_min.npy, col_max.npy, threshold.npy")
