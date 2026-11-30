# SNN Lab – CS2311 – `SNN_Lab_CS2311_11_CH_ID`

Rename `CH_ID` to your own student ID before submitting.

| File | Content |
|------|---------|
| `*_Ex1.ipynb` / `.py` / `.html` | **Ex1** – Encoding (Poisson rate + latency), LIF neuron class (step current), STDP (LTP/LTD, window, weight evolution, encoder→LIF→STDP demo) |
| `*_Ex2.ipynb` / `.py` / `.html` | **Ex2** – CNN → Spiking CNN (CSNN) on MNIST: weight normalisation, rate-coded input, LIF inference, accuracy / confusion matrix |
| `cnn_mnist.pt` | Pre-trained CNN weights used by Ex2 (delete it to re-train, ~1-2 min on CPU) |

The notebooks are already executed (all outputs/figures are inside). To re-run:

```bash
pip install -r requirements.txt
jupyter notebook SNN_Lab_CS2311_11_CH_ID_Ex1.ipynb   # needs only numpy + matplotlib
jupyter notebook SNN_Lab_CS2311_11_CH_ID_Ex2.ipynb   # downloads MNIST automatically (internet needed on first run)
```
The `.py` files are the same code in "percent" cell format (`# %%`), runnable as scripts.

Results obtained (CPU): CNN 98.78 % · CSNN (IF, T = 100) 98.77 % · LIF β = 0.95: 98.7 %.
