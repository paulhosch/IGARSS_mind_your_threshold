# Mind Your Threshold: code, data and literature table

Code, score histograms and literature table behind the IGARSS 2027 paper
"Mind Your Threshold: How Training and Validation Prevalence Together Shape Your Flood Maps".

Machine learning models for flood mapping give every pixel a flood probability, and a threshold turns the probabilities
into a map. The paper tests how three choices change the map: the prevalence (share of flooded pixels) of the training
data, the prevalence of the validation data on which the threshold is tuned, and the tuning metric.

## Reproduce the results (no GPU, no raw data)

```bash
pip install numpy pandas matplotlib
python analysis.py    # results/*.csv, about 10 seconds
python figures.py     # figures/fig1.pdf, fig2.pdf, table1.tex (needs the font Liberation Serif)
```

| file | content | used in |
|---|---|---|
| `results/operating_points.csv` | threshold, recall and specificity of the U-Net at each training and validation prevalence | Fig. 2 |
| `results/changes.csv` | changes in recall and specificity with 95 % intervals | Table I, Sections IV-A and IV-D |
| `results/auc.csv` | area under the ROC curve at each training prevalence | Section IV-A |

Prevalences are in percent. `threshold` is the mean of the selected thresholds over seeds and floods.

## Data

`data/histograms/<model>_<training>_seed<k>.npz` holds the scores of one trained model on the test floods.

- **Models:** `unet`, `floodvit` and `rf` (random forest), each with seeds 0 to 2.
- **Training:** `prev05`, `prev08`, `prev10`, `prev20`, `prev30` and `prev43` were trained on all tiles at 5, 8.4, 10, 20,
  30.2 and 43 % prevalence. `dropped` was trained without the tiles under 2 % flood.
- **`floods`:** Kuro Siwo event numbers of the 15 test floods (14 for FloodViT).
- **`flood`, `dry`:** pixel counts of flooded and dry land, with the shape floods x 2 x 1000. The second axis separates
  tiles under 2 % flood from the others. The third is the score bin. Scores are log odds from -12 to 12, and bin 500
  starts at a probability of 0.5.

The forest is scored on a sample of about 400,000 pixels per flood, the networks on all pixels.

`data/fig1_tile/tile.npz` holds the tile shown in Fig. 1: VV image, reference mask and U-Net score bins.

## Train the models again (optional)

This needs the [Kuro Siwo GRD webdataset](https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset) and, for the
networks, a GPU with more than 30 GB of memory. FloodViT also needs a clone of the
[Kuro Siwo repository](https://github.com/Orion-AI-Lab/KuroSiwo) and the FloodViT weights linked there.

```bash
pip install -r requirements.txt
python pipeline/prepare.py --shards KURO_SIWO/GRD
python pipeline/train_networks.py unet
python pipeline/train_networks.py floodvit --kurosiwo KuroSiwo --weights floodvit.pt
python pipeline/train_forest.py
python pipeline/pick_fig1_tile.py
```

These scripts overwrite `data/histograms/` and `data/fig1_tile/`. GPU training is not deterministic, so new networks
differ slightly from the released ones.

## Literature table

`review/` lists how 93 flood and water mapping studies choose their threshold (see [review/README.md](review/README.md)).

## Licence

Code: MIT (`LICENSE`). Literature table and `results/`: CC BY 4.0. Files in `data/` are derived from Kuro Siwo (CC BY, see
`NOTICE`).
