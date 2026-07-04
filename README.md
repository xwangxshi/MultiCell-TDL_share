# MultiCell: geometric learning in multicellular development
Haiqian Yang, George Roy, Anh Q. Nguyen, Dapeng Bi, Tomer Stern, Markus J. Buehler, Ming Guo <br>
Nature Methods, 2025. [Link to the paper](https://www.nature.com/articles/s41592-025-02983-x)

## Introduction
During development, a group of cells spontaneously self-assemble into structures.<br>
We are interested to build predictive models to understand development, 
models that can tell what each individual cell will do in the future.<br>
Here we work with the 4-D live-imaging videos of fruit-fly embryos during the gastrulation process.

![demo](assets/1620.gif)

## This repo
The files in this repository are organized as follows:
<pre lang="text">
repo_root/
│
├── preprocess/
│   ├── MC_Drosophila_preprocess_main.m  # Preprocessing utilities (data cleaning, normalization, feature extraction)
│   └── MC_GNN_preprocessing.py         # Create .pkl data file, saved in graph structure
│
└── run/
    ├── scripts/          # Model, training loops, utils
    └── exec/             # Execution shell scripts
</pre>

## Pipeline
1. Download the datasets [here](https://doi.org/10.5281/zenodo.17605530). 
Unzip the file and put it under the folder `preprocess/`
2. Execute `MC_Drosophila_proprocess_main.m` to process the raw data files.<br>
This will create temporary data files and some visualization videos in `__temporary_data_files/`
3. Execute `MC_GNN_preprocessing.py` to organize the data into graphs.<br>
This will create a `MultiCell.pkl` file under `run/`
4. Execute one of the following lines to produce a demo:

`!bash run/exec/loss_or_not_demo.sh` for predicting junction loss

`!bash run/exec/alignment_demo.sh` for the time alignment

`!bash run/exec/time_until_events_demo.sh` for forcasting division, invagination, and rearrangement

## Demo
Below is an example prediction make by the model. The cells are shown in polygons, 
with red indicating the model's predicted cells losing cell junctions in the next 1 minute,
and blue indicating the model's predicted no-rearrangement.
The ground truth is marked in black circles.

![pred](assets/RearrangementPrediction.gif)

When you visualize individual cells in the embedding space of a trained model, you can also find that
they segregate into distinct clusters, corresponding to different tissue regions.

<img src="assets/umap_frame40.png" alt="UMAP" width="50%">

We are currently interested in various applications, both for understanding developmental biology and for pharmaceutics.<br>
Email us if you are also interested in predictive modeling of developmental morpho-dynamics at single-cell resolution!

## Citation
```
@article{yang2025multicell,
  title={Multicell: geometric learning in multicellular development},
  author={Yang, Haiqian and Roy, George and Nguyen, Anh Q and Bi, Dapeng and Stern, Tomer and Buehler, Markus J and Guo, Ming},
  journal={Nature Methods},
  pages={1--9},
  year={2025},
  publisher={Nature Publishing Group US New York}
}
```