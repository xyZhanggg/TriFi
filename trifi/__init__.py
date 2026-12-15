"""TriFi: Exploiting Image-Pair View Diversity for Cross-Scenario WiFi Human Activity Recognition.

Modules:
    dfs       multi-antenna CSI -> CSI ratios -> filtering -> PCA -> STFT -> DFS images
    views     view construction over the DFS images (image pairs and the other view types of the paper)
    model     the TriFi network (shared view encoder, view scoring, fusion Transformer, view dropout)
    losses    training objective: cross-entropy and the cross-view consistency terms L_is and L_ca
    training  training and evaluation utilities shared by both datasets
    widar     Widar 3.0: recordings, evaluation protocol, DFS image cache
    xrf55     XRF55 (WiFi): CSI reading, DFS images, evaluation protocol, dataset
"""
