Draw Figure 1 for our ICML paper, an overview of the method with the main results, as figure1.pdf (6.75 in wide) and figure1.png.

We find bird calls in field recordings. An encoder learns from unlabeled recordings by filling in hidden parts of their spectrograms. A small detector on top of it then learns from a few labeled clips and gives a score for every moment. It needs far fewer labels than other methods.

The data are in data/: example.npz (one recording: spectrogram, masked, filled, score, time, frequency, calls), results.csv (F1 by number of labeled clips) and species.csv (F1 by species with 100 labeled clips).
