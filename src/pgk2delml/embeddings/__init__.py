"""Pretrained molecular embeddings (Monroe, MiniMol, SAND, CheMeleon, Atom-JEPA).

Each model needs its own Python environment (see ``environments/embeddings.md``) and, except for MiniMol and
CheMeleon, a local copy of the public code and checkpoint. Run one model with::

    python -m pgk2delml.embeddings <model> --work work

It reads ``work/compounds.csv`` and writes ``work/features/<model>.npy`` (float32, NaN rows where the model could not
embed a molecule; the training code drops such rows). Output is chunked and resumable.
"""
