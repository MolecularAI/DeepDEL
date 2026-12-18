"""Score a new SMILES library with the DEL-ML models and select the top compounds (``pgk2delml score``).

The models are fitted on the training data of the pipeline (the *training workspace*, a finished ``prepare`` + ``features`` + embeddings run) and
applied to your library. Inputs and outputs are listed in one YAML file, ``configs/score.yaml``; see ``docs/SCORING.md``.
"""
