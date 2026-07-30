"""iMSE: incremental Model-Soup Ensemble study on Criteo.

Package modules:
  data       - synthetic Criteo-format data with temporal concept drift
  model      - DLRM (emb=64, bottom=[512,256,64], top=[512,256,1])
  merging    - weight-space merging strategies (NoMerge/EMA/SWA/Soup/iMSE)
  experiment - online continual training + comparison driver
  plotting   - figures from the JSON outputs
"""
__version__ = "0.1.0"
