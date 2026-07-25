Code Base
.
├── actions.py
├── archive
│   ├── trading_2026-07-14.tar.gz
│   └── trading_2026-07-15.tar.gz
├── backup
├── config.yaml
├── environ.py
├── inference.py
├── models.py
├── __pycache__
│   ├── actions.cpython-312.pyc
│   ├── environ.cpython-312.pyc
│   ├── models.cpython-312.pyc
│   ├── states.cpython-312.pyc
│   └── utils.cpython-312.pyc
├── states.py
├── tests
│   ├── test_data.py
│   └── test_environ.py
├── train.py
└── utils.py

_________________________________
Data Folder

├── checkpoints
│   ├── conv1d_2026-07-15T10:02
│   │   ├── mean_value--0.001.pt
│   │   ├── mean_value--0.004.pt
│   │   ├── mean_value--0.005.pt
│   │   ├── mean_value-0.007.pt
│   │   ├── mean_value--0.010.pt
│   │   ├── mean_value-0.012.pt
│   │   ├── mean_value-0.018.pt
│   │   ├── mean_value-0.019.pt
│   │   ├── mean_value-0.025.pt
│   │   ├── mean_value-0.034.pt
│   │   ├── mean_value-0.037.pt
│   │   ├── mean_value-0.042.pt
│   │   ├── mean_value-0.047.pt
│   │   ├── mean_value-0.053.pt
│   │   ├── mean_value-0.054.pt
│   │   ├── mean_value-0.060.pt
│   │   ├── mean_value-0.066.pt
│   │   └── val_reward-0.427.pt
│   └── ff_2026-07-15T09:51
│       ├── mean_value-0.004.pt
│       ├── mean_value--0.008.pt
│       ├── mean_value-0.008.pt
│       ├── mean_value-0.010.pt
│       ├── mean_value-0.012.pt
│       ├── mean_value-0.021.pt
│       ├── mean_value--0.022.pt
│       ├── mean_value--0.026.pt
│       ├── mean_value--0.031.pt
│       ├── mean_value--0.033.pt
│       ├── mean_value-0.038.pt
│       ├── mean_value--0.039.pt
│       ├── mean_value-0.047.pt
│       ├── mean_value-0.048.pt
│       ├── mean_value-0.050.pt
│       ├── mean_value-0.052.pt
│       ├── mean_value-0.062.pt
│       ├── mean_value-0.064.pt
│       ├── mean_value-0.069.pt
│       ├── mean_value-0.074.pt
│       ├── mean_value-0.079.pt
│       ├── mean_value-0.080.pt
│       ├── mean_value-0.083.pt
│       └── val_reward-0.692.pt
├── data
│   ├── YNDX_150101_151231.csv
│   └── YNDX_160101_161231.csv
├── figures
│   └── rewards-ff_val_reward-0.390.png
├── models
│   ├── CONV1D
│   │   ├── val_reward-0.267.pt
│   │   └── val_reward-0.531.pt
│   └── FF
│       ├── mean_value-0.157.pt
│       ├── val_reward-0.149.pt
│       └── val_reward-0.452.pt
└── runs
    ├── conv1d_2026-07-15T10:02
    │   └── events.out.tfevents.1784124152.sun
    └── ff_2026-07-15T09:51
        └── events.out.tfevents.1784123509.sun
