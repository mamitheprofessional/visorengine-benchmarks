# openml_cc18_30 comparison report

Paired evaluation covers **30 common task/folds**. A task win means the system achieved the better primary test metric; it does not mean a binary correct answer.

| System | Unique task wins | Ties | Mean rank ↓ | Mean runtime |
|---|---:|---:|---:|---:|
| autogluon | 8 | 1 | 2.050 | 14.00s |
| flaml | 2 | 1 | 2.517 | 302.71s |
| visorengine-light | 19 | 0 | 1.433 | 12.67s |

## Task-level winners

| Task | Dataset | Metric | Winner | Scores |
|---:|---|---|---|---|
| 3 | kr-vs-kp | roc_auc | visorengine-light | autogluon=0.999687; flaml=0.999843; visorengine-light=0.999922 |
| 6 | letter | log_loss | autogluon | autogluon=0.073153; flaml=0.186194; visorengine-light=0.078423 |
| 11 | balance-scale | log_loss | visorengine-light | autogluon=0.245319; flaml=0.328603; visorengine-light=0.221523 |
| 12 | mfeat-factors | log_loss | visorengine-light | autogluon=0.132522; flaml=0.176201; visorengine-light=0.065012 |
| 14 | mfeat-fourier | log_loss | visorengine-light | autogluon=0.354549; flaml=0.448844; visorengine-light=0.348107 |
| 15 | breast-w | roc_auc | autogluon | autogluon=0.996377; flaml=0.991848; visorengine-light=0.995471 |
| 16 | mfeat-karhunen | log_loss | autogluon | autogluon=0.103638; flaml=0.293766; visorengine-light=0.114817 |
| 18 | mfeat-morphological | log_loss | visorengine-light | autogluon=0.843473; flaml=1.051521; visorengine-light=0.788077 |
| 22 | mfeat-zernike | log_loss | visorengine-light | autogluon=0.434271; flaml=0.549670; visorengine-light=0.429278 |
| 23 | cmc | log_loss | flaml | autogluon=0.884312; flaml=0.837009; visorengine-light=0.865286 |
| 28 | optdigits | log_loss | autogluon | autogluon=0.040944; flaml=0.124345; visorengine-light=0.052369 |
| 29 | credit-approval | roc_auc | visorengine-light | autogluon=0.926496; flaml=0.920513; visorengine-light=0.928205 |
| 31 | credit-g | roc_auc | visorengine-light | autogluon=0.835714; flaml=0.846190; visorengine-light=0.851905 |
| 32 | pendigits | log_loss | visorengine-light | autogluon=0.025379; flaml=0.048052; visorengine-light=0.014981 |
| 37 | diabetes | roc_auc | visorengine-light | autogluon=0.915556; flaml=0.906667; visorengine-light=0.924444 |
| 43 | spambase | roc_auc | visorengine-light | autogluon=0.986077; flaml=0.986116; visorengine-light=0.986628 |
| 45 | splice | log_loss | visorengine-light | autogluon=0.132345; flaml=0.333224; visorengine-light=0.132002 |
| 49 | tic-tac-toe | roc_auc | autogluon, flaml | autogluon=1.000000; flaml=1.000000; visorengine-light=0.995190 |
| 53 | vehicle | log_loss | visorengine-light | autogluon=0.529767; flaml=0.521571; visorengine-light=0.398078 |
| 219 | electricity | roc_auc | autogluon | autogluon=0.983828; flaml=0.982495; visorengine-light=0.979479 |
| 2074 | satimage | log_loss | visorengine-light | autogluon=0.197963; flaml=0.226951; visorengine-light=0.192422 |
| 2079 | eucalyptus | log_loss | visorengine-light | autogluon=0.733855; flaml=0.706190; visorengine-light=0.652635 |
| 3021 | sick | roc_auc | visorengine-light | autogluon=0.994979; flaml=0.998102; visorengine-light=0.999755 |
| 3022 | vowel | log_loss | visorengine-light | autogluon=0.283838; flaml=0.222515; visorengine-light=0.148018 |
| 3481 | isolet | log_loss | autogluon | autogluon=0.145298; flaml=0.334886; visorengine-light=0.194476 |
| 3549 | analcatdata_authorship | log_loss | autogluon | autogluon=0.028119; flaml=0.135857; visorengine-light=0.043864 |
| 3560 | analcatdata_dmft | log_loss | flaml | autogluon=1.768331; flaml=1.745657; visorengine-light=1.753944 |
| 3573 | mnist_784 | log_loss | autogluon | autogluon=0.060048; flaml=0.189882; visorengine-light=0.107825 |
| 3902 | pc4 | roc_auc | visorengine-light | autogluon=0.928819; flaml=0.930773; visorengine-light=0.941189 |
| 3903 | pc3 | roc_auc | visorengine-light | autogluon=0.820035; flaml=0.809840; visorengine-light=0.832447 |

## Reading the metrics

- ROC-AUC and R²: higher is better.
- Log loss: lower is better. Internally `benchmark_score = -log_loss` so every ranking uses the same higher-is-better convention.
- Mean rank: lower is better; with two systems, a task winner receives rank 1 and the loser rank 2.

## Scope

This compact result uses the recorded OpenML task/folds only. It is not a full-suite or statistical superiority claim until all intended folds and systems are complete.

The historical runtime values are descriptive only: FLAML/AutoGluon used one CPU and an explicit 300-second ceiling, while VisorEngine was not CPU- or wall-clock-capped. Do not interpret this table as an equal-resource speed benchmark.
