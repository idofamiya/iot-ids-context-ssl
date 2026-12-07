#!/bin/bash
# step 5: env 'tab' = offline clone of 'torch' + catboost, optuna, rtdl_revisiting_models, tabpfn (TabPFN-2 weights)
set -e
source ~/miniconda3/etc/profile.d/conda.sh
cd ~/ciciot2023
if [ ! -d ~/miniconda3/envs/tab ]; then conda create -y -q --offline --clone torch -n tab; fi
conda activate tab
# keep the core stack identical to 'torch' (lightgbm may move to >= 4.4 for tabpfn)
pip freeze | grep -iE '^(torch|numpy|scipy|scikit-learn|pandas|pyarrow|xgboost|matplotlib|pillow|pyzmq)==' > env/constraints_tab.txt
cat env/constraints_tab.txt
pip install -q --only-binary=:all: -c env/constraints_tab.txt catboost==1.2.10 optuna==5.1.0 rtdl_revisiting_models==0.0.2 tabpfn==7.1.1
python - <<'PY'
import catboost, optuna, rtdl_revisiting_models, tabpfn, lightgbm, xgboost, torch, sklearn, numpy
for m in (catboost, optuna, tabpfn, lightgbm, xgboost, torch, sklearn, numpy): print(m.__name__, m.__version__)
print("cuda", torch.cuda.is_available())
PY
pip freeze > env/pip_freeze_tab.txt
echo SETUP_OK
