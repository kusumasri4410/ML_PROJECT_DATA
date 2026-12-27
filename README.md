# ML_PROJECT_DATA
ANALYSIS OF THE MUSHROOM

A RandomForest classifier (edible / poisonous) with a Flask web app.

## Run

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python train_model.py   # optional: rebuilds model.pkl and metrics.json
    python app.py           # http://127.0.0.1:5000

Set `FLASK_DEBUG=1` for debug mode during local development only.

`model.pkl` needs the scikit-learn version pinned in `requirements.txt`.
Do not use the predictions to decide whether a real mushroom is safe to eat.
